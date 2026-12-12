"""Simulateur de paquets : trafic, files d'attente (liens et nœuds), livraison et pertes.

`Packet`, `Scenario` et `TrafficGenerator` sont ceux du notebook d'origine (quelques champs
ajoutés à la fin, avec valeur par défaut). Le simulateur est à événements discrets : chaque
paquet arrive dans un nœud, y est traité (file du nœud), puis une décision de routage
(prochain saut) est demandée à la politique.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np

from config import Config, CFG
from environment.incidents import IncidentManager
from environment.network import Topology


@dataclass
class Packet:
    pid: int
    src: int
    dst: int
    size_bits: float
    t_created: float
    max_hops: int
    node: int = -1
    hops: int = 0
    path: list = field(default_factory=list)
    visited: set = field(default_factory=set)
    pend: object = None            # transition en attente (état, action, récompense, catégorie) de son état suivant
    serviced: bool = False         # ajout : déjà traité par la file du nœud courant


@dataclass
class Scenario:
    name: str
    base_rate: float               # paquets / ms
    load_mult: float = 1.0         # multiplicateur soutenu du taux d'arrivée
    peak_event_rate: float = 0.0   # taux de Poisson des débuts de pics de trafic (par ms)
    peak_mult: float = 1.0
    peak_duration: tuple = (30.0, 60.0)
    failure_rate: float = 0.0      # taux de Poisson des pannes de liens (par ms)
    failure_pool: str = "none"     # liens pouvant tomber : "none" | "train" | "test" | "all"
    # --- ajouts (valeurs par défaut = pas d'incident)
    node_failure_rate: float = 0.0     # taux de Poisson des pannes de nœuds (par ms)
    node_failure_pool: str = "none"    # nœuds pouvant tomber : "none" | "train" | "test" | "all"
    overload_rate: float = 0.0         # taux de Poisson des surcharges de nœuds (par ms)
    failure_target: str = "uniform"    # tirage des liens en panne : "uniform" | "central" (pondéré par la betweenness)


class TrafficGenerator:
    def __init__(self, n_nodes, scenario: Scenario, cfg: Config, rng: np.random.Generator):
        self.n, self.s, self.cfg, self.rng = n_nodes, scenario, cfg, rng
        self.peak_until = -1.0
        self.next_pid = 0

    def elevated(self, t):
        """Vrai tant que le trafic dépasse son niveau de base (charge soutenue ou pic actif)."""
        return self.s.load_mult > 1.0 or t < self.peak_until

    def rate(self, t):
        r = self.s.base_rate * self.s.load_mult
        return r * self.s.peak_mult if t < self.peak_until else r

    def step(self, t, dt):
        """Retourne les paquets qui arrivent dans [t, t+dt), triés par instant d'arrivée."""
        # processus de Poisson indépendant des débuts de pics de trafic
        if self.rng.poisson(self.s.peak_event_rate * dt) > 0 and t >= self.peak_until:
            self.peak_until = t + float(self.rng.uniform(*self.s.peak_duration))
        k = int(self.rng.poisson(self.rate(t) * dt))
        lo, hi = self.cfg.packet_size_kb_range
        out = []
        for _ in range(k):
            src = int(self.rng.integers(self.n)); dst = int(self.rng.integers(self.n - 1)); dst += dst >= src
            size = float(self.rng.uniform(lo, hi)) * 8e3                   # kB -> bits
            p = Packet(self.next_pid, src, dst, size, t + float(self.rng.random()) * dt, self.cfg.max_hops)
            self.next_pid += 1
            out.append(p)
        out.sort(key=lambda p: p.t_created)
        return out


def generate_traffic(gen: TrafficGenerator, horizon: float, dt: float):
    """Pré-génère tout le trafic d'un épisode. Retourne (paquets, intervalles de pics)."""
    packets, peaks, t = [], [], 0.0
    while t < horizon:
        before = gen.peak_until
        packets.extend(gen.step(t, dt))
        if gen.peak_until != before:
            peaks.append((t, gen.peak_until))
        t += dt
    return packets, peaks


class NetworkSimulator:
    def __init__(self, topo: Topology, cfg: Config = CFG):
        self.topo, self.cfg, self.G = topo, cfg, topo.graph
        self.nbrs = {u: sorted(self.G.neighbors(u)) for u in self.G.nodes}

    # ------------------------------------------------------------------ épisode
    def reset(self, scenario: Scenario, seed: int):
        cfg, n = self.cfg, self.topo.n
        self.scenario = scenario
        gen = TrafficGenerator(n, scenario, cfg, np.random.default_rng([seed, 10]))
        packets, peaks = generate_traffic(gen, cfg.episode_ms, cfg.dt_ms)
        self.inc = IncidentManager(self.topo, scenario, cfg, seed)
        self.inc.generate(cfg.episode_ms, cfg.dt_ms)
        self.inc.peaks = peaks
        self.link_free = {}                       # (u, v) orienté -> instant où l'émetteur est libre
        self.node_free = np.zeros(n)
        self.records, self.trace, self.finalized = [], [], []
        self.n_excluded = 0
        self.heap, self._seq = [], itertools.count()
        for p in packets:
            # paquets dont la source ou la destination est en panne à la création : non comptés (aucune politique ne peut les livrer)
            if self.inc.down_nodes(p.t_created) & {p.src, p.dst}:
                self.n_excluded += 1
                continue
            p.node, p.path, p.visited = p.src, [p.src], {p.src}
            self._push(p.t_created, p)

    def _push(self, t, p):
        heapq.heappush(self.heap, (t, next(self._seq), p))

    def link_backlog(self, u, v, t):
        return max(0.0, self.link_free.get((u, v), 0.0) - t)

    def node_backlog(self, v, t):
        return max(0.0, float(self.node_free[v]) - t)

    # ------------------------------------------------------------------ enregistrement
    def _record(self, p, delivered, t_end, cause=None, elem=None):
        self.records.append(dict(
            pid=p.pid, src=p.src, dst=p.dst, t_created=p.t_created, size_bits=p.size_bits,
            delivered=delivered, t_end=t_end, delay=(t_end - p.t_created) if delivered else float("nan"),
            hops=p.hops, cause=cause, elem=elem, where=p.node, cat=self.inc.category(p.t_created)))

    def _drop(self, p, t, cause, elem):
        self._record(p, False, t, cause, elem)
        if p.pend is not None:                    # clôt la transition en attente (terminale, pénalisée)
            self.finalized.append((p.pend, -self.cfg.loss_penalty))
            p.pend = None

    # ------------------------------------------------------------------ boucle d'événements
    def next_decision(self):
        """Retourne (paquet, t) du prochain paquet prêt à décider, ou None si l'épisode est terminé."""
        cfg = self.cfg
        while self.heap:
            t, _, p = heapq.heappop(self.heap)
            v = p.node
            if v in self.inc.down_nodes(t):
                self._drop(p, t, "node_down", v)
                continue
            if not p.serviced:                    # passage dans la file de traitement du nœud
                proc = cfg.proc_ms * (cfg.overload_factor if v in self.inc.overloaded_nodes(t) else 1.0)
                start = max(t, float(self.node_free[v]))
                if start - t > cfg.node_queue_limit_ms:
                    self._drop(p, t, "node_overflow", v)
                    continue
                self.node_free[v] = start + proc
                p.serviced = True
                self._push(start + proc, p)       # la décision aura lieu une fois le traitement fini
                continue
            p.serviced = False
            return p, t
        return None

    def apply_action(self, p, t, a):
        """Envoie le paquet vers le voisin `a`. Retourne (récompense, paquet_terminé)."""
        cfg, c = self.cfg, p.node
        if a not in self.G[c]:
            self._drop(p, t, "invalid", c)
            return -cfg.loss_penalty, True
        e = tuple(sorted((c, a)))
        if e in self.inc.down_links(t):
            self._drop(p, t, "link_down", e)
            return -cfg.loss_penalty, True
        if a in self.inc.down_nodes(t):
            self._drop(p, t, "node_down", a)
            return -cfg.loss_penalty, True
        free = max(t, self.link_free.get((c, a), 0.0))
        if free - t > cfg.link_queue_limit_ms:
            self._drop(p, t, "link_overflow", e)
            return -cfg.loss_penalty, True
        d = self.G[c][a]
        tx = p.size_bits / (d["bw"] * 1e3)        # Mbps = 1e3 bits/ms
        self.link_free[(c, a)] = free + tx
        arrive = free + tx + d["delay"]
        p.hops += 1; p.path.append(a); p.visited.add(a); p.node = a
        self.trace.append((t, arrive, c, a, p.pid))
        reward = -(arrive - t) / cfg.reward_delay_scale
        if a == p.dst:
            self._record(p, True, arrive)
            return reward + cfg.deliver_bonus, True
        if p.hops >= p.max_hops:
            self._drop(p, arrive, "ttl", a)
            return reward - cfg.loss_penalty, True
        self._push(arrive, p)
        return reward, False
