"""Incidents réseau : pannes de liens, pannes de nœuds, surcharges de nœuds.

`LinkFailureGenerator` est celui du notebook d'origine (inchangé). `NodeFailureGenerator` et
`OverloadGenerator` suivent le même principe. `IncidentManager` pré-génère toute la chronologie
des incidents d'un épisode (indépendante de la politique évaluée => comparaisons équitables
et reproductibles) et répond aux requêtes « quel est l'état du réseau à l'instant t ? ».
"""
from __future__ import annotations

import networkx as nx
import numpy as np

# Catégories d'incident (priorité décroissante en cas de chevauchement) -> replay par type d'incident
CATEGORIES = ("normal", "peak", "link_fail", "node_fail", "overload")
CAT_INDEX = {c: i for i, c in enumerate(CATEGORIES)}


class LinkFailureGenerator:
    def __init__(self, graph, pool, rate_per_ms, duration_range, max_simultaneous, keep_connected, rng, weights=None):
        self.G, self.pool = graph, [tuple(sorted(e)) for e in pool]
        self.rate, self.dur, self.max_sim = rate_per_ms, duration_range, max_simultaneous
        self.keep_connected, self.rng = keep_connected, rng
        self.weights = weights                 # None = tirage uniforme ; sinon {lien: poids} (injection ciblée)
        self.active = {}                       # lien -> instant de réparation
        self.log = []                          # (t_panne, lien, t_réparation)

    def _stays_connected(self, extra):
        H = self.G.copy(); H.remove_edges_from(list(self.active) + [extra])
        return nx.is_connected(H)

    def step(self, t, dt, allow_new=True):
        """Fait avancer le processus de pannes. Retourne (liens_réparés, nouveaux_liens_en_panne)."""
        recovered = [e for e, tr in self.active.items() if tr <= t]
        for e in recovered:
            del self.active[e]
        new = []
        if allow_new:
            for _ in range(int(self.rng.poisson(self.rate * dt))):
                u, d = float(self.rng.random()), float(self.rng.uniform(*self.dur))   # toujours tirés -> flux reproductible
                if len(self.active) >= self.max_sim:
                    continue
                cands = [e for e in self.pool if e not in self.active
                         and (not self.keep_connected or self._stays_connected(e))]
                if not cands:
                    continue
                if self.weights is None:
                    e = cands[min(int(u * len(cands)), len(cands) - 1)]
                else:                          # inversion de la CDF pondérée avec le même u -> flux aléatoire inchangé
                    w = np.array([self.weights[c] for c in cands], dtype=float)
                    e = cands[min(int(np.searchsorted(np.cumsum(w) / w.sum(), u, side="right")), len(cands) - 1)]
                self.active[e] = t + d
                self.log.append((t, e, t + d))
                new.append(e)
        return recovered, new


class NodeFailureGenerator:
    """Pannes de nœuds (même schéma que les pannes de liens). Le réseau restant reste connexe."""

    def __init__(self, graph, pool, rate_per_ms, duration_range, max_simultaneous, keep_connected, rng):
        self.G, self.pool = graph, [int(v) for v in pool]
        self.rate, self.dur, self.max_sim = rate_per_ms, duration_range, max_simultaneous
        self.keep_connected, self.rng = keep_connected, rng
        self.active = {}                       # nœud -> instant de réparation
        self.log = []                          # (t_panne, nœud, t_réparation)

    def _stays_connected(self, extra):
        H = self.G.copy(); H.remove_nodes_from(list(self.active) + [extra])
        return H.number_of_nodes() > 0 and nx.is_connected(H)

    def step(self, t, dt, allow_new=True):
        recovered = [v for v, tr in self.active.items() if tr <= t]
        for v in recovered:
            del self.active[v]
        new = []
        if allow_new:
            for _ in range(int(self.rng.poisson(self.rate * dt))):
                u, d = float(self.rng.random()), float(self.rng.uniform(*self.dur))
                if len(self.active) >= self.max_sim:
                    continue
                cands = [v for v in self.pool if v not in self.active
                         and (not self.keep_connected or self._stays_connected(v))]
                if not cands:
                    continue
                v = cands[min(int(u * len(cands)), len(cands) - 1)]
                self.active[v] = t + d
                self.log.append((t, v, t + d))
                new.append(v)
        return recovered, new


class OverloadGenerator:
    """Surcharges de nœuds : le temps de traitement d'un nœud surchargé est multiplié (cf. cfg.overload_factor)."""

    def __init__(self, nodes, rate_per_ms, duration_range, max_simultaneous, rng):
        self.nodes, self.rate, self.dur = [int(v) for v in nodes], rate_per_ms, duration_range
        self.max_sim, self.rng = max_simultaneous, rng
        self.active, self.log = {}, []

    def step(self, t, dt, allow_new=True):
        recovered = [v for v, tr in self.active.items() if tr <= t]
        for v in recovered:
            del self.active[v]
        new = []
        if allow_new:
            for _ in range(int(self.rng.poisson(self.rate * dt))):
                u, d = float(self.rng.random()), float(self.rng.uniform(*self.dur))
                if len(self.active) >= self.max_sim:
                    continue
                cands = [v for v in self.nodes if v not in self.active]
                if not cands:
                    continue
                v = cands[min(int(u * len(cands)), len(cands) - 1)]
                self.active[v] = t + d
                self.log.append((t, v, t + d))
                new.append(v)
        return recovered, new


def _pool(kind, everything, group_a, group_b):
    return {"none": [], "train": list(group_a), "test": list(group_b), "all": list(everything)}[kind]


class IncidentManager:
    def __init__(self, topo, scenario, cfg, seed):
        self.topo, self.s, self.cfg = topo, scenario, cfg
        r_link, r_node, r_ovl = (np.random.default_rng([seed, k]) for k in (11, 12, 13))
        pool_l = _pool(scenario.failure_pool, topo.all_links, topo.train_links, topo.test_links)
        pool_n = _pool(scenario.node_failure_pool, range(topo.n), topo.train_nodes, topo.test_nodes)
        weights = None
        if getattr(scenario, "failure_target", "uniform") == "central" and pool_l:
            # betweenness (pondérée par le délai, comme le routage) ; poids calculés UNIQUEMENT sur le pool autorisé
            bc = {tuple(sorted(e)): v for e, v in nx.edge_betweenness_centrality(topo.graph, weight="delay").items()}
            weights = {tuple(sorted(e)): (bc[tuple(sorted(e))] + 1e-9) ** cfg.target_power for e in pool_l}
        self.link_gen = LinkFailureGenerator(topo.graph, pool_l, scenario.failure_rate if pool_l else 0.0,
                                             cfg.failure_duration_ms, cfg.max_simultaneous_failures, True, r_link,
                                             weights)
        self.node_gen = NodeFailureGenerator(topo.graph, pool_n, scenario.node_failure_rate if pool_n else 0.0,
                                             cfg.failure_duration_ms, cfg.max_simultaneous_failures, True, r_node)
        self.ovl_gen = OverloadGenerator(range(topo.n), scenario.overload_rate,
                                         cfg.overload_duration_ms, cfg.max_simultaneous_overloads, r_ovl)
        self.link_events, self.node_events, self.ovl_events = [], [], []
        self.peaks = []                        # [(début, fin)] des pics de trafic (rempli par le simulateur)

    def generate(self, horizon, dt):
        """Pré-génère tous les incidents de l'épisode."""
        t = 0.0
        while t < horizon:
            allow = self.cfg.incident_start_ms <= t < horizon - self.cfg.incident_end_margin_ms
            self.link_gen.step(t, dt, allow)
            self.node_gen.step(t, dt, allow)
            self.ovl_gen.step(t, dt, allow)
            t += dt
        self.link_events, self.node_events = list(self.link_gen.log), list(self.node_gen.log)
        self.ovl_events = list(self.ovl_gen.log)

    # ---------------------------------------------------------------- état à l'instant t
    def down_links(self, t):
        return {e for tf, e, tr in self.link_events if tf <= t < tr}

    def down_nodes(self, t):
        return {v for tf, v, tr in self.node_events if tf <= t < tr}

    def overloaded_nodes(self, t):
        return {v for tf, v, tr in self.ovl_events if tf <= t < tr}

    def peak_active(self, t):
        return self.s.load_mult > 1.0 or any(a <= t < b for a, b in self.peaks)

    def known_down(self, t, delay):
        """Pannes « connues » du routage global à l'instant t (détection + convergence après `delay` ms)."""
        kl = frozenset(e for tf, e, tr in self.link_events if tf + delay <= t < tr + delay)
        kn = frozenset(v for tf, v, tr in self.node_events if tf + delay <= t < tr + delay)
        return kl, kn

    def category(self, t):
        if self.down_nodes(t):
            return "node_fail"
        if self.down_links(t):
            return "link_fail"
        if self.overloaded_nodes(t):
            return "overload"
        if self.peak_active(t):
            return "peak"
        return "normal"
