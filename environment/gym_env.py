"""Environnement Gymnasium de routage saut par saut.

À chaque `step`, l'agent choisit le prochain saut du paquet courant (un nœud voisin). Le
simulateur passe ensuite au prochain paquet à router (le temps de simulation avance avec les
événements). Comme les décisions de paquets différents s'entrelacent, les transitions
(s, a, r, s', fin) complètes sont fournies dans `info["transitions"]` : la transition d'un
paquet est complétée quand ce paquet atteint son prochain nœud (ou est livré / perdu).

Observation (dimension 10*N + 2, N = nombre max de nœuds, avec remplissage à zéro) :
  [0, N)       one-hot du nœud courant
  [N, 2N)      one-hot de la destination
  par voisin j (blocs de taille N indexés par le nœud j) :
    valide (lien + voisin en service) | délai de propagation | attente dans la file du lien |
    distance j -> dest (topologie intacte) | déjà visité | attente dans le nœud j | nœud j surchargé
  [9N, 10N)    fraction des liens incidents en panne (infos globales « connues » après le délai de détection)
  10N          sauts restants / TTL
  10N+1        pic de trafic actif (0/1)
Action : indice du nœud voisin (masque d'actions = adjacence structurelle ; une panne n'est PAS masquée,
l'agent doit apprendre à l'éviter).
Récompense : -délai du saut / échelle, +bonus à la livraison, -pénalité en cas de perte.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import Config, CFG
from environment.incidents import CATEGORIES, CAT_INDEX
from environment.features import l_block
from environment.network import Topology, generate_topology
from environment.simulator import NetworkSimulator, Scenario


class RoutingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, scenario: Scenario, topo: Topology | None = None, cfg: Config = CFG):
        super().__init__()
        self.cfg = cfg
        self.topo = topo or generate_topology(cfg.topo_seed, cfg)
        self.scenario = scenario
        self.sim = NetworkSimulator(self.topo, cfg)
        self.N = cfg.max_topology_nodes
        self.obs_dim = 10 * self.N + 2 + (self.N * len(cfg.l_features) if cfg.use_L else 0)
        self.observation_space = spaces.Box(0.0, 2.0, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.N)
        n, G = self.topo.n, self.topo.graph
        self.adj = np.zeros((self.N, self.N), dtype=bool)
        self.delay_n = np.zeros((self.N, self.N), dtype=np.float32)
        self.dist_n = np.zeros((self.N, self.N), dtype=np.float32)
        for u, v, d in G.edges(data=True):
            self.adj[u, v] = self.adj[v, u] = True
            self.delay_n[u, v] = self.delay_n[v, u] = d["delay"] / self.topo.prop_max
        fin = np.where(np.isfinite(self.topo.dist), self.topo.dist, 0.0)
        self.dist_n[:n, :n] = fin / self.topo.diameter
        self.deg = np.maximum(1, self.adj.sum(1))
        self._zero_obs = np.zeros(self.obs_dim, dtype=np.float32)
        self._zero_mask = np.zeros(self.N, dtype=bool)
        self.current = None
        self._tr = []

    # ------------------------------------------------------------------ accès pour les politiques
    @property
    def current_packet(self):
        return self.current[0]

    @property
    def current_time(self):
        return self.current[1]

    # ------------------------------------------------------------------ observation
    def _observe(self, p, t):
        N, cfg, sim = self.N, self.cfg, self.sim
        c, d = p.node, p.dst
        inc = sim.inc
        dl, dn, ov = inc.down_links(t), inc.down_nodes(t), inc.overloaded_nodes(t)
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[c] = 1.0
        obs[N + d] = 1.0
        b = 2 * N
        for j in sim.nbrs[c]:
            up = (tuple(sorted((c, j))) not in dl) and (j not in dn)
            obs[b + j] = 1.0 if up else 0.0
            obs[b + N + j] = self.delay_n[c, j]
            obs[b + 2 * N + j] = min(1.0, sim.link_backlog(c, j, t) / cfg.link_queue_limit_ms)
            obs[b + 3 * N + j] = self.dist_n[j, d]
            obs[b + 4 * N + j] = 1.0 if j in p.visited else 0.0
            obs[b + 5 * N + j] = min(1.0, sim.node_backlog(j, t) / cfg.node_queue_limit_ms)
            obs[b + 6 * N + j] = 1.0 if j in ov else 0.0
        kl, kn = inc.known_down(t, cfg.detection_delay_ms)
        cnt = np.zeros(N, dtype=np.float32)
        for (u, v) in kl:
            cnt[u] += 1; cnt[v] += 1
        frac = np.minimum(1.0, cnt / self.deg)
        for v in kn:
            frac[v] = 1.0
        obs[9 * N:10 * N] = frac
        obs[10 * N] = (p.max_hops - p.hops) / p.max_hops
        obs[10 * N + 1] = 1.0 if inc.peak_active(t) else 0.0
        if cfg.use_L:
            obs[10 * N + 2:] = l_block(sim, c, d, t, cfg, dl, dn)
        return obs

    # ------------------------------------------------------------------ boucle
    def _advance(self):
        """Passe au prochain paquet à router ; complète les transitions en attente. Retourne False si fini."""
        res = self.sim.next_decision()
        for (s, a, r, cat), extra in self.sim.finalized:        # paquets perdus en route
            self._tr.append((s, a, r + extra, self._zero_obs, True, self._zero_mask, cat))
        self.sim.finalized.clear()
        if res is None:
            self.current = None
            return False
        p, t = res
        obs = self._observe(p, t)
        mask = self.adj[p.node].copy()
        if p.pend is not None:
            s, a, r, cat = p.pend
            self._tr.append((s, a, r, obs, False, mask, cat))
            p.pend = None
        self.current = (p, t, obs, mask, CAT_INDEX[self.sim.inc.category(t)])
        return True

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "scenario" in options:
            self.scenario = options["scenario"]
        ep_seed = int(seed) if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        self.sim.reset(self.scenario, ep_seed)
        self._tr = []
        ok = self._advance()
        obs = self.current[2] if ok else self._zero_obs
        mask = self.current[3] if ok else self._zero_mask
        return obs, {"action_mask": mask, "transitions": self._tr}

    def step(self, action):
        p, t, obs, mask, cat = self.current
        self._tr = []
        r, done = self.sim.apply_action(p, t, int(action))
        if done:
            self._tr.append((obs, int(action), r, self._zero_obs, True, self._zero_mask, cat))
        else:
            p.pend = (obs, int(action), r, cat)
        ok = self._advance()
        next_obs = self.current[2] if ok else self._zero_obs
        mask = self.current[3] if ok else self._zero_mask
        return next_obs, float(r), (not ok), False, {"action_mask": mask, "transitions": self._tr}
