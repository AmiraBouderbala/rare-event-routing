"""Baseline classique : plus court chemin (Dijkstra, pondéré par le délai) recalculé après chaque panne.

Le routage connaît la topologie intacte ; dès qu'une panne (lien ou nœud) est « connue »
(`cfg.detection_delay_ms` après son début, idem pour la réparation), les plus courts chemins
sont recalculés sur le graphe privé des éléments en panne. Pendant le délai de détection, le
routage utilise encore les anciens chemins : les paquets envoyés vers l'élément en panne sont perdus.
Aucune information de charge (files d'attente) n'est utilisée.
"""
from __future__ import annotations

import numpy as np

from config import Config, CFG
from environment.network import Topology, all_pairs_delay


class ShortestPathPolicy:
    name = "shortest_path"

    def __init__(self, cfg: Config = CFG, topo: Topology | None = None):
        self.cfg, self.topo = cfg, topo
        self._cache = {}

    def bind(self, topo: Topology):
        self.topo = topo
        self._cache = {}

    def reset(self, env=None):
        pass

    def _dist(self, kl, kn):
        key = (kl, kn)
        if key not in self._cache:
            G = self.topo.graph
            failed = set(kl)
            for v in kn:
                failed |= {tuple(sorted((v, w))) for w in G[v]}
            self._cache[key] = all_pairs_delay(G, self.topo.n, failed)     # recalcul Dijkstra
        return self._cache[key]

    def act(self, env, obs=None, mask=None):
        p, t = env.current_packet, env.current_time
        G, c, d = self.topo.graph, p.node, p.dst
        kl, kn = env.sim.inc.known_down(t, self.cfg.detection_delay_ms)
        D = self._dist(kl, kn)
        best, best_v = None, np.inf
        for a in env.sim.nbrs[c]:
            if tuple(sorted((c, a))) in kl or a in kn:
                continue
            v = G[c][a]["delay"] + D[a, d]
            if v < best_v:
                best, best_v = a, v
        if best is None:                                  # aucun chemin connu : on essaie le chemin intact
            best = min(env.sim.nbrs[c], key=lambda a: G[c][a]["delay"] + self.topo.dist[a, d])
        return int(best)
