"""Bloc de variables « L » (méthode DQN-L) : informations sur les voisins à 2 sauts.

Pour chaque voisin v (en service) du nœud courant :
  cap         capacité du lien (nœud courant -> v), rapportée à la plus grande bande passante possible
  nbr_q_mean  moyenne des remplissages de files des liens sortants de v (hors retour vers le nœud courant)
  nbr_q_max   maximum de ces remplissages
Remplissage d'un lien = attente dans sa file / limite de file (entre 0 et 1). Les liens/nœuds en panne sont ignorés ;
si v est la destination, ses files ne comptent pas (le paquet n'ira pas plus loin).
Disposition : bloc de taille N * len(l_features), case [v * len(l_features) + j] pour le voisin v et la variable j.
"""
from __future__ import annotations

import numpy as np

L_FEATURES = ("cap", "nbr_q_mean", "nbr_q_max")


def l_block(sim, node, dst, t, cfg, down_links=None, down_nodes=None):
    feats = cfg.l_features
    assert set(feats) <= set(L_FEATURES), f"variables L inconnues : {set(feats) - set(L_FEATURES)}"
    N, nl = cfg.max_topology_nodes, len(feats)
    block = np.zeros(N * nl, np.float32)
    dl = sim.inc.down_links(t) if down_links is None else down_links
    dn = sim.inc.down_nodes(t) if down_nodes is None else down_nodes
    G, bw_ref = sim.G, max(cfg.avail_bw_range_mbps[1], 1e-9)

    def active(u, w):                                   # lien u-w en service et nœud w en service
        return tuple(sorted((u, w))) not in dl and w not in dn

    for v in sim.nbrs[node]:
        if not active(node, v):
            continue
        qf = []
        if v != dst:
            qf = [min(1.0, sim.link_backlog(v, w, t) / cfg.link_queue_limit_ms)
                  for w in sim.nbrs[v] if w != node and active(v, w)]
        values = {"cap": min(1.0, G[node][v]["bw"] / bw_ref),
                  "nbr_q_mean": float(np.mean(qf)) if qf else 0.0,
                  "nbr_q_max": float(max(qf)) if qf else 0.0}
        for j, f in enumerate(feats):
            block[v * nl + j] = values[f]
    return block