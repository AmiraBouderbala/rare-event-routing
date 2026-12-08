"""Génération de la topologie réseau (NetworkX).

Le code de génération est celui du notebook d'origine. Seul ajout : la séparation des nœuds
en groupes A/B (`train_nodes` / `test_nodes`), pour tester la généralisation sur des pannes
de nœuds jamais vues. Elle utilise un RNG séparé : le flux aléatoire de la topologie reste
donc identique à celui du notebook.
    
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from config import Config, CFG


@dataclass
class Topology:
    graph: nx.Graph
    n: int
    seed: int
    dist: np.ndarray           # plus courts chemins (pondérés par le délai) sur la topologie intacte, ms
    diameter: float            # plus grande entrée finie de dist, sert à normaliser les distances
    prop_max: float
    all_links: list            # liens non orientés (u < v)
    train_links: list          # groupe A : peuvent tomber pendant l'entraînement
    test_links: list           # groupe B : jamais en panne à l'entraînement (généralisation)
    train_nodes: list = field(default_factory=list)   # groupe A de nœuds
    test_nodes: list = field(default_factory=list)    # groupe B de nœuds


def all_pairs_delay(G: nx.Graph, n: int, failed=()):
    """Longueurs des plus courts chemins (Dijkstra, NetworkX), pondérés par le délai, sur G privé des liens en panne."""
    H = nx.Graph(); H.add_nodes_from(range(n))
    fs = {tuple(sorted(e)) for e in failed}
    for u, v, d in G.edges(data=True):
        if tuple(sorted((u, v))) not in fs:
            H.add_edge(u, v, delay=d["delay"])
    D = np.full((n, n), np.inf)
    for s, lengths in nx.all_pairs_dijkstra_path_length(H, weight="delay"):
        for t, l in lengths.items():
            D[s, t] = l
    return D


def generate_topology(seed: int, cfg: Config = CFG) -> Topology:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(cfg.min_nodes, cfg.max_topology_nodes + 1))
    perm = rng.permutation(n)
    G = nx.Graph(); G.add_nodes_from(range(n))
    for i in range(n):                                     # anneau -> connexe, sans pont
        G.add_edge(int(perm[i]), int(perm[(i + 1) % n]))
    n_chords, tries = max(1, int(round(cfg.chord_ratio * n))), 0
    while n_chords > 0 and tries < 10_000:                 # cordes aléatoires (jamais complet)
        u, v = (int(x) for x in rng.choice(n, 2, replace=False))
        tries += 1
        if not G.has_edge(u, v):
            G.add_edge(u, v); n_chords -= 1
    lo, hi = cfg.avail_bw_range_mbps
    for u, v in G.edges:
        G[u][v]["max_bw"] = cfg.link_max_bw_mbps
        G[u][v]["bw"] = float(rng.uniform(lo, hi))                         # bande passante disponible (Mbps)
        G[u][v]["delay"] = float(rng.uniform(*cfg.prop_delay_range_ms))    # délai de propagation (ms)
    assert nx.is_connected(G), "la topologie doit être connexe"
    assert G.number_of_edges() < n * (n - 1) // 2, "la topologie ne doit pas être complète"
    D = all_pairs_delay(G, n)
    links = sorted(tuple(sorted(e)) for e in G.edges)
    order = rng.permutation(len(links))
    half = len(links) // 2
    train_links = sorted(links[i] for i in order[:half])
    test_links = sorted(links[i] for i in order[half:])
    # --- ajout : groupes de nœuds A/B (RNG séparé)
    rng_nodes = np.random.default_rng(seed + 10_000)
    nodes_order = rng_nodes.permutation(n)
    train_nodes = sorted(int(x) for x in nodes_order[: n // 2])
    test_nodes = sorted(int(x) for x in nodes_order[n // 2:])
    return Topology(G, n, seed, D, float(D[np.isfinite(D)].max()), cfg.prop_delay_range_ms[1],
                    links, train_links, test_links, train_nodes, test_nodes)


def describe_topology(topo: Topology) -> str:
    G = topo.graph
    return (f"topologie seed={topo.seed} : {topo.n} nœuds, {G.number_of_edges()} liens "
            f"(le graphe complet en aurait {topo.n * (topo.n - 1) // 2}) | connexe : {nx.is_connected(G)}\n"
            f"groupe A de liens (pannes à l'entraînement) : {topo.train_links}\n"
            f"groupe B de liens (jamais en panne à l'entraînement) : {topo.test_links}\n"
            f"groupe A de nœuds : {topo.train_nodes} | groupe B de nœuds : {topo.test_nodes}")
