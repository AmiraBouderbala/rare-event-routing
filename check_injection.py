"""Vérifie, SANS entraîner, que chaque profil d'injection injecte bien ce qu'il annonce.

Pour chaque profil et chaque scénario d'entraînement, génère N épisodes (mêmes graines pour tous les profils) et compte :
pannes de liens / de nœuds par épisode, pannes simultanées max, fuite éventuelle du groupe B.
Pour le profil ciblé, affiche aussi la répartition des pannes selon la betweenness des liens.
Sortie : tableau console + results/metrics/injection_counts.csv  (à citer dans le rapport).

Usage : python check_injection.py [--episodes 200]
"""
from __future__ import annotations

import argparse
import csv

import networkx as nx
import numpy as np

from config import BOOST_PROFILES, CFG, METRICS_DIR
from environment.incidents import IncidentManager
from environment.network import generate_topology
from experiments import combined_incidents, link_failures, node_failures, normal_traffic, traffic_peaks
from experiments.boost import boost_scenario, check_training_pools, max_concurrent, train_config

MIX = [normal_traffic, traffic_peaks, link_failures, node_failures, combined_incidents]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=200)
    args = ap.parse_args()
    topo = generate_topology(CFG.topo_seed, CFG)
    bc = {tuple(sorted(e)): v for e, v in nx.edge_betweenness_centrality(topo.graph, weight="delay").items()}
    top = sorted(topo.train_links, key=lambda e: -bc[e])[:4]
    print(f"{len(topo.train_links)} liens du groupe A ; 4 plus centraux : {[(e, round(bc[e], 3)) for e in top]}")
    rows = []
    print(f"\n{'profil':<12}{'liens/épisode':>15}{'nœuds/épisode':>15}{'simult. liens max':>19}{'part sur top-4':>16}")
    for prof in BOOST_PROFILES:
        cfg_t = train_config(CFG, prof)
        n_l = n_n = 0; mc = 0; on_top = tot = 0
        for ep in range(args.episodes):
            mod = MIX[ep % len(MIX)]
            scn = boost_scenario(mod.scenario(CFG), prof, ep / args.episodes)
            inc = IncidentManager(topo, scn, cfg_t, seed=ep)
            inc.generate(CFG.episode_ms, CFG.dt_ms)
            check_training_pools(inc, topo)                          # lève une erreur si fuite du groupe B
            n_l += len(inc.link_events); n_n += len(inc.node_events)
            mc = max(mc, max_concurrent(inc.link_events))
            on_top += sum(e in top for _, e, _ in inc.link_events); tot += len(inc.link_events)
        r = dict(profil=prof, liens_par_episode=n_l / args.episodes, noeuds_par_episode=n_n / args.episodes,
                 simultanees_liens_max=mc, part_top4=on_top / tot if tot else float("nan"))
        rows.append(r)
        print(f"{prof:<12}{r['liens_par_episode']:>15.2f}{r['noeuds_par_episode']:>15.2f}{mc:>19d}{r['part_top4']:>16.2f}")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / "injection_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nAucune fuite du groupe B détectée. -> results/metrics/injection_counts.csv")


if __name__ == "__main__":
    main()
