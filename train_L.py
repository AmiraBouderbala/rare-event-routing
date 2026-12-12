"""Entraîne DQN-L : DQN avec le bloc de variables L (voisins à 2 sauts) ajouté à l'état.

Mêmes conditions que les autres méthodes : même topologie, même mélange d'épisodes d'entraînement (train.TRAIN_MIX : trafic
normal, pics, pannes de liens, pannes de nœuds + surcharges, combiné), mêmes graines, même DQN et mêmes hyper-paramètres
(config.CFG). Seul l'état change (+ N * 3 entrées). Replay uniforme par défaut, comme le DQN uniforme.

Usage :
    python train_L.py --quick                   # test : 15 épisodes
    python train_L.py                           # dqnL_s0.pt (150 épisodes, graine 0)
    python train_L.py --seeds 0 1 2
    python train_L.py --kind incident           # option : bloc L + autre replay (dqnL_incident_s0.pt, quotas par défaut)
Modèles : results/models/dqnL[_<replay>]_s<graine>.pt ; journaux : results/logs/<même nom>_train.csv
"""
from __future__ import annotations

import config                                         # doit être importé avant torch (voir config.py)
from config import CFG, LOGS_DIR, MODELS_DIR

import argparse
import csv
import dataclasses

from environment.network import describe_topology, generate_topology
from train import train_agent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", default="uniform", choices=["uniform", "per", "incident", "stratified"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[CFG.train_seed])
    ap.add_argument("--episodes", type=int, default=CFG.train_episodes)
    ap.add_argument("--quick", action="store_true", help="15 épisodes, une seule graine")
    ap.add_argument("--force", action="store_true", help="réentraîne même si le modèle existe")
    args = ap.parse_args()
    episodes, seeds = (15, args.seeds[:1]) if args.quick else (args.episodes, args.seeds)
    cfg_L = dataclasses.replace(CFG, use_L=True)
    topo = generate_topology(CFG.topo_seed, CFG)
    print(describe_topology(topo))
    MODELS_DIR.mkdir(parents=True, exist_ok=True); LOGS_DIR.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        stem = ("dqnL" if args.kind == "uniform" else f"dqnL_{args.kind}") + f"_s{seed}"
        if (MODELS_DIR / f"{stem}.pt").exists() and not args.force:
            print(f"(déjà entraîné : {stem}.pt — sauté)"); continue
        print(f"\n=== {stem} : {episodes} épisodes ===", flush=True)
        agent, rows = train_agent(args.kind, cfg_L, topo, episodes, seed)
        agent.save(MODELS_DIR / f"{stem}.pt")
        with open(LOGS_DIR / f"{stem}_train.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"-> results/models/{stem}.pt")


if __name__ == "__main__":
    main()