"""Entraîne un agent avec chaque profil d'injection de pannes et chaque graine (les mêmes pour tous les profils).

Usage :
    python run_boost.py --quick                                          # test : 15 épisodes, 1 graine
    python run_boost.py --boosts base freq multi target --seeds 0 1 2    # expérience complète (agent incident-aware)
    python run_boost.py --agent uniform --boosts base freq --seeds 0 1 2

Modèles : results/models/<agent>_<profil>_s<graine>.pt ; journaux : results/logs/<agent>_<profil>_s<graine>_train.csv
(les modèles d'origine `uniform.pt`, `per.pt`, `incident.pt` ne sont jamais écrasés). Un modèle déjà présent est sauté,
sauf avec --force.
"""
from __future__ import annotations

import argparse
import csv

from config import BOOST_PROFILES, CFG, LOGS_DIR, MODELS_DIR
from environment.network import generate_topology
from train import train_agent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="incident", choices=["uniform", "per", "incident"])
    ap.add_argument("--boosts", nargs="*", default=["base", "freq", "multi", "target"], choices=list(BOOST_PROFILES))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=CFG.train_episodes)
    ap.add_argument("--quick", action="store_true", help="15 épisodes, une seule graine")
    ap.add_argument("--force", action="store_true", help="réentraîne même si le modèle existe")
    args = ap.parse_args()
    episodes, seeds = (15, args.seeds[:1]) if args.quick else (args.episodes, args.seeds)
    topo = generate_topology(CFG.topo_seed, CFG)
    MODELS_DIR.mkdir(parents=True, exist_ok=True); LOGS_DIR.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for boost in args.boosts:
            stem = f"{args.agent}_{boost}_s{seed}"
            if (MODELS_DIR / f"{stem}.pt").exists() and not args.force:
                print(f"(déjà entraîné : {stem}.pt — sauté)"); continue
            print(f"\n=== {stem} : {episodes} épisodes ===", flush=True)
            agent, rows = train_agent(args.agent, CFG, topo, episodes, seed, boost=boost)
            agent.save(MODELS_DIR / f"{stem}.pt")
            with open(LOGS_DIR / f"{stem}_train.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            print(f"-> results/models/{stem}.pt")


if __name__ == "__main__":
    main()
