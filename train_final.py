"""Réentraîne les modèles FINAUX avec toutes les valeurs optimales de final_config.py.

Modèles (results/models/<nom>_s<graine>.pt, journaux results/logs/<nom>_s<graine>_train.csv) :
    per_final             DQN + PER (paramètres PER optimaux)
    incident_final        incident-aware (proportions optimales + paramètres PER optimaux)
    incident_multi_final  incident-aware final + injection de pannes du profil 'multi' de la collègue (--boost multi)
    uniform_final, stratified_final   à n'entraîner que si votre tuning a changé des paramètres communs à tous les agents

Usage :
    python train_final.py --quick                                  # test : 15 épisodes
    python train_final.py                                          # per_final, incident_final, incident_multi_final (graine 0)
    python train_final.py --models per_final incident_final --seeds 0 1 2
Un modèle déjà présent est sauté (sauf --force). Les anciens modèles (per.pt, incident.pt, ...) ne sont jamais écrasés.
Mêmes graines pour tous les modèles -> mêmes suites d'épisodes d'entraînement.
"""
from __future__ import annotations

import config                                         # doit être importé avant torch (voir config.py)
from config import CFG, LOGS_DIR, MODELS_DIR

import argparse
import csv

from environment.network import generate_topology
from final_config import describe, final_cfg
from train import train_agent

RECIPES = {                                           # nom -> (type d'agent, profil boost ou None)
    "uniform_final": ("uniform", None),
    "stratified_final": ("stratified", None),
    "per_final": ("per", None),
    "incident_final": ("incident", None),
    "incident_multi_final": ("incident", "multi"),
}
DEFAULT = ["per_final", "incident_final", "incident_multi_final"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=DEFAULT, choices=list(RECIPES))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--episodes", type=int, default=CFG.train_episodes)
    ap.add_argument("--quick", action="store_true", help="15 épisodes, une seule graine")
    ap.add_argument("--force", action="store_true", help="réentraîne même si le modèle existe")
    args = ap.parse_args()
    episodes, seeds = (15, args.seeds[:1]) if args.quick else (args.episodes, args.seeds)
    cfg = final_cfg(CFG)
    print("Valeurs utilisées pour l'entraînement :\n" + describe(cfg) + "\n", flush=True)
    topo = generate_topology(CFG.topo_seed, CFG)
    MODELS_DIR.mkdir(parents=True, exist_ok=True); LOGS_DIR.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for name in args.models:
            stem = f"{name}_s{seed}"
            if (MODELS_DIR / f"{stem}.pt").exists() and not args.force:
                print(f"(déjà entraîné : {stem}.pt — sauté)"); continue
            kind, boost = RECIPES[name]
            kwargs = {}
            if boost:
                from config import BOOST_PROFILES
                if boost not in BOOST_PROFILES:
                    raise SystemExit(f"profil boost '{boost}' absent de config.BOOST_PROFILES : {list(BOOST_PROFILES)}")
                kwargs["boost"] = boost
            print(f"\n=== {stem} : {episodes} épisodes ===", flush=True)
            agent, rows = train_agent(kind, cfg, topo, episodes, seed, **kwargs)
            agent.save(MODELS_DIR / f"{stem}.pt")
            with open(LOGS_DIR / f"{stem}_train.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            print(f"-> results/models/{stem}.pt")


if __name__ == "__main__":
    main()