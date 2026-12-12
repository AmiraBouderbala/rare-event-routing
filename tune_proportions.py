"""Recherche des meilleures proportions du replay découpé par catégorie (sans priorités).

Les 5 catégories sont celles du simulateur, dans cet ordre : normal, pic, panne de lien, panne de nœud, surcharge.
Pour chaque combinaison : entraîne un DQN 'stratified', puis l'évalue (politique gloutonne) sur des
épisodes de VALIDATION (graines 50 000+, disjointes de l'entraînement et du test final 10 000+).
Score = perte moyenne pendant les incidents sur 4 scénarios (pics, pannes de liens, pannes de nœuds,
combiné) ; plus bas = mieux. Le PDR en trafic normal est affiché comme garde-fou.

Usage :
    python tune_proportions.py                                  # grille par défaut, 150 épisodes, graine 0
    python tune_proportions.py --episodes 100 --seeds 0 1       # recherche plus rapide / plus robuste
    python tune_proportions.py --grid "0.4,0.15,0.15,0.15,0.15;0.2,0.2,0.2,0.2,0.2"   # 5 valeurs par combinaison
Sorties : results/metrics/tuning_stratified.csv, results/metrics/stratified_best_props.json,
          modèles dans results/models/tuning/ ; le meilleur (graine 0) est copié en results/models/stratified.pt
          si --episodes vaut le nombre d'épisodes d'entraînement par défaut.
"""
from __future__ import annotations

import config                                         # doit être importé avant torch (voir config.py)
from config import CFG, METRICS_DIR, MODELS_DIR

import argparse
import csv
import dataclasses
import json
import shutil
import time

import numpy as np

from agents.dqn import DQNAgent, DQNPolicy
from environment.incidents import CATEGORIES
from environment.network import generate_topology
from evaluation.metrics import aggregate
from experiments import combined_incidents, link_failures, node_failures, normal_traffic, traffic_peaks
from experiments.common import evaluate_policies
from train import train_agent

# (normal, pic, panne de lien, panne de nœud, surcharge)
DEFAULT_GRID = [(0.60, 0.10, 0.10, 0.10, 0.10),       # peu de sur-échantillonnage des incidents
                (0.40, 0.15, 0.15, 0.15, 0.15),
                (0.30, 0.15, 0.20, 0.20, 0.15),       # mêmes quotas que le replay incident-aware (sans PER)
                (0.20, 0.20, 0.20, 0.20, 0.20),       # catégories équilibrées
                (0.10, 0.225, 0.225, 0.225, 0.225),   # très orienté incidents
                (0.30, 0.10, 0.25, 0.25, 0.10),       # orienté pannes
                (0.30, 0.25, 0.15, 0.15, 0.15)]       # orienté pics
VAL_SEED0 = 50_000
INCIDENT_SCENARIOS = [traffic_peaks, link_failures, node_failures, combined_incidents]


def validate(policy, cfg, topo, n_eval):
    """Retourne les scores de validation d'une politique."""
    inc_loss, pdr, delay = [], [], []
    for mod in INCIDENT_SCENARIOS:
        res = evaluate_policies(cfg, topo, mod.scenario(cfg), {"p": policy}, n_eval, VAL_SEED0)["p"]
        ag = aggregate([e["metrics"] for e in res])
        inc_loss.append(ag["incident_loss_rate"]["mean"]); pdr.append(ag["pdr"]["mean"]); delay.append(ag["delay_ms"]["mean"])
    res = evaluate_policies(cfg, topo, normal_traffic.scenario(cfg), {"p": policy}, n_eval, VAL_SEED0)["p"]
    pdr_normal = aggregate([e["metrics"] for e in res])["pdr"]["mean"]
    return dict(score=float(np.nanmean(inc_loss)), pdr=float(np.nanmean(pdr)),
                delay_ms=float(np.nanmean(delay)), pdr_normal=pdr_normal)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=CFG.train_episodes)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--eval-episodes", type=int, default=15)
    ap.add_argument("--train-freq", type=int, default=CFG.train_freq, help="1 mise à jour toutes les N transitions")
    ap.add_argument("--grid", default=None, help='5 valeurs par combinaison, séparées par ";"')
    args = ap.parse_args()
    grid = DEFAULT_GRID if not args.grid else [tuple(float(x) for x in g.split(",")) for g in args.grid.split(";")]
    assert all(len(g) == len(CATEGORIES) for g in grid), f"chaque combinaison doit avoir {len(CATEGORIES)} valeurs : {CATEGORIES}"
    topo = generate_topology(CFG.topo_seed, CFG)
    out_dir = MODELS_DIR / "tuning"; out_dir.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    rows, t0 = [], time.time()
    ref = MODELS_DIR / "uniform.pt"
    if ref.exists():                                       # référence : replay uniforme, mêmes épisodes de validation
        r = validate(DQNPolicy(DQNAgent.load(ref, CFG), "uniform"), CFG, topo, args.eval_episodes)
        print(f"[référence replay uniforme] score={r['score']:.2f} PDR={r['pdr']:.2f} délai={r['delay_ms']:.1f} "
              f"PDR normal={r['pdr_normal']:.2f}")
    for props in grid:
        cfg = dataclasses.replace(CFG, stratified_proportions=dict(zip(CATEGORIES, props)), train_freq=args.train_freq)
        tag = "_".join(f"{int(round(100 * x))}" for x in props)
        for seed in args.seeds:
            agent, _ = train_agent("stratified", cfg, topo, args.episodes, seed, verbose=False)
            agent.save(out_dir / f"stratified_{tag}_s{seed}.pt")
            r = validate(DQNPolicy(agent, "stratified"), cfg, topo, args.eval_episodes)
            rows.append(dict(zip(CATEGORIES, props), seed=seed, **r))
            print(f"props={props} graine={seed} | score={r['score']:.2f} PDR={r['pdr']:.2f} délai={r['delay_ms']:.1f} "
                  f"PDR normal={r['pdr_normal']:.2f} | {time.time() - t0:.0f}s", flush=True)

    with open(METRICS_DIR / "tuning_stratified.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # moyenne par combinaison sur les graines, puis classement
    summary = []
    for props in grid:
        rs = [r for r in rows if tuple(r[c] for c in CATEGORIES) == tuple(props)]
        summary.append(dict(props=props, **{k: float(np.mean([r[k] for r in rs]))
                                            for k in ("score", "pdr", "delay_ms", "pdr_normal")}))
    summary.sort(key=lambda d: (d["score"], d["delay_ms"]))
    print("\n== Classement (score = perte moyenne pendant incidents, plus bas = mieux) ==")
    print(f"{'normal':>7}{'pic':>7}{'lien':>7}{'nœud':>7}{'surch.':>7}{'score':>9}{'PDR':>8}{'délai':>8}{'PDR norm.':>11}")
    for d in summary:
        print("".join(f"{x:7.3f}" for x in d["props"])
              + f"{d['score']:9.2f}{d['pdr']:8.2f}{d['delay_ms']:8.1f}{d['pdr_normal']:11.2f}")
    best = summary[0]["props"]
    with open(METRICS_DIR / "stratified_best_props.json", "w") as f:
        json.dump(dict(zip(CATEGORIES, best)), f, indent=1)
    print("\nMeilleures proportions : " + ", ".join(f"{c}={v}" for c, v in zip(CATEGORIES, best)))
    tag = "_".join(f"{int(round(100 * x))}" for x in best)
    src = out_dir / f"stratified_{tag}_s0.pt"
    if args.episodes == CFG.train_episodes and src.exists():
        shutil.copy(src, MODELS_DIR / "stratified.pt")
        print("Modèle copié -> results/models/stratified.pt (prêt pour `python evaluate.py`)")
    else:
        props_str = ",".join(str(v) for v in best)
        print(f"Réentraîner avec les épisodes complets :\n  python train.py --agent stratified --props {props_str}")


if __name__ == "__main__":
    main()