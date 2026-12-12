"""Graphique du choix des proportions du replay découpé par catégorie (sans priorités).

Lit les résultats de la recherche (grille : results/metrics/tuning_stratified.csv, ou adaptative :
results/metrics/tuning_adaptive_*.json) et trace :
  - à gauche : le score de chaque combinaison (perte moyenne pendant incidents, plus bas = mieux), la meilleure en rouge ;
  - à droite : score en fonction de la part de trafic normal, avec l'ordre d'évaluation (1, 2, 3...) et le chemin suivi.
Usage :
    python plot_tuning.py --ref 2.51                  # --ref : score du DQN uniforme sur la même validation (optionnel)
    python plot_tuning.py --source adaptive --ref 2.51
    python plot_tuning.py --file results/metrics/tuning_adaptive_e150_v8_s0.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import FIGURES_DIR, METRICS_DIR

CATS = ["normal", "peak", "link_fail", "node_fail", "overload"]
SHORT = ["N", "P", "L", "Nd", "S"]


def load_csv(path):
    groups = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            k = tuple(round(float(row[c]), 3) for c in CATS)
            groups.setdefault(k, []).append(float(row["score"]))
    return [dict(props=k, score=float(np.mean(v)), err=float(np.std(v) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
            for k, v in groups.items()]


def load_json(path):
    cache = json.load(open(path))
    return [dict(props=tuple(round(x, 3) for x in r["props"]), score=r["score"], err=0.0) for r in cache.values()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["auto", "csv", "adaptive"], default="auto")
    ap.add_argument("--file", default=None)
    ap.add_argument("--ref", type=float, default=None, help="score du DQN uniforme (validation) pour la ligne de référence")
    ap.add_argument("--out", default=str(FIGURES_DIR / "choix_proportions.png"))
    args = ap.parse_args()

    if args.file:
        pts = load_json(args.file) if args.file.endswith(".json") else load_csv(args.file)
    else:
        ad = sorted(glob.glob(str(METRICS_DIR / "tuning_adaptive_*.json")), key=os.path.getmtime)
        csv_path = METRICS_DIR / "tuning_stratified.csv"
        if args.source == "adaptive" or (args.source == "auto" and ad):
            pts = load_json(ad[-1]); print("source :", ad[-1])
        else:
            pts = load_csv(csv_path); print("source :", csv_path)
    assert pts, "aucun résultat trouvé"
    best = min(pts, key=lambda p: p["score"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, max(4, 0.55 * len(pts) + 2.5)))
    order = sorted(range(len(pts)), key=lambda i: pts[i]["score"], reverse=True)       # meilleur en haut
    labels = ["  ".join(f"{s} {100 * v:g}" for s, v in zip(SHORT, pts[i]["props"])) for i in order]
    colors = ["#d62728" if pts[i] is best else "#1f77b4" for i in order]
    ax1.barh(range(len(order)), [pts[i]["score"] for i in order], xerr=[pts[i]["err"] for i in order],
             color=colors, capsize=3)
    for y, i in enumerate(order):
        ax1.text(pts[i]["score"], y, f" {pts[i]['score']:.2f}", va="center", fontsize=8)
    ax1.set_yticks(range(len(order))); ax1.set_yticklabels(labels, fontsize=8)
    if args.ref is not None:
        ax1.axvline(args.ref, color="gray", ls="--", label=f"DQN uniforme ({args.ref:.2f})"); ax1.legend(fontsize=8)
    lo = min(p["score"] for p in pts) * 0.9
    ax1.set_xlim(lo, max(p["score"] for p in pts + ([dict(score=args.ref)] if args.ref else [])) * 1.08)
    ax1.set_xlabel("perte moyenne pendant les incidents (%) — plus bas = mieux")
    ax1.set_title("Score de chaque combinaison (N=normal P=pic L=lien Nd=nœud S=surcharge, en %)")

    xs = [p["props"][0] for p in pts]; ys = [p["score"] for p in pts]
    ax2.plot(xs, ys, "-", color="lightgray", zorder=1)                                  # chemin dans l'ordre d'évaluation
    ax2.scatter(xs, ys, c=["#d62728" if p is best else "#1f77b4" for p in pts], zorder=2, s=70)
    for n, (x, y) in enumerate(zip(xs, ys), 1):
        ax2.annotate(str(n), (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
    if args.ref is not None:
        ax2.axhline(args.ref, color="gray", ls="--")
    ax2.set_xlabel("part de trafic normal dans le mini-lot"); ax2.set_ylabel("score (perte pendant incidents, %)")
    ax2.set_title("Ordre d'évaluation (1 = premier essai) et chemin suivi"); ax2.grid(alpha=0.3)
    fig.suptitle("Choix des proportions du replay par catégorie — meilleure : "
                 + ", ".join(f"{c}={v:g}" for c, v in zip(CATS, best["props"])), fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=140); print("figure :", args.out)


if __name__ == "__main__":
    main()