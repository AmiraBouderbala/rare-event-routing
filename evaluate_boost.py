"""Évalue les modèles entraînés avec différents profils d'injection de pannes (même protocole que evaluate.py).

Usage :
    python evaluate_boost.py                                   # profils base freq multi target, graines 0 1 2
    python evaluate_boost.py --boosts base freq --seeds 0 --episodes 10 --experiments unseen_failures

Chaque modèle est évalué sur les scénarios (graines d'évaluation disjointes de l'entraînement, identiques pour tous).
Sorties : results/metrics/boost_summary.csv, boost_hypothesis.json (différences appariées vs « base », IC95 % bootstrap)
          results/figures/boost_comparaison.png
Métrique principale : perte pendant incidents (incident_loss_rate). Secondaires : récupération, délai (surtout en trafic normal).
"""
from __future__ import annotations

import argparse
import csv
import json
import warnings

import numpy as np

from baselines.shortest_path import ShortestPathPolicy
from config import BOOST_PROFILES, CFG, FIGURES_DIR, METRICS_DIR, MODELS_DIR
from environment.network import generate_topology
from evaluation.metrics import paired_bootstrap
from experiments import (combined_incidents, link_failures, node_failures, normal_traffic, traffic_peaks,
                         unseen_failures)

EXPERIMENTS = {m.NAME: m for m in (normal_traffic, traffic_peaks, link_failures, node_failures,
                                   combined_incidents, unseen_failures)}
KEYS = ["incident_loss_rate", "pdr", "delay_ms", "recovery_time_ms"]


def _mean(v):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.nanmean(v)) if len(v) and not np.all(np.isnan(v)) else float("nan")


def _std(v):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.nanstd(v)) if len(v) and not np.all(np.isnan(v)) else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="incident", choices=["uniform", "per", "incident"])
    ap.add_argument("--boosts", nargs="*", default=["base", "freq", "multi", "target"], choices=list(BOOST_PROFILES))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=CFG.eval_episodes)
    ap.add_argument("--experiments", nargs="*", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    args = ap.parse_args()

    topo = generate_topology(CFG.topo_seed, CFG)
    policies = {"shortest_path": ShortestPathPolicy(CFG, topo)}
    present = {b: [] for b in args.boosts}                              # profil -> graines dont le modèle existe
    paths = {(b, s): MODELS_DIR / f"{args.agent}_{b}_s{s}.pt" for b in args.boosts for s in args.seeds}
    if any(p.exists() for p in paths.values()):
        from agents.dqn import DQNAgent, DQNPolicy                      # import tardif (torch)
    for (b, s), p in paths.items():
        if p.exists():
            policies[f"{b}_s{s}"] = DQNPolicy(DQNAgent.load(p, CFG), args.agent); present[b].append(s)
        else:
            print(f"(modèle absent : {p.name} — lancer d'abord `python run_boost.py`)")
    print("modèles évalués :", {b: s for b, s in present.items() if s})

    res = {}                                                            # exp -> clé -> [métriques par épisode]
    for exp in args.experiments:
        out = EXPERIMENTS[exp].run(CFG, topo, policies, args.episodes, CFG.eval_seed0)
        res[exp] = {k: [e["metrics"] for e in v] for k, v in out.items()}
        print(f"évalué : {exp}", flush=True)

    def per_seed(exp, b, key):                                          # une valeur par graine d'entraînement
        return [_mean([m[key] for m in res[exp][f"{b}_s{s}"]]) for s in present[b]]

    rows = []
    for exp in res:
        sp = {k: _mean([m[k] for m in res[exp]["shortest_path"]]) for k in KEYS}
        rows.append([exp, "shortest_path", 0] + [x for k in KEYS for x in (round(sp[k], 4), 0.0)])
        for b in args.boosts:
            if present[b]:
                rows.append([exp, b, len(present[b])] + [x for k in KEYS for x in (
                    round(_mean(per_seed(exp, b, k)), 4), round(_std(per_seed(exp, b, k)), 4))])
    METRICS_DIR.mkdir(parents=True, exist_ok=True); FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / "boost_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experience", "profil", "n_graines"] + [f"{k}_{s}" for k in KEYS for s in ("mean", "std_graines")])
        w.writerows(rows)

    # ---- différences appariées vs base (épisodes d'évaluation appariés par graine, toutes graines concaténées)
    hyp = {}
    if present.get("base"):
        for exp in res:
            hyp[exp] = {}
            for b in args.boosts:
                seeds = [s for s in present[b] if s in present["base"]]
                if b == "base" or not seeds:
                    continue
                hyp[exp][f"{b} - base"] = {k: paired_bootstrap(
                    [m[k] for s in seeds for m in res[exp][f"{b}_s{s}"]],
                    [m[k] for s in seeds for m in res[exp][f"base_s{s}"]]) for k in KEYS}
        with open(METRICS_DIR / "boost_hypothesis.json", "w") as f:
            json.dump(hyp, f, indent=1)
        print("\n== Perte pendant incidents : profil - base (négatif = mieux), IC95 % ==")
        for exp, d in hyp.items():
            for name, r in d.items():
                v = r["incident_loss_rate"]
                print(f"{exp:<20}{name:<16}{v['mean']:+.2f} pts [{v['lo']:+.2f}, {v['hi']:+.2f}]")

    # ---- figure : 3 panneaux (incidents combinés, pannes non vues, délai en trafic normal)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("combined_incidents", "incident_loss_rate", "Perte pendant incidents (%)\nincidents combinés (pannes vues)"),
              ("unseen_failures", "incident_loss_rate", "Perte pendant incidents (%)\npannes NON vues"),
              ("normal_traffic", "delay_ms", "Délai moyen (ms)\ntrafic normal (ne doit pas se dégrader)")]
    panels = [p for p in panels if p[0] in res]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4), squeeze=False)
        bs = [b for b in args.boosts if present[b]]
        for ax, (exp, key, title) in zip(axes[0], panels):
            vals = [per_seed(exp, b, key) for b in bs]
            ax.bar(range(len(bs)), [_mean(v) for v in vals], yerr=[_std(v) for v in vals], capsize=4, alpha=.75)
            for i, v in enumerate(vals):
                ax.scatter([i] * len(v), v, color="k", s=14, zorder=3)
            ax.axhline(_mean([m[key] for m in res[exp]["shortest_path"]]), ls="--", color="gray", label="plus court chemin")
            ax.set_xticks(range(len(bs))); ax.set_xticklabels(bs); ax.set_title(title, fontsize=9); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(FIGURES_DIR / "boost_comparaison.png", dpi=140); plt.close(fig)
    print("\n-> results/metrics/boost_summary.csv | boost_hypothesis.json | figures/boost_comparaison.png")


if __name__ == "__main__":
    main()
