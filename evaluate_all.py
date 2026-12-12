"""Comparaison GLOBALE de tous les modèles : baselines, approches seules, approche combinée, variantes 'boost'.

Charge automatiquement dans results/models/ :
  - le plus court chemin recalculé (baseline 1, sans fichier) ;
  - uniform.pt, stratified.pt, per.pt, incident.pt s'ils existent (baseline 2, approches seules, approche combinée) ;
  - tous les autres fichiers .pt de results/models/ (par défaut --extra "*") : modèles <agent>_<profil>[_<tag>]_s<graine>.pt
    de run_boost.py, incident_best.pt, etc. Utiliser --exclude pour en ignorer.
Les modèles qui ne diffèrent que par la graine d'entraînement (..._s0, ..._s1, ...) sont FUSIONNÉS en un seul
groupe : la métrique de chaque épisode d'évaluation est la moyenne sur ces graines. Les valeurs par graine sont
affichées et sauvegardées séparément (variabilité due à l'entraînement).

Usage :
    python evaluate_all.py                                         # 6 expériences, tous les modèles trouvés
    python evaluate_all.py --episodes 10 --experiments combined_incidents unseen_failures
    python evaluate_all.py --extra "incident_best" "incident_*_s*" --ref incident   # sélection précise
Sorties (sans écraser celles de evaluate.py) : results/metrics/all/, results/figures/all/.
Mêmes graines d'évaluation que evaluate.py (10000+) : les résultats des modèles communs sont identiques.
"""
from __future__ import annotations

import config                                         # doit être importé avant torch (voir config.py)
from config import AGENT_LABELS, CFG, FIGURES_DIR, METRICS_DIR, MODELS_DIR

import argparse
import csv
import dataclasses
import glob
import json
import os
import re

import numpy as np

from baselines.shortest_path import ShortestPathPolicy
from environment.network import generate_topology
from evaluation import plots
from evaluation.metrics import METRICS, aggregate, paired_bootstrap
from experiments import (combined_incidents, link_failures, node_failures, normal_traffic, traffic_peaks,
                         unseen_failures)

EXPERIMENTS = {m.NAME: m for m in (normal_traffic, traffic_peaks, link_failures, node_failures,
                                   combined_incidents, unseen_failures)}
CORE = ["shortest_path", "uniform", "stratified", "per", "incident"]
ORDER = CORE + ["per_final", "incident_final", "incident_multi_final", "dqnL"]     # ordre d'affichage
FINAL_LABELS = {"per_final": "DQN + PER (optimisé)", "incident_final": "Incident-aware (optimisé)",
                "incident_multi_final": "Incident-aware optimisé + multi"}
COLOR_OF = {"per_final": "per", "incident_final": "incident"}               # mêmes couleurs que les versions de base
PALETTE = ["#8c564b", "#e377c2", "#17becf", "#bcbd22", "#9467bd", "#393b79", "#ad494a", "#637939"]
NUM_KEYS = [k for k, *_ in METRICS] + ["delay_p95_ms", "incident_lost_packets", "n_packets"]
OUT_M, OUT_F = METRICS_DIR / "all", FIGURES_DIR / "all"


def _nanmean(v):
    v = np.array(v, float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if len(v) else float("nan")


def load_policies(topo, patterns, exclude, only=None):
    from agents.dqn import DQNAgent, DQNPolicy, LDQNPolicy           # import tardif (torch)                       # import tardif (torch)
    cfg_load = dataclasses.replace(CFG, buffer_capacity=1000)        # petit tampon : inutile à l'évaluation, économise la mémoire
    if only:                                                         # sélection exacte (ex. per_final -> per_final_s0, _s1...)
        names = []
        for tok in only:
            if tok == "shortest_path":
                continue
            found = ([tok] if (MODELS_DIR / f"{tok}.pt").exists() else
                     [os.path.splitext(os.path.basename(p))[0] for p in sorted(glob.glob(str(MODELS_DIR / f"{tok}_s[0-9]*.pt")))])
            if not found:
                print(f"(aucun modèle trouvé pour '{tok}')")
            names += found
    else:
        names = [n for n in CORE[1:] if (MODELS_DIR / f"{n}.pt").exists()]
        for pat in patterns:
            for p in sorted(glob.glob(str(MODELS_DIR / f"{pat}.pt"))):
                stem = os.path.splitext(os.path.basename(p))[0]
                if stem not in names and stem not in exclude:
                    names.append(stem)
    pols = {"shortest_path": ShortestPathPolicy(CFG, topo)}
    cfg_L, base_dim = dataclasses.replace(CFG, use_L=True), 10 * CFG.max_topology_nodes + 2
    for n in names:
        agent = DQNAgent.load(MODELS_DIR / f"{n}.pt", cfg_load)
        pols[n] = LDQNPolicy(agent, n, cfg_L) if agent.obs_dim > base_dim else DQNPolicy(agent, n)   # DQN-L détecté à la dimension
    return pols


def merge_seeds(res):
    """Fusionne <groupe>_s<k> en <groupe> : métrique de chaque épisode = moyenne sur les graines d'entraînement."""
    groups = {}
    for name in res:
        m = re.fullmatch(r"(.+)_s(\d+)", name)
        if m:
            groups.setdefault(m.group(1), []).append(name)
    out = {n: v for n, v in res.items() if not any(n in g for g in groups.values())}
    for g, names in groups.items():
        merged = []
        for i in range(len(res[names[0]])):
            ep = dict(res[names[0]][i])                              # garde trace / records de la 1re graine (épisode 0)
            ep["metrics"] = {k: _nanmean([res[n][i]["metrics"][k] for n in names]) for k in NUM_KEYS}
            merged.append(ep)
        out[g] = merged
    return out, groups


def label_of(name):
    return FINAL_LABELS.get(name) or AGENT_LABELS.get(name) or " + ".join(name.split("_"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=CFG.eval_episodes)
    ap.add_argument("--experiments", nargs="*", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    ap.add_argument("--extra", nargs="*", default=["*"], help="motifs de noms de modèles à ajouter (sans .pt)")
    ap.add_argument("--exclude", nargs="*", default=[], help="noms de modèles à ignorer")
    ap.add_argument("--only", nargs="*", default=None,
                    help="charge exactement ces modèles (ex. uniform stratified per_final incident_final incident_multi_final)")
    ap.add_argument("--out", default="all", help="sous-dossier de sortie dans results/metrics et results/figures")
    ap.add_argument("--ref", default="incident_final", help="politique de référence pour les différences appariées")
    ap.add_argument("--timeline-agents", nargs="*", default=None)
    args = ap.parse_args()

    global OUT_M, OUT_F
    OUT_M, OUT_F = METRICS_DIR / args.out, FIGURES_DIR / args.out
    topo = generate_topology(CFG.topo_seed, CFG)
    OUT_M.mkdir(parents=True, exist_ok=True); OUT_F.mkdir(parents=True, exist_ok=True)
    policies = load_policies(topo, args.extra, args.exclude, args.only)
    print("modèles chargés :", list(policies))

    summary, res_by_exp, per_seed, agents = {}, {}, [], None
    for name in args.experiments:
        raw = EXPERIMENTS[name].run(CFG, topo, policies, args.episodes, CFG.eval_seed0)
        res, groups = merge_seeds(raw)
        res_by_exp[name] = res
        agents = [a for a in ORDER if a in res] + sorted(a for a in res if a not in ORDER)
        summary[name] = {a: aggregate([e["metrics"] for e in res[a]]) for a in agents}
        for g, names in groups.items():                              # variabilité entre graines d'entraînement
            for n in names:
                ag = aggregate([e["metrics"] for e in raw[n]])
                per_seed.append(dict(experience=name, groupe=g, modele=n, pdr=ag["pdr"]["mean"],
                                     incident_loss_rate=ag["incident_loss_rate"]["mean"], delay_ms=ag["delay_ms"]["mean"]))
        print(f"\n== {name} ({args.episodes} épisodes) ==")
        print(f"{'politique':<34}" + "".join(f"{k:>20}" for k, *_ in METRICS))
        for a in agents:
            print(f"{label_of(a):<34}" + "".join(f"{summary[name][a][k]['mean']:>20.2f}" for k, *_ in METRICS))
        for g, names in groups.items():
            vals = [r["incident_loss_rate"] for r in per_seed if r["experience"] == name and r["groupe"] == g]
            print(f"   {g}: perte pendant incidents par graine = {[round(v, 2) for v in vals]}")

    with open(OUT_M / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(OUT_M / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experience", "politique"] + [f"{k}_{s}" for k, *_ in METRICS for s in ("mean", "std")])
        for exp in summary:
            for a in agents:
                w.writerow([exp, a] + [round(summary[exp][a][k][s], 4) for k, *_ in METRICS for s in ("mean", "std")])
    if per_seed:
        with open(OUT_M / "per_seed.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_seed[0])); w.writeheader(); w.writerows(per_seed)

    ref = args.ref if args.ref in agents else next(a for a in ("incident_final", "incident", "uniform") if a in agents)
    hyp = {}
    for exp, res in res_by_exp.items():
        hyp[exp] = {a: {k: paired_bootstrap([e["metrics"][k] for e in res[a]], [e["metrics"][k] for e in res[ref]])
                        for k in ("pdr", "incident_loss_rate", "delay_ms", "recovery_time_ms")}
                    for a in agents if a != ref}
    with open(OUT_M / f"differences_vs_{ref}.json", "w") as f:
        json.dump(hyp, f, indent=1)
    for exp in ("traffic_peaks", "combined_incidents", "unseen_failures"):
        if exp in hyp:
            print(f"\n== {exp} : politique - {ref} (différence appariée, IC95 %) ==")
            for a, d in hyp[exp].items():
                print(f"{label_of(a):<34}" + " | ".join(
                    f"{k}: {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]" for k, v in list(d.items())[:3]))

    # ---- graphiques (couleurs / libellés pour les modèles supplémentaires)
    extras = [a for a in agents if a not in CORE]
    for i, a in enumerate(extras):
        plots.COLORS[a] = plots.COLORS.get(COLOR_OF.get(a), PALETTE[i % len(PALETTE)])
    for a in agents:
        AGENT_LABELS[a] = label_of(a)
    exps = list(summary)
    plots.plot_overview(summary, exps, agents, OUT_F / "comparaison_globale_tous.png")
    for key, label, unit, _ in METRICS:
        plots.plot_metric(summary, exps, agents, key, label, unit, OUT_F / f"metrique_{key}.png")
    plots.plot_seen_vs_unseen(summary, agents, OUT_F / "generalisation_vus_vs_non_vus.png")
    tl = args.timeline_agents or [a for a in ORDER if a in agents]
    for exp in ("combined_incidents", "unseen_failures"):
        if exp in res_by_exp:
            plots.plot_timeline({a: res_by_exp[exp][a][0] for a in tl if a in res_by_exp[exp]}, CFG,
                                OUT_F / f"chronologie_{exp}.png", title=exp)
    print(f"\nRésultats : {OUT_M} | figures : {OUT_F}")


if __name__ == "__main__":
    main()