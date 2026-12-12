"""Évaluation : compare le plus court chemin recalculé et les DQN entraînés sur les 6 expériences.

Usage :
    python evaluate.py                                   # toutes les expériences, tous les modèles trouvés
    python evaluate.py --episodes 30 --experiments link_failures unseen_failures
    python evaluate.py --animate combined_incidents --animate-agent incident   # GIF d'un épisode

Les épisodes d'évaluation utilisent des graines disjointes de l'entraînement ; pour une graine
donnée, toutes les politiques voient exactement le même trafic et les mêmes incidents.
Sorties : results/metrics/*.json|csv, results/figures/*.png (+ GIF éventuel).
"""
from __future__ import annotations

import argparse
import csv
import json

from baselines.shortest_path import ShortestPathPolicy
from config import AGENT_LABELS, CFG, FIGURES_DIR, LOGS_DIR, METRICS_DIR, MODELS_DIR
from environment.network import describe_topology, generate_topology
from evaluation import plots
from evaluation.metrics import METRICS, aggregate, paired_bootstrap
from experiments import (combined_incidents, link_failures, node_failures, normal_traffic, traffic_peaks,
                         unseen_failures)

EXPERIMENTS = {m.NAME: m for m in (normal_traffic, traffic_peaks, link_failures, node_failures,
                                   combined_incidents, unseen_failures)}
AGENT_ORDER = ["shortest_path", "uniform", "stratified", "per", "incident"]


def load_policies(topo, only=None):
    pols = {"shortest_path": ShortestPathPolicy(CFG, topo)}
    from agents.dqn import DQNAgent, DQNPolicy                       # import tardif (torch)
    for kind in ("uniform", "stratified", "per", "incident"):
        path = MODELS_DIR / f"{kind}.pt"
        if path.exists() and (only is None or kind in only):
            pols[kind] = DQNPolicy(DQNAgent.load(path, CFG), kind)
        elif not path.exists():
            print(f"(modèle absent : {path.name} — lancer d'abord `python train.py`)")
    return pols


def hypothesis_table(res_by_exp):
    """Test de l'hypothèse : différences appariées (par graine) avec IC95 % par bootstrap."""
    pairs = [("stratified", "uniform"), ("per", "uniform"), ("incident", "uniform"),
             ("incident", "stratified"), ("incident", "per"),
             ("incident", "shortest_path"), ("uniform", "shortest_path")]
    keys = ["pdr", "incident_loss_rate", "delay_ms", "recovery_time_ms"]
    out = {}
    for exp, res in res_by_exp.items():
        out[exp] = {}
        for a, b in pairs:
            if a in res and b in res:
                out[exp][f"{a} - {b}"] = {
                    k: paired_bootstrap([e["metrics"][k] for e in res[a]], [e["metrics"][k] for e in res[b]])
                    for k in keys}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=CFG.eval_episodes)
    ap.add_argument("--experiments", nargs="*", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    ap.add_argument("--agents", nargs="*", default=None, choices=["uniform", "stratified", "per", "incident"])
    ap.add_argument("--animate", default=None, choices=list(EXPERIMENTS), help="enregistre un GIF d'un épisode")
    ap.add_argument("--animate-agent", default="incident")
    ap.add_argument("--live", action="store_true", help="avec --animate : affichage interactif au lieu du GIF")
    args = ap.parse_args()

    topo = generate_topology(CFG.topo_seed, CFG)
    print(describe_topology(topo))
    METRICS_DIR.mkdir(parents=True, exist_ok=True); FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    policies = load_policies(topo, args.agents)
    agents = [a for a in AGENT_ORDER if a in policies]
    print("politiques évaluées :", [AGENT_LABELS[a] for a in agents])

    res_by_exp, summary = {}, {}
    for name in args.experiments:
        res = EXPERIMENTS[name].run(CFG, topo, policies, args.episodes, CFG.eval_seed0)
        res_by_exp[name] = res
        summary[name] = {ag: aggregate([e["metrics"] for e in res[ag]]) for ag in agents}
        with open(METRICS_DIR / f"{name}_episodes.json", "w") as f:
            json.dump({ag: [e["metrics"] for e in res[ag]] for ag in agents}, f, indent=1)
        print(f"\n== {name} ({args.episodes} épisodes) ==")
        print(f"{'politique':<32}" + "".join(f"{k:>20}" for k, *_ in METRICS))
        for ag in agents:
            print(f"{AGENT_LABELS[ag]:<32}" + "".join(f"{summary[name][ag][k]['mean']:>20.2f}" for k, *_ in METRICS))

    with open(METRICS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(METRICS_DIR / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experience", "politique"] + [f"{k}_{s}" for k, *_ in METRICS for s in ("mean", "std")])
        for exp in summary:
            for ag in agents:
                w.writerow([exp, ag] + [round(summary[exp][ag][k][s], 4) for k, *_ in METRICS for s in ("mean", "std")])
    hyp = hypothesis_table(res_by_exp)
    with open(METRICS_DIR / "hypothesis.json", "w") as f:
        json.dump(hyp, f, indent=1)
    for pair in ("stratified - uniform", "per - uniform", "incident - uniform",
                 "incident - stratified", "incident - per"):
        print(f"\n== {pair} (différence appariée, IC95 %) ==")
        for exp, d in hyp.items():
            if pair in d:
                r = d[pair]
                print(f"{exp:<20} " + " | ".join(
                    f"{k}: {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]" for k, v in r.items()))

    # ---- graphiques
    exps = list(summary)
    plots.plot_overview(summary, exps, agents, FIGURES_DIR / "comparaison_globale.png")
    for key, label, unit, _ in METRICS:
        plots.plot_metric(summary, exps, agents, key, label, unit, FIGURES_DIR / f"metrique_{key}.png")
    plots.plot_seen_vs_unseen(summary, agents, FIGURES_DIR / "generalisation_vus_vs_non_vus.png")
    logs = {}
    for ag in ("uniform", "stratified", "per", "incident"):
        p = LOGS_DIR / f"{ag}_train.csv"
        if p.exists():
            with open(p) as f:
                logs[ag] = list(csv.DictReader(f))
    if logs:
        plots.plot_learning_curves(logs, FIGURES_DIR / "courbes_apprentissage.png")
    for exp in ("combined_incidents", "unseen_failures"):
        if exp in res_by_exp:
            plots.plot_timeline({ag: res_by_exp[exp][ag][0] for ag in agents}, CFG,
                                FIGURES_DIR / f"chronologie_{exp}.png", title=exp)
    from visualization.network_visualizer import animate_episode, draw_topology
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6)); draw_topology(topo, ax)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "topologie.png", dpi=140); plt.close(fig)
    if args.animate:
        if args.animate not in res_by_exp:
            res_by_exp[args.animate] = EXPERIMENTS[args.animate].run(CFG, topo, policies, 1, CFG.eval_seed0)
        ag = args.animate_agent if args.animate_agent in policies else agents[-1]
        det = res_by_exp[args.animate][ag][0]
        if args.live:
            from visualization.network_visualizer import show_live
            show_live(topo, det, CFG, title=AGENT_LABELS[ag])
        else:
            out = FIGURES_DIR / f"animation_{args.animate}_{ag}.gif"
            animate_episode(topo, det, CFG, out, title=AGENT_LABELS[ag])
            print("GIF :", out)
    print(f"\nFigures dans {FIGURES_DIR}")


if __name__ == "__main__":
    main()
