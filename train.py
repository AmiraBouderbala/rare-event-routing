"""Entraînement des agents DQN (replay uniforme, PER, incident-aware) sur un mélange de scénarios.

Usage :
    python train.py --agent all                # entraîne uniform, per et incident
    python train.py --agent uniform --episodes 200
    python train.py --quick                    # test rapide (15 épisodes)

Les 3 agents voient exactement la même suite d'épisodes (mêmes graines, mêmes scénarios) :
seule la stratégie de replay change. Les pannes utilisent uniquement les liens/nœuds du groupe A.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import time

import numpy as np

from config import BOOST_PROFILES, CFG, LOGS_DIR, MODELS_DIR
from environment.gym_env import RoutingEnv
from environment.incidents import CATEGORIES
from environment.network import describe_topology, generate_topology
from evaluation.metrics import compute_episode_metrics
from experiments import combined_incidents, link_failures, node_failures, normal_traffic, traffic_peaks
from experiments.boost import boost_scenario, check_training_pools, max_concurrent, train_config

# Mélange d'entraînement : les incidents restent des événements rares (faible taux d'arrivée dans chaque épisode)
TRAIN_MIX = [(normal_traffic, 0.20), (traffic_peaks, 0.15), (link_failures, 0.20),
             (node_failures, 0.25), (combined_incidents, 0.20)]


def train_agent(kind, cfg, topo, episodes, seed, verbose=True, boost=None):
    """`boost` = nom d'un profil de `config.BOOST_PROFILES` (injection de pannes à l'entraînement) ou None (code d'origine)."""
    from agents.dqn import DQNAgent                                   # import tardif (torch)
    env_cfg = train_config(cfg, boost) if boost else cfg              # seul l'environnement d'entraînement change
    env = RoutingEnv(TRAIN_MIX[0][0].scenario(cfg), topo, env_cfg)
    agent = DQNAgent(kind, env.obs_dim, env.N, cfg, seed=seed)
    rng = np.random.default_rng(seed)                                 # même suite de scénarios pour tous les agents
    probs = np.array([w for _, w in TRAIN_MIX]); probs /= probs.sum()
    rows, t0 = [], time.time()
    for ep in range(episodes):
        mod = TRAIN_MIX[int(rng.choice(len(TRAIN_MIX), p=probs))][0]
        agent.set_progress(ep / max(1, episodes))
        scn = mod.scenario(cfg)
        if boost:
            scn = boost_scenario(scn, boost, ep / max(1, episodes))
        obs, info = env.reset(seed=seed + ep, options={"scenario": scn})
        if boost:
            check_training_pools(env.sim.inc, topo)
        ret, n_tr, done = 0.0, 0, False
        while not done:
            a = agent.act(obs, info["action_mask"])
            obs, _, term, trunc, info = env.step(a)
            for tr in info["transitions"]:
                agent.observe(tr); ret += tr[2]; n_tr += 1
            agent.maybe_learn()
            done = term or trunc
        m = compute_episode_metrics(env.sim.records, env.sim.inc, cfg)
        inc = env.sim.inc                                             # pannes réellement injectées dans cet épisode
        rows.append(dict(episode=ep, scenario=mod.NAME, mean_reward=ret / max(1, n_tr), pdr=m["pdr"],
                         delay_ms=m["delay_ms"], incident_loss_rate=m["incident_loss_rate"],
                         n_link_fail=len(inc.link_events), n_node_fail=len(inc.node_events),
                         max_link_concurrent=max_concurrent(inc.link_events),
                         eps=agent.eps, loss=agent.last_loss, buffer=len(agent.buffer)))
        if verbose and (ep % 10 == 0 or ep == episodes - 1):
            print(f"[{kind}] ép. {ep + 1}/{episodes} | {mod.NAME:<18} PDR={m['pdr']:.1f}% délai={m['delay_ms']:.1f}ms "
                  f"ε={agent.eps:.2f} | {time.time() - t0:.0f}s", flush=True)
    return agent, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="all", choices=["all", "uniform", "per", "incident", "stratified"])
    ap.add_argument("--episodes", type=int, default=CFG.train_episodes)
    ap.add_argument("--seed", type=int, default=CFG.train_seed)
    ap.add_argument("--quick", action="store_true", help="test rapide : 15 épisodes")

    ap.add_argument("--boost", default=None, choices=list(BOOST_PROFILES),
                    help="profil d'injection de pannes à l'entraînement (modèles sauvés sous <agent>_<profil>_s<graine>.pt)")

    ap.add_argument("--props", default=None,
                    help="proportions du replay 'stratified' : normal,pic,panne_lien,panne_noeud,surcharge "
                         "(ex. 0.3,0.15,0.2,0.2,0.15)")

    args = ap.parse_args()
    episodes = 15 if args.quick else args.episodes
    cfg = CFG
    if args.props:
        vals = [float(x) for x in args.props.split(",")]
        assert len(vals) == len(CATEGORIES), f"--props attend {len(CATEGORIES)} valeurs : {CATEGORIES}"
        cfg = dataclasses.replace(CFG, stratified_proportions=dict(zip(CATEGORIES, vals)),
                                  category_weights=dict(zip(CATEGORIES, vals)))
    topo = generate_topology(cfg.topo_seed, cfg)
    print(describe_topology(topo))
    MODELS_DIR.mkdir(parents=True, exist_ok=True); LOGS_DIR.mkdir(parents=True, exist_ok=True)
    kinds = ["uniform", "per", "incident"] if args.agent == "all" else [args.agent]   # "all" n'inclut pas stratified
    for kind in kinds:
        agent, rows = train_agent(kind, cfg, topo, episodes, args.seed, boost=args.boost)
        stem = kind if args.boost is None else f"{kind}_{args.boost}_s{args.seed}"   # without --boost: original names
        agent.save(MODELS_DIR / f"{stem}.pt")
        with open(LOGS_DIR / f"{stem}_train.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"-> modèle : results/models/{stem}.pt | journal : results/logs/{stem}_train.csv")



if __name__ == "__main__":
    main()
