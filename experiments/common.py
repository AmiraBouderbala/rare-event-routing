"""Outils communs aux expériences : exécution d'un épisode et comparaison de politiques."""
from __future__ import annotations

from config import Config, CFG
from environment.gym_env import RoutingEnv
from environment.network import Topology
from evaluation.metrics import compute_episode_metrics


def run_episode(env: RoutingEnv, policy, seed: int, scenario, keep_details=False):
    """Joue un épisode complet (mêmes graines => mêmes trafic et incidents pour toutes les politiques)."""
    obs, info = env.reset(seed=seed, options={"scenario": scenario})
    if hasattr(policy, "reset"):
        policy.reset(env)
    done = False
    while not done:
        a = policy.act(env, obs, info["action_mask"])
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    res = {"metrics": compute_episode_metrics(env.sim.records, env.sim.inc, env.cfg)}
    if keep_details:
        res.update(records=list(env.sim.records), trace=list(env.sim.trace), inc=env.sim.inc)
    return res


def evaluate_policies(cfg: Config, topo: Topology, scenario, policies: dict, n_episodes: int, seed0: int):
    """Retourne {nom_politique: [résultat_épisode, ...]} ; le détail (trace, records) est gardé pour l'épisode 0."""
    env = RoutingEnv(scenario, topo, cfg)
    out = {name: [] for name in policies}
    for k in range(n_episodes):
        for name, pol in policies.items():
            out[name].append(run_episode(env, pol, seed0 + k, scenario, keep_details=(k == 0)))
    return out
