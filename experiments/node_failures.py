"""Expérience 4 : pannes et surcharges de nœuds (nœuds du groupe A pour les pannes)."""
from __future__ import annotations

from config import Config, CFG
from environment.simulator import Scenario
from experiments.common import evaluate_policies

NAME = "node_failures"


def scenario(cfg: Config = CFG) -> Scenario:
    return Scenario("node_failures", cfg.base_rate, node_failure_rate=1 / 200, node_failure_pool="train",
                    overload_rate=1 / 150)


def run(cfg, topo, policies, n_episodes, seed0):
    return evaluate_policies(cfg, topo, scenario(cfg), policies, n_episodes, seed0)
