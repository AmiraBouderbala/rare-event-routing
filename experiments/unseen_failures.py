"""Expérience 6 : généralisation — pannes de liens (groupe B) et de nœuds (groupe B) JAMAIS vus à l'entraînement."""
from __future__ import annotations

from config import Config, CFG
from environment.simulator import Scenario
from experiments.common import evaluate_policies

NAME = "unseen_failures"


def scenario(cfg: Config = CFG) -> Scenario:
    return Scenario("unseen", cfg.base_rate, peak_event_rate=1 / 150, peak_mult=5.0,
                    failure_rate=1 / 200, failure_pool="test",
                    node_failure_rate=1 / 300, node_failure_pool="test", overload_rate=1 / 200)


def run(cfg, topo, policies, n_episodes, seed0):
    return evaluate_policies(cfg, topo, scenario(cfg), policies, n_episodes, seed0)
