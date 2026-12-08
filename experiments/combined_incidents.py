"""Expérience 5 : tous les incidents combinés (pics + pannes liens/nœuds + surcharges), groupe A."""
from __future__ import annotations

from config import Config, CFG
from environment.simulator import Scenario
from experiments.common import evaluate_policies

NAME = "combined_incidents"


def scenario(cfg: Config = CFG) -> Scenario:
    return Scenario("combined", cfg.base_rate, peak_event_rate=1 / 150, peak_mult=5.0,
                    failure_rate=1 / 200, failure_pool="train",
                    node_failure_rate=1 / 300, node_failure_pool="train", overload_rate=1 / 200)


def run(cfg, topo, policies, n_episodes, seed0):
    return evaluate_policies(cfg, topo, scenario(cfg), policies, n_episodes, seed0)
