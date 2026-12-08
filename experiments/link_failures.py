"""Expérience 3 : pannes de liens du groupe A (vus à l'entraînement)."""
from __future__ import annotations

from config import Config, CFG
from environment.simulator import Scenario
from experiments.common import evaluate_policies

NAME = "link_failures"


def scenario(cfg: Config = CFG) -> Scenario:
    return Scenario("link_failures", cfg.base_rate, failure_rate=1 / 150, failure_pool="train")


def run(cfg, topo, policies, n_episodes, seed0):
    return evaluate_policies(cfg, topo, scenario(cfg), policies, n_episodes, seed0)
