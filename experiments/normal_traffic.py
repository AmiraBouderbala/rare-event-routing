"""Expérience 1 : trafic normal, aucun incident (référence)."""
from __future__ import annotations

from config import Config, CFG
from environment.simulator import Scenario
from experiments.common import evaluate_policies

NAME = "normal_traffic"


def scenario(cfg: Config = CFG) -> Scenario:
    return Scenario("normal", cfg.base_rate)


def run(cfg, topo, policies, n_episodes, seed0):
    return evaluate_policies(cfg, topo, scenario(cfg), policies, n_episodes, seed0)
