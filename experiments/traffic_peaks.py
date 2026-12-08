"""Expérience 2 : pics de trafic soudains (rares), sans panne."""
from __future__ import annotations

from config import Config, CFG
from environment.simulator import Scenario
from experiments.common import evaluate_policies

NAME = "traffic_peaks"


def scenario(cfg: Config = CFG) -> Scenario:
    return Scenario("peaks", cfg.base_rate, peak_event_rate=1 / 150, peak_mult=5.0, peak_duration=(30.0, 60.0))


def run(cfg, topo, policies, n_episodes, seed0):
    return evaluate_policies(cfg, topo, scenario(cfg), policies, n_episodes, seed0)
