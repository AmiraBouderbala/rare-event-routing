"""Injection de pannes à l'ENTRAÎNEMENT (piste « provoquer volontairement plus de pannes »).

Un profil (cf. `config.BOOST_PROFILES`) modifie uniquement la génération des pannes de liens et de nœuds
pendant l'entraînement : taux, durées, nombre de pannes simultanées, tirage ciblé par betweenness.
Les scénarios d'évaluation ne passent jamais par ce module.
"""
from __future__ import annotations

from dataclasses import replace

from config import BOOST_PROFILES, Config


def train_config(cfg: Config, profile: str) -> Config:
    """Copie de la config pour l'ENVIRONNEMENT d'entraînement (durées / pannes simultanées du profil).

    L'agent DQN, lui, garde la config d'origine : ses hyper-paramètres ne changent pas.
    """
    p = BOOST_PROFILES[profile]
    kw = {}
    if p["duration"] is not None:
        kw["failure_duration_ms"] = tuple(p["duration"])
    if p["max_sim"] is not None:
        kw["max_simultaneous_failures"] = int(p["max_sim"])
    return replace(cfg, **kw)


def boost_scenario(scn, profile: str, progress: float = 0.0):
    """Scénario d'entraînement avec taux de pannes multipliés. `progress` ∈ [0,1] sert au profil progressif."""
    p = BOOST_PROFILES[profile]
    m = p["rate_mult"]
    if p["rate_mult_end"] is not None:
        m = m + (p["rate_mult_end"] - m) * progress
    return replace(scn, failure_rate=scn.failure_rate * m, node_failure_rate=scn.node_failure_rate * m,
                   failure_target=p["target"])


def max_concurrent(events) -> int:
    """Nombre maximal de pannes simultanées dans une liste d'événements (t_panne, élément, t_réparation)."""
    pts = sorted([(tf, 1) for tf, _, _ in events] + [(tr, -1) for _, _, tr in events], key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in pts:
        cur += d
        best = max(best, cur)
    return best


def check_training_pools(inc, topo):
    """Garde-fou : à l'entraînement, seuls les liens/nœuds du groupe A peuvent tomber en panne."""
    train_l, train_n = set(topo.train_links), set(topo.train_nodes)
    bad_l = {e for _, e, _ in inc.link_events if e not in train_l}
    bad_n = {v for _, v, _ in inc.node_events if v not in train_n}
    if bad_l or bad_n:
        raise RuntimeError(f"fuite du groupe B à l'entraînement : liens {bad_l}, nœuds {bad_n}")
