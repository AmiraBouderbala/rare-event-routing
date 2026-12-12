"""Valeurs OPTIMALES retenues après tuning, appliquées à tous les modèles « final » (train_final.py).

>>> À REMPLIR avec VOS résultats (au minimum PER_PARAMS) avant de lancer train_final.py. <<<
"""
from __future__ import annotations

import dataclasses

from config import Config
from environment.incidents import CATEGORIES

# Proportions optimales du replay par catégorie, ordre : normal, pic, panne de lien, panne de nœud, surcharge
# (issues de tune_proportions.py). Utilisées par le replay par catégorie ET par l'incident-aware.
BEST_PROPS = (0.048, 0.238, 0.238, 0.238, 0.238)

# Paramètres PER optimaux trouvés par votre tuning.  <<< REMPLACEZ ces valeurs par les vôtres >>>
PER_PARAMS = {"per_alpha": 0.8, "per_beta0": 0.4, "per_eps": 1e-5}

# Autres champs de `Config` modifiés par votre tuning, s'il y en a (ex. {"lr": 1e-3, "batch_size": 128}).
# Attention : ils s'appliquent à tous les modèles entraînés avec train_final.py.
OTHER: dict = {}


def final_cfg(base: Config) -> Config:
    over = {**PER_PARAMS, **OTHER}
    unknown = set(over) - {f.name for f in dataclasses.fields(Config)}
    if unknown:
        raise ValueError(f"champs inconnus dans PER_PARAMS / OTHER : {sorted(unknown)}")
    props = dict(zip(CATEGORIES, BEST_PROPS))
    return dataclasses.replace(base, stratified_proportions=props, category_weights=dict(props), **over)


def describe(cfg: Config) -> str:
    return (f"proportions (normal, pic, lien, nœud, surcharge) = {tuple(cfg.category_weights[c] for c in CATEGORIES)}\n"
            f"PER : alpha={cfg.per_alpha} beta0={cfg.per_beta0} eps={cfg.per_eps}\n"
            f"autres : lr={cfg.lr} gamma={cfg.gamma} batch={cfg.batch_size} capacité={cfg.buffer_capacity} "
            f"target_update={cfg.target_update} train_freq={cfg.train_freq}")