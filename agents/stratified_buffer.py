"""Replay découpé par catégorie d'incident (mêmes catégories que le replay incident-aware), SANS priorités.

Un `ReplayBuffer` uniforme par catégorie (normal, peak, link_fail, node_fail, overload). Chaque mini-lot est
composé selon des proportions choisies ; dans chaque catégorie le tirage est uniforme (pas de PER, pas de
poids d'importance). Mémoire totale identique au replay uniforme (capacité / 5 par catégorie).
"""
from __future__ import annotations

import numpy as np

from agents.replay_buffer import ReplayBuffer
from environment.incidents import CATEGORIES


class StratifiedReplayBuffer:
    def __init__(self, capacity, obs_dim, n_actions, rng, proportions: dict):
        self.rng = rng
        self.cap = capacity // len(CATEGORIES)
        self.bufs = [ReplayBuffer(self.cap, obs_dim, n_actions, rng) for _ in CATEGORIES]
        self.quota = np.array([proportions[c] for c in CATEGORIES], float)
        assert self.quota.min() >= 0 and self.quota.sum() > 0, "proportions invalides"
        self.quota /= self.quota.sum()

    @property
    def sizes(self):
        return {c: len(b) for c, b in zip(CATEGORIES, self.bufs)}

    def __len__(self):
        return sum(len(b) for b in self.bufs)

    def add(self, s, a, r, s2, done, mask2, cat=0):
        self.bufs[int(cat)].add(s, a, r, s2, done, mask2, cat)

    def sample(self, batch_size: int):
        nonempty = np.array([len(b) > 0 for b in self.bufs])
        w = self.quota * nonempty
        if w.sum() == 0:                       # quotas nuls sur les catégories non vides
            w = nonempty.astype(float)
        w = w / w.sum()                        # catégorie vide : son quota est redistribué
        counts = np.floor(batch_size * w).astype(int)
        for c in self.rng.choice(len(w), batch_size - counts.sum(), p=w):
            counts[c] += 1
        parts = []
        for c, k in enumerate(counts):
            if k == 0:
                continue
            b = self.bufs[c]
            idx = self.rng.integers(0, len(b), int(k))          # tirage uniforme dans la catégorie
            parts.append(b._batch(idx, np.ones(int(k), np.float32), c * self.cap + idx))
        return {key: np.concatenate([p[key] for p in parts])
                for key in ("s", "a", "r", "s2", "done", "m2", "w", "keys")}

    def update_priorities(self, keys, td_errors):
        pass                                   # pas de priorités

    def set_beta(self, beta):
        pass