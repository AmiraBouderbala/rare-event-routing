"""Replay uniforme (baseline demandée) : les transitions sont tirées uniformément au hasard."""
from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """Tampon circulaire. Stocke (s, a, r, s', fin, masque_actions(s'), catégorie d'incident)."""

    def __init__(self, capacity: int, obs_dim: int, n_actions: int, rng: np.random.Generator):
        self.cap, self.rng = capacity, rng
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.m2 = np.zeros((capacity, n_actions), bool)
        self.cat = np.zeros(capacity, np.int8)
        self.ptr, self.size = 0, 0

    def __len__(self):
        return self.size

    def add(self, s, a, r, s2, done, mask2, cat=0):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i] = s, a, r, s2
        self.done[i], self.m2[i], self.cat[i] = float(done), mask2, cat
        self._on_add(i)
        self.ptr = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def _on_add(self, i):          # point d'extension (priorités dans la sous-classe PER)
        pass

    def _batch(self, idx, weights, keys):
        return dict(s=self.s[idx], a=self.a[idx], r=self.r[idx], s2=self.s2[idx], done=self.done[idx],
                    m2=self.m2[idx], w=np.asarray(weights, np.float32), keys=keys)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, batch_size)
        return self._batch(idx, np.ones(batch_size, np.float32), idx)

    def update_priorities(self, keys, td_errors):
        pass                        # sans objet pour le replay uniforme
