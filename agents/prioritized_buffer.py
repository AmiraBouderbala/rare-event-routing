"""Replay priorisé (PER) et replay « conscient des incidents » (un tampon PER par catégorie d'incident)."""
from __future__ import annotations

import numpy as np

from agents.replay_buffer import ReplayBuffer
from environment.incidents import CATEGORIES


class PrioritizedReplayBuffer(ReplayBuffer):
    """PER proportionnel : P(i) ∝ p_i^alpha, avec poids d'importance (N·P(i))^-beta."""

    def __init__(self, capacity, obs_dim, n_actions, rng, alpha=0.6, beta=0.4, eps=1e-3):
        super().__init__(capacity, obs_dim, n_actions, rng)
        self.alpha, self.beta, self.eps = alpha, beta, eps
        self.prio = np.zeros(capacity, np.float64)
        self.max_prio = 1.0

    def _on_add(self, i):
        self.prio[i] = self.max_prio           # une nouvelle transition est vue au moins une fois

    def sample_indices(self, n: int):
        """Tire n indices ∝ p^alpha. Retourne (indices, probabilités locales)."""
        p = self.prio[: self.size] ** self.alpha
        p = p / p.sum()
        idx = self.rng.choice(self.size, n, p=p)
        return idx, p[idx]

    def sample(self, batch_size: int):
        idx, prob = self.sample_indices(batch_size)
        w = (self.size * prob) ** (-self.beta)
        return self._batch(idx, w / w.max(), idx)

    def update_priorities(self, keys, td_errors):
        pr = np.abs(td_errors) + self.eps
        self.prio[keys] = pr
        self.max_prio = max(self.max_prio, float(pr.max()))


class IncidentAwareReplayBuffer:
    """Un tampon PER par catégorie d'incident (normal, pic, panne de lien, panne de nœud, surcharge).

    - Les transitions rares (pannes, surcharges) ne sont pas écrasées par les transitions « normales »,
      beaucoup plus nombreuses (même mémoire totale que le replay uniforme : capacité / nb de catégories).
    - Chaque mini-lot respecte des quotas par catégorie (`cfg.category_weights`) : les incidents sont sur-échantillonnés.
    - À l'intérieur d'une catégorie, l'échantillonnage est priorisé par l'erreur TD (PER).
    - Les poids d'importance corrigent le biais dû aux quotas et aux priorités.
    """

    def __init__(self, capacity, obs_dim, n_actions, rng, cfg):
        self.rng, self.cfg = rng, cfg
        self.per_cap = capacity // len(CATEGORIES)
        self.bufs = [PrioritizedReplayBuffer(self.per_cap, obs_dim, n_actions, rng,
                                             cfg.per_alpha, cfg.per_beta0, cfg.per_eps) for _ in CATEGORIES]
        self.quota = np.array([cfg.category_weights[c] for c in CATEGORIES], float)
        self.beta = cfg.per_beta0

    @property
    def sizes(self):
        return {c: len(b) for c, b in zip(CATEGORIES, self.bufs)}

    def __len__(self):
        return sum(len(b) for b in self.bufs)

    def add(self, s, a, r, s2, done, mask2, cat=0):
        self.bufs[int(cat)].add(s, a, r, s2, done, mask2, cat)

    def sample(self, batch_size: int):
        ne = np.array([len(b) > 0 for b in self.bufs])
        w = self.quota * ne
        w = w / w.sum()
        counts = np.floor(batch_size * w).astype(int)
        for c in self.rng.choice(len(w), batch_size - counts.sum(), p=w):    # répartit le reste
            counts[c] += 1
        parts, probs, keys = [], [], []
        for c, k in enumerate(counts):
            if k == 0:
                continue
            idx, prob = self.bufs[c].sample_indices(int(k))
            parts.append(self.bufs[c]._batch(idx, np.ones(k), idx))
            probs.append(w[c] * prob)                       # probabilité globale de tirer la transition
            keys.append(c * self.per_cap + idx)
        out = {k: np.concatenate([p[k] for p in parts]) for k in ("s", "a", "r", "s2", "done", "m2")}
        prob = np.concatenate(probs)
        iw = (len(self) * prob) ** (-self.beta)
        out["w"] = (iw / iw.max()).astype(np.float32)
        out["keys"] = np.concatenate(keys)
        return out

    def update_priorities(self, keys, td_errors):
        cats, local = keys // self.per_cap, keys % self.per_cap
        for c in np.unique(cats):
            m = cats == c
            self.bufs[c].update_priorities(local[m], td_errors[m])

    def set_beta(self, beta):
        self.beta = beta
