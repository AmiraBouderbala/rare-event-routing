"""DQN standard (réseau cible, perte de Huber, ε-greedy avec masque d'actions) et politique d'évaluation.

Le type de replay choisit la variante :
  - "uniform"  : DQN avec replay uniforme (baseline demandée)
  - "per"      : DQN + Prioritized Experience Replay
  - "incident" : DQN + replays séparés par type d'incident (PER dans chaque catégorie) — méthode proposée
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from agents.model import QNetwork
from agents.prioritized_buffer import IncidentAwareReplayBuffer, PrioritizedReplayBuffer
from agents.replay_buffer import ReplayBuffer
from agents.stratified_buffer import StratifiedReplayBuffer
from config import Config, CFG
from environment.features import l_block

KINDS = ("uniform", "per", "incident", "stratified")


def make_buffer(kind, obs_dim, n_actions, cfg: Config, rng):
    if kind == "uniform":
        return ReplayBuffer(cfg.buffer_capacity, obs_dim, n_actions, rng)
    if kind == "per":
        return PrioritizedReplayBuffer(cfg.buffer_capacity, obs_dim, n_actions, rng,
                                       cfg.per_alpha, cfg.per_beta0, cfg.per_eps)
    if kind == "incident":
        return IncidentAwareReplayBuffer(cfg.buffer_capacity, obs_dim, n_actions, rng, cfg)
    
    if kind == "stratified":
        return StratifiedReplayBuffer(cfg.buffer_capacity, obs_dim, n_actions, rng, cfg.stratified_proportions)
    raise ValueError(f"type de replay inconnu : {kind}")


class DQNAgent:
    def __init__(self, kind: str, obs_dim: int, n_actions: int, cfg: Config = CFG, seed: int = 0):
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.kind, self.cfg, self.obs_dim, self.n_actions = kind, cfg, obs_dim, n_actions
        self.rng = np.random.default_rng(seed)
        self.q = QNetwork(obs_dim, n_actions, cfg.hidden)
        self.target = QNetwork(obs_dim, n_actions, cfg.hidden)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer = make_buffer(kind, obs_dim, n_actions, cfg, self.rng)
        self.eps = cfg.eps_start
        self.n_seen = self.n_learn = self._since_learn = 0
        self.last_loss = float("nan")

    # ------------------------------------------------------------------ progression de l'entraînement
    def set_progress(self, frac: float):
        """frac ∈ [0, 1] : avancement de l'entraînement (décroissance de ε, croissance de β pour PER)."""
        c = self.cfg
        self.eps = max(c.eps_end, c.eps_start - (c.eps_start - c.eps_end) * min(1.0, frac / c.eps_decay_frac))
        beta = c.per_beta0 + (1.0 - c.per_beta0) * frac
        if hasattr(self.buffer, "set_beta"):
            self.buffer.set_beta(beta)
        elif hasattr(self.buffer, "beta"):
            self.buffer.beta = beta

    # ------------------------------------------------------------------ action
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.q(torch.from_numpy(obs).float().unsqueeze(0)).squeeze(0).numpy()

    def act(self, obs, mask, greedy: bool = False) -> int:
        if (not greedy) and self.rng.random() < self.eps:
            return int(self.rng.choice(np.flatnonzero(mask)))
        q = self.q_values(obs)
        q[~mask] = -np.inf
        return int(np.argmax(q))

    # ------------------------------------------------------------------ apprentissage
    def observe(self, tr):
        self.buffer.add(*tr)
        self.n_seen += 1
        self._since_learn += 1

    def maybe_learn(self):
        c = self.cfg
        if len(self.buffer) < c.learn_start or self._since_learn < c.train_freq:
            return
        self._since_learn = 0
        self.learn()

    def learn(self):
        c = self.cfg
        b = self.buffer.sample(c.batch_size)
        s, s2 = torch.from_numpy(b["s"]), torch.from_numpy(b["s2"])
        a = torch.from_numpy(b["a"]).unsqueeze(1)
        r, done = torch.from_numpy(b["r"]), torch.from_numpy(b["done"])
        m2, w = torch.from_numpy(b["m2"]), torch.from_numpy(b["w"])
        q_sa = self.q(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            q2 = self.target(s2).masked_fill(~m2, -1e9).max(1).values        # max sur les voisins valides
            y = r + c.gamma * (1.0 - done) * q2
        td = y - q_sa
        loss = (w * F.smooth_l1_loss(q_sa, y, reduction="none")).mean()
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), c.grad_clip)
        self.opt.step()
        self.buffer.update_priorities(b["keys"], td.detach().numpy())
        self.n_learn += 1
        self.last_loss = float(loss.item())
        if self.n_learn % c.target_update == 0:
            self.target.load_state_dict(self.q.state_dict())

    # ------------------------------------------------------------------ sauvegarde
    def save(self, path):
        torch.save({"kind": self.kind, "q": self.q.state_dict(), "obs_dim": self.obs_dim,
                    "n_actions": self.n_actions}, path)

    @classmethod
    def load(cls, path, cfg: Config = CFG):
        ck = torch.load(path, map_location="cpu")
        agent = cls(ck["kind"], ck["obs_dim"], ck["n_actions"], cfg)
        agent.q.load_state_dict(ck["q"])
        agent.target.load_state_dict(ck["q"])
        agent.eps = 0.0
        return agent


class DQNPolicy:
    """Politique gloutonne (ε = 0) d'un agent entraîné, utilisée à l'évaluation."""

    def __init__(self, agent: DQNAgent, name: str):
        self.agent, self.name = agent, name

    def reset(self, env=None):
        pass

    def act(self, env, obs, mask):
        return self.agent.act(obs, mask, greedy=True)
    
class LDQNPolicy(DQNPolicy):
    """Politique d'un agent DQN-L à l'évaluation : l'environnement d'évaluation fournit l'état de base,
    on y ajoute le bloc L (même fonction que pendant l'entraînement)."""

    def __init__(self, agent: DQNAgent, name: str, cfg_L: Config):
        super().__init__(agent, name)
        self.cfg_L = cfg_L

    def act(self, env, obs, mask):
        if obs.shape[0] < self.agent.obs_dim:
            p, t = env.current_packet, env.current_time
            obs = np.concatenate([obs, l_block(env.sim, p.node, p.dst, t, self.cfg_L)]).astype(np.float32)
        return self.agent.act(obs, mask, greedy=True)
