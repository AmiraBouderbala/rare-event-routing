"""Configuration globale du projet : topologie, simulateur, incidents, DQN, expériences.

Tous les hyper-paramètres sont centralisés ici (objet `CFG`) pour garantir la reproductibilité.
Les durées sont en millisecondes (ms), les débits en Mbps, les tailles de paquets en kB.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
LOGS_DIR = RESULTS_DIR / "logs"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"


@dataclass
class Config:
    # ------------------------------------------------------------------ Topologie
    topo_seed: int = 7
    min_nodes: int = 10
    max_topology_nodes: int = 20          # n tiré dans [min_nodes, max_topology_nodes]
    chord_ratio: float = 0.6              # nb de cordes aléatoires = chord_ratio * n
    link_max_bw_mbps: float = 100.0
    avail_bw_range_mbps: tuple = (3.0, 10.0)    # bande passante disponible (débit de service du lien)
    prop_delay_range_ms: tuple = (1.0, 5.0)

    # ------------------------------------------------------------------ Trafic / paquets
    packet_size_kb_range: tuple = (1.0, 2.0)
    max_hops: int = 20                    # TTL
    base_rate: float = 1.5                # paquets / ms (trafic normal)
    episode_ms: float = 400.0             # durée simulée d'un épisode
    dt_ms: float = 1.0                    # pas de génération du trafic / des incidents

    # ------------------------------------------------------------------ Files d'attente et nœuds
    link_queue_limit_ms: float = 15.0     # attente max dans la file d'un lien (sinon perte)
    proc_ms: float = 0.05                 # temps de traitement d'un paquet par un nœud
    node_queue_limit_ms: float = 8.0      # attente max dans un nœud (sinon perte)
    overload_factor: float = 100.0         # multiplicateur du temps de traitement d'un nœud surchargé

    # ------------------------------------------------------------------ Incidents
    incident_start_ms: float = 40.0       # pas d'incident avant (période de chauffe)
    incident_end_margin_ms: float = 40.0  # pas de nouvel incident dans les dernières ms
    failure_duration_ms: tuple = (40.0, 90.0)
    max_simultaneous_failures: int = 2
    overload_duration_ms: tuple = (40.0, 90.0)
    max_simultaneous_overloads: int = 1
    detection_delay_ms: float = 5.0       # délai de convergence du routage "global" après une panne
                                          # (plus court chemin recalculé + infos globales de l'état DQN)

    # ------------------------------------------------------------------ Récompense
    reward_delay_scale: float = 10.0      # r = -délai_du_saut / reward_delay_scale
    deliver_bonus: float = 5.0
    loss_penalty: float = 10.0

    # ------------------------------------------------------------------ DQN
    hidden: tuple = (128, 128)
    gamma: float = 0.98
    lr: float = 5e-4
    batch_size: int = 64
    buffer_capacity: int = 50_000
    learn_start: int = 1_000
    train_freq: int = 4                   # 1 mise à jour toutes les `train_freq` transitions
    target_update: int = 500              # copie du réseau cible (en mises à jour)
    grad_clip: float = 10.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.5           # fraction des épisodes pendant laquelle epsilon décroît
    # PER
    per_alpha: float = 0.6
    per_beta0: float = 0.4
    per_eps: float = 1e-3
    # Replay "conscient des incidents" : part de chaque catégorie dans un mini-lot
    category_weights: dict = field(default_factory=lambda: {
        "normal": 0.30, "peak": 0.15, "link_fail": 0.20, "node_fail": 0.20, "overload": 0.15})

    # ------------------------------------------------------------------ Entraînement / évaluation
        # Replay découpé par catégorie (sans priorités) : part de chaque catégorie dans un mini-lot (normalisée automatiquement)
    stratified_proportions: dict = field(default_factory=lambda: {
        "normal": 0.30, "peak": 0.15, "link_fail": 0.20, "node_fail": 0.20, "overload": 0.15})
    train_episodes: int = 150
    eval_episodes: int = 20
    train_seed: int = 0
    eval_seed0: int = 10_000              # graines d'évaluation disjointes de celles d'entraînement


CFG = Config()

AGENT_LABELS = {
    "shortest_path": "Plus court chemin (recalculé)",
    "uniform": "DQN (replay uniforme)",
    "per": "DQN + PER",
    "incident": "DQN incident-aware",
    "stratified": "Category-based DQN replay (pure)",
}
EXP_LABELS = {
    "normal_traffic": "Trafic normal",
    "traffic_peaks": "Pics de trafic",
    "link_failures": "Pannes de liens",
    "node_failures": "Pannes/surcharges de nœuds",
    "combined_incidents": "Incidents combinés",
    "unseen_failures": "Pannes non vues",
}
