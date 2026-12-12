"""Graphiques de comparaison : barres par métrique, vue d'ensemble, courbes d'apprentissage, chronologie, généralisation."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import AGENT_LABELS, EXP_LABELS
from evaluation.metrics import METRICS

COLORS = {"shortest_path": "#7f7f7f", "uniform": "#1f77b4", "per": "#2ca02c", "incident": "#d62728",
          "stratified": "#ff7f0e"}


def _bars(ax, summary, experiments, agents, key, unit):
    w = 0.8 / len(agents)
    x = np.arange(len(experiments))
    for i, ag in enumerate(agents):
        m = [summary[e][ag][key]["mean"] for e in experiments]
        s = [summary[e][ag][key]["std"] for e in experiments]
        ax.bar(x + (i - (len(agents) - 1) / 2) * w, np.nan_to_num(m), w, yerr=np.nan_to_num(s), capsize=2,
               color=COLORS.get(ag), label=AGENT_LABELS.get(ag, ag), alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([EXP_LABELS.get(e, e) for e in experiments], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(unit)
    ax.grid(axis="y", alpha=0.3)


def plot_metric(summary, experiments, agents, key, label, unit, path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _bars(ax, summary, experiments, agents, key, unit)
    ax.set_title(f"{label} (moyenne ± écart-type sur les épisodes)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_overview(summary, experiments, agents, path):
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    for ax, (key, label, unit, _) in zip(axes.flat, METRICS):
        _bars(ax, summary, experiments, agents, key, unit)
        ax.set_title(label)
    axes.flat[-1].axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, l, loc="center", fontsize=11)
    fig.suptitle("Comparaison des politiques de routage", fontsize=14)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_seen_vs_unseen(summary, agents, path, seen="combined_incidents", unseen="unseen_failures"):
    """Généralisation : mêmes incidents, éléments du groupe A (vus) vs groupe B (jamais vus)."""
    if seen not in summary or unseen not in summary:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (key, label, unit) in zip(axes, [("pdr", "PDR", "%"), ("incident_loss_rate", "Perte pendant incidents", "%"),
                                             ("delay_ms", "Délai moyen", "ms")]):
        _bars(ax, summary, [seen, unseen], agents, key, unit)
        ax.set_title(label)
    axes[0].legend(fontsize=8)
    fig.suptitle("Généralisation : pannes vues (groupe A) vs jamais vues (groupe B)")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_learning_curves(logs, path, window=10):
    """logs : {agent: [lignes du journal d'entraînement]}."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ag, rows in logs.items():
        for ax, key, label in zip(axes, ["mean_reward", "pdr", "delay_ms"],
                                  ["Récompense moyenne / transition", "PDR (%)", "Délai moyen (ms)"]):
            v = np.array([float(r[key]) for r in rows])
            k = min(window, len(v))
            sm = np.convolve(np.nan_to_num(v), np.ones(k) / k, mode="valid")
            ax.plot(np.arange(len(sm)) + k, sm, color=COLORS.get(ag), label=AGENT_LABELS.get(ag, ag))
            ax.set_title(label); ax.set_xlabel("épisode"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Courbes d'apprentissage (moyenne glissante, fenêtre {window})")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_timeline(details, cfg, path, bin_ms=10.0, title=""):
    """details : {politique: résultat d'épisode avec records / inc}. PDR par fenêtre de temps + incidents en fond."""
    first = next(iter(details.values()))
    inc = first["inc"]
    fig, ax = plt.subplots(figsize=(11, 4))
    for a, b in inc.peaks:
        ax.axvspan(a, b, color="#ffd27f", alpha=0.35)
    for tf, _, tr in inc.link_events + inc.node_events:
        ax.axvspan(tf, tr, color="#ff9999", alpha=0.35)
    for tf, _, tr in inc.ovl_events:
        ax.axvspan(tf, tr, color="#c9b3ff", alpha=0.35)
    edges = np.arange(0.0, cfg.episode_ms + bin_ms, bin_ms)
    for name, d in details.items():
        t = np.array([r["t_created"] for r in d["records"]])
        ok = np.array([r["delivered"] for r in d["records"]], float)
        pdr = [100 * ok[(t >= a) & (t < a + bin_ms)].mean() if ((t >= a) & (t < a + bin_ms)).any() else np.nan
               for a in edges[:-1]]
        ax.plot(edges[:-1] + bin_ms / 2, pdr, label=AGENT_LABELS.get(name, name), color=COLORS.get(name), lw=1.6)
    ax.set_xlabel("temps de création du paquet (ms)"); ax.set_ylabel(f"PDR par fenêtre de {bin_ms:.0f} ms (%)")
    ax.set_title((title + " — " if title else "") + "fond : pic de trafic (jaune), panne (rouge), surcharge (violet)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
