"""Visualisation du réseau : topologie, pannes, surcharges, pics de trafic et acheminement des paquets."""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def layout(topo):
    return nx.spring_layout(topo.graph, seed=topo.seed)


def draw_topology(topo, ax=None, pos=None, highlight_groups=True):
    """Topologie statique ; liens du groupe A (entraînement) en bleu, groupe B (test) en orange."""
    ax = ax or plt.gca()
    pos = pos or layout(topo)
    G = topo.graph
    nx.draw_networkx_nodes(G, pos, node_color="#dddddd", edgecolors="black", node_size=380, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
    if highlight_groups:
        nx.draw_networkx_edges(G, pos, edgelist=topo.train_links, edge_color="#1f77b4", width=2, ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=topo.test_links, edge_color="#ff7f0e", width=2, ax=ax)
        ax.plot([], [], color="#1f77b4", label="groupe A (pannes à l'entraînement)")
        ax.plot([], [], color="#ff7f0e", label="groupe B (jamais en panne à l'entraînement)")
        ax.legend(loc="lower left", fontsize=8)
    else:
        nx.draw_networkx_edges(G, pos, edge_color="gray", ax=ax)
    ax.set_title(f"Topologie (seed={topo.seed}, {topo.n} nœuds, {G.number_of_edges()} liens)")
    ax.axis("off")
    return pos


def draw_state(ax, topo, pos, inc, t, trace, drops, cfg, title=""):
    """État du réseau à l'instant t : pannes (rouge), surcharges (orange), paquets en transit (bleu), pertes (croix)."""
    G = topo.graph
    ax.clear()
    dl, dn, ov = inc.down_links(t), inc.down_nodes(t), inc.overloaded_nodes(t)
    ok = [e for e in G.edges if tuple(sorted(e)) not in dl]
    nx.draw_networkx_edges(G, pos, edgelist=ok, edge_color="#9a9a9a", ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=list(dl), edge_color="red", style="dashed", width=2.5, ax=ax)
    colors = ["black" if v in dn else ("orange" if v in ov else "#d9e7f5") for v in G.nodes]
    nx.draw_networkx_nodes(G, pos, node_color=colors, edgecolors="black", node_size=380, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=8, font_color="white" if dn else "black", ax=ax)
    xs, ys = [], []
    for ts, ta, u, v, _ in trace:
        if ts <= t < ta:
            f = (t - ts) / max(ta - ts, 1e-9)
            xs.append(pos[u][0] + f * (pos[v][0] - pos[u][0]))
            ys.append(pos[u][1] + f * (pos[v][1] - pos[u][1]))
    ax.scatter(xs, ys, s=22, c="#1f77b4", zorder=5)
    for td, node in drops:
        if td <= t < td + 6.0:
            ax.scatter([pos[node][0]], [pos[node][1]], marker="x", c="red", s=70, zorder=6)
    flags = []
    if inc.peak_active(t): flags.append("PIC DE TRAFIC")
    if dl: flags.append(f"{len(dl)} lien(s) en panne")
    if dn: flags.append(f"{len(dn)} nœud(s) en panne")
    if ov: flags.append(f"{len(ov)} nœud(s) surchargé(s)")
    ax.set_title(f"{title}  t = {t:5.0f} ms   " + (" | ".join(flags) if flags else "réseau normal"), fontsize=10)
    ax.axis("off")


def animate_episode(topo, details, cfg, save_path, step_ms=2.0, fps=20, title=""):
    """Anime un épisode (`details` = résultat de run_episode(..., keep_details=True)) et l'enregistre en GIF."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    pos = layout(topo)
    drops = [(r["t_end"], r["where"]) for r in details["records"] if not r["delivered"]]
    times = np.arange(0.0, cfg.episode_ms, step_ms)
    fig, ax = plt.subplots(figsize=(7, 6))
    anim = FuncAnimation(fig, lambda k: draw_state(ax, topo, pos, details["inc"], times[k],
                                                   details["trace"], drops, cfg, title),
                         frames=len(times), interval=1000 / fps)
    anim.save(str(save_path), writer=PillowWriter(fps=fps))
    plt.close(fig)
    return save_path


def show_live(topo, details, cfg, step_ms=2.0, title=""):
    """Affichage interactif (fenêtre matplotlib) ; nécessite un environnement graphique."""
    pos = layout(topo)
    drops = [(r["t_end"], r["where"]) for r in details["records"] if not r["delivered"]]
    fig, ax = plt.subplots(figsize=(7, 6))
    plt.ion()
    for t in np.arange(0.0, cfg.episode_ms, step_ms):
        draw_state(ax, topo, pos, details["inc"], t, details["trace"], drops, cfg, title)
        plt.pause(0.03)
    plt.ioff(); plt.show()
