"""Métriques d'évaluation : PDR, taux de perte, délai, débit, temps de récupération, perte pendant incidents, sauts."""
from __future__ import annotations

import numpy as np

METRICS = [
    # clé, libellé, unité, « plus grand = mieux »
    ("pdr", "PDR", "%", True),
    ("loss_rate", "Taux de perte", "%", False),
    ("delay_ms", "Délai moyen", "ms", False),
    ("throughput_mbps", "Débit utile", "Mbps", True),
    ("recovery_time_ms", "Temps de récupération", "ms", False),
    ("incident_loss_rate", "Perte pendant incidents", "%", False),
    ("hops", "Nombre de sauts", "sauts", False),
]


def recovery_times(records, link_events, node_events):
    """Temps de récupération de chaque panne (lien ou nœud).

    = durée entre le début de la panne et la dernière perte causée par cette panne (paquet envoyé
    vers l'élément en panne) pendant qu'elle est active. 0 si aucun paquet n'est perdu à cause d'elle.
    """
    out = []
    for kind, events, cause in (("link", link_events, "link_down"), ("node", node_events, "node_down")):
        for tf, elem, tr in events:
            ts = [r["t_end"] for r in records
                  if (not r["delivered"]) and r["cause"] == cause and r["elem"] == elem and tf <= r["t_end"] < tr]
            out.append(max(ts) - tf if ts else 0.0)
    return out


def compute_episode_metrics(records, inc, cfg):
    n = len(records)
    deliv = [r for r in records if r["delivered"]]
    lost = [r for r in records if not r["delivered"]]
    pdr = 100.0 * len(deliv) / n if n else float("nan")
    delays = np.array([r["delay"] for r in deliv]) if deliv else np.array([np.nan])
    bits = sum(r["size_bits"] for r in deliv)
    in_inc = [r for r in records if r["cat"] != "normal"]
    inc_lost = [r for r in in_inc if not r["delivered"]]
    rec = recovery_times(records, inc.link_events, inc.node_events)
    causes = {}
    for r in lost:
        causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    return dict(
        pdr=pdr, loss_rate=100.0 - pdr if n else float("nan"),
        delay_ms=float(np.nanmean(delays)), delay_p95_ms=float(np.nanpercentile(delays, 95)),
        throughput_mbps=bits / (cfg.episode_ms * 1e3),            # bits/ms / 1e3 = Mbps
        recovery_time_ms=float(np.mean(rec)) if rec else float("nan"),
        incident_loss_rate=100.0 * len(inc_lost) / len(in_inc) if in_inc else float("nan"),
        incident_lost_packets=len(inc_lost), n_incident_packets=len(in_inc),
        hops=float(np.mean([r["hops"] for r in deliv])) if deliv else float("nan"),
        n_packets=n, n_failures=len(rec), loss_causes=causes)


def aggregate(episodes):
    """Moyenne / écart-type / n par métrique (NaN ignorés) sur une liste de métriques d'épisodes."""
    out = {}
    for key, *_ in METRICS + [("delay_p95_ms",), ("incident_lost_packets",), ("n_packets",)]:
        v = np.array([e[key] for e in episodes], dtype=float)
        v = v[~np.isnan(v)]
        out[key] = dict(mean=float(v.mean()) if len(v) else float("nan"),
                        std=float(v.std()) if len(v) else float("nan"), n=int(len(v)))
    return out


def paired_bootstrap(a, b, n_boot=2000, seed=0):
    """Différence moyenne appariée (a - b) et IC à 95 % par bootstrap (épisodes appariés par graine)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = (a - b)[ok]
    if len(d) < 2:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=int(len(d)))
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(d, len(d)).mean() for _ in range(n_boot)])
    return dict(mean=float(d.mean()), lo=float(np.percentile(boots, 2.5)),
                hi=float(np.percentile(boots, 97.5)), n=int(len(d)))
