"""Recherche ADAPTATIVE des proportions du replay découpé par catégorie (sans priorités).

Le prochain essai dépend des résultats précédents : recherche locale par coordonnées à partir d'une
combinaison de départ. Déplacements : part de trafic normal (+/-) et part de chaque type d'incident (+/-,
le reste est redistribué proportionnellement). Un déplacement n'est accepté que s'il améliore le score
d'au moins `--margin` (évite de suivre le bruit). Après un succès, on retente le même déplacement.
Quand plus rien ne s'améliore, les pas sont divisés par 2.

Score = perte moyenne pendant les incidents sur 4 scénarios, épisodes de VALIDATION (graines 50 000+). Plus bas = mieux.
Les évaluations sont mémorisées (results/metrics/tuning_adaptive_*.json) : relancer la même commande reprend la recherche.

Usage :
    python tune_adaptive.py --episodes 150 --eval-episodes 8 --import-csv --max-evals 6
    python tune_adaptive.py --episodes 100 --max-evals 8 --start "0.1,0.225,0.225,0.225,0.225"
(--import-csv : réutilise results/metrics/tuning_stratified.csv ; seulement s'il vient d'un run avec les mêmes
 --episodes et --eval-episodes et la graine 0.)
"""
from __future__ import annotations

import config                                         # doit être importé avant torch (voir config.py)
from config import CFG, METRICS_DIR, MODELS_DIR

import argparse
import csv
import dataclasses
import json
import shutil
import time

import numpy as np

from environment.incidents import CATEGORIES

MIN_P = 0.02                                          # part minimale d'une catégorie
MOVES = [("n", 0, -1), ("n", 0, +1)] + [("s", k, s) for k in range(1, 5) for s in (+1, -1)]


def key(v):
    return tuple(round(float(x), 3) for x in v)


def fix(v):
    """Arrondit à 3 décimales et ajuste la part du normal pour que la somme vaille exactement 1."""
    v = np.round(np.asarray(v, float), 3)
    v[0] = round(1.0 - v[1:].sum(), 3)
    return v


def apply_move(v, move, sn, ss):
    kind, k, sign = move
    v = np.asarray(v, float)
    if kind == "n":                                    # part de trafic normal
        n = float(np.clip(v[0] + sign * sn, MIN_P, 0.90))
        inc = v[1:] / v[1:].sum()
        return fix(np.concatenate([[n], (1 - n) * inc]))
    inc, tot = v[1:].copy(), v[1:].sum()               # part d'un type d'incident (le reste suit proportionnellement)
    new_k = float(np.clip(inc[k - 1] + sign * ss, MIN_P, tot - 3 * MIN_P))
    others = np.delete(inc, k - 1)
    others = others / others.sum() * (tot - new_k)
    inc = np.insert(others, k - 1, new_k)
    return fix(np.concatenate([[v[0]], inc]))


def adaptive_search(eval_fn, start, max_evals, margin, sn=0.05, ss=0.05, min_step=0.02, log=print):
    """eval_fn(props) -> dict(score=..., ...) ; retourne (meilleure combinaison, son résultat, historique)."""
    seen, history = {}, []

    def ev(v):
        k = key(v)
        if k not in seen:
            seen[k] = eval_fn(k)
            history.append((k, seen[k]))
        return seen[k]

    def new_evals():
        return len(history)

    best = fix(start)
    best_r = ev(best)
    log(f"départ {key(best)} -> score {best_r['score']:.3f}")
    while new_evals() < max_evals and (sn >= min_step or ss >= min_step):
        improved = False
        for move in MOVES:
            if new_evals() >= max_evals:
                break
            cand = apply_move(best, move, sn, ss)
            while key(cand) != key(best) and new_evals() < max_evals + (key(cand) in seen):
                r = ev(cand)
                if r["score"] < best_r["score"] - margin:
                    log(f"  accepté {move} : {key(best)} {best_r['score']:.3f} -> {key(cand)} {r['score']:.3f}")
                    best, best_r, improved = cand, r, True
                    cand = apply_move(best, move, sn, ss)         # même déplacement encore
                else:
                    log(f"  rejeté  {move} : {key(cand)} score {r['score']:.3f} (meilleur {best_r['score']:.3f})")
                    break
        if not improved:
            sn, ss = sn / 2, ss / 2
            log(f"  aucune amélioration -> pas divisés par 2 ({sn:.4f})")
    return best, best_r, history


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=CFG.train_episodes)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--max-evals", type=int, default=6, help="nombre max de NOUVEAUX entraînements")
    ap.add_argument("--margin", type=float, default=0.05, help="amélioration minimale pour accepter un déplacement")
    ap.add_argument("--start", default="0.1,0.225,0.225,0.225,0.225", help="combinaison de départ (5 valeurs)")
    ap.add_argument("--import-csv", action="store_true", help="réutilise results/metrics/tuning_stratified.csv")
    args = ap.parse_args()

    from agents.dqn import DQNPolicy                       # imports tardifs (torch)
    from environment.network import generate_topology
    from train import train_agent
    from tune_proportions import validate

    topo = generate_topology(CFG.topo_seed, CFG)
    out_dir = MODELS_DIR / "tuning"; out_dir.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = METRICS_DIR / f"tuning_adaptive_e{args.episodes}_v{args.eval_episodes}_s{'-'.join(map(str, args.seeds))}.json"
    cache = json.load(open(cache_path)) if cache_path.exists() else {}

    if args.import_csv and (METRICS_DIR / "tuning_stratified.csv").exists() and args.seeds == [0]:
        with open(METRICS_DIR / "tuning_stratified.csv") as f:
            for row in csv.DictReader(f):
                if int(row["seed"]) != 0:
                    continue
                k = key([float(row[c]) for c in CATEGORIES])
                tag = "_".join(f"{int(round(100 * x))}" for x in k)          # nommage de tune_proportions.py
                cache.setdefault(",".join(map(str, k)), dict(
                    props=list(k), score=float(row["score"]), pdr=float(row["pdr"]), delay_ms=float(row["delay_ms"]),
                    pdr_normal=float(row["pdr_normal"]), model=str(out_dir / f"stratified_{tag}_s0.pt")))
        print(f"{len(cache)} évaluation(s) importée(s) / en mémoire")

    t0 = time.time()
    n_new = [0]

    def eval_fn(k):
        sk = ",".join(map(str, k))
        if sk in cache:
            return cache[sk]
        cfg = dataclasses.replace(CFG, stratified_proportions=dict(zip(CATEGORIES, k)))
        tag = "_".join(f"{int(round(1000 * x)):04d}" for x in k)
        scores = []
        for seed in args.seeds:
            agent, _ = train_agent("stratified", cfg, topo, args.episodes, seed, verbose=False)
            model = out_dir / f"stratified_adapt_{tag}_s{seed}.pt"
            agent.save(model)
            scores.append(validate(DQNPolicy(agent, "stratified"), cfg, topo, args.eval_episodes))
        r = {m: float(np.mean([s[m] for s in scores])) for m in scores[0]}
        r.update(props=list(k), model=str(out_dir / f"stratified_adapt_{tag}_s{args.seeds[0]}.pt"))
        cache[sk] = r
        json.dump(cache, open(cache_path, "w"), indent=1)
        n_new[0] += 1
        print(f"[{n_new[0]}/{args.max_evals}] props={k} | score={r['score']:.3f} PDR={r['pdr']:.2f} "
              f"délai={r['delay_ms']:.1f} PDR normal={r['pdr_normal']:.2f} | {time.time() - t0:.0f}s", flush=True)
        return r

    start = [float(x) for x in args.start.split(",")]
    assert len(start) == len(CATEGORIES), f"--start attend {len(CATEGORIES)} valeurs : {CATEGORIES}"
    best, best_r, _ = adaptive_search(_Budgeted(eval_fn, cache, n_new), start, args.max_evals, args.margin)

    print("\n== Toutes les évaluations (score = perte moyenne pendant incidents, plus bas = mieux) ==")
    print(f"{'normal':>7}{'pic':>7}{'lien':>7}{'nœud':>7}{'surch.':>7}{'score':>9}{'PDR':>8}{'délai':>8}{'PDR norm.':>11}")
    for r in sorted(cache.values(), key=lambda r: r["score"]):
        print("".join(f"{x:7.3f}" for x in r["props"]) + f"{r['score']:9.3f}{r['pdr']:8.2f}{r['delay_ms']:8.1f}{r['pdr_normal']:11.2f}")
    best = key(best)
    with open(METRICS_DIR / "stratified_best_props.json", "w") as f:
        json.dump(dict(zip(CATEGORIES, best)), f, indent=1)
    print("\nMeilleure combinaison : " + ", ".join(f"{c}={v}" for c, v in zip(CATEGORIES, best)))
    src = best_r.get("model")
    if args.episodes == CFG.train_episodes and src and shutil.os.path.exists(src):
        shutil.copy(src, MODELS_DIR / "stratified.pt")
        print("Modèle copié -> results/models/stratified.pt")
    props_str = ",".join(str(v) for v in best)
    print("\nPour l'utiliser dans le replay incident-aware (catégories + PER) :\n"
          f"  python train.py --agent incident --props {props_str}")


class _Budgeted:
    """Appelable pour adaptive_search : les entrées déjà en mémoire ne comptent pas dans le budget."""

    def __init__(self, fn, cache, n_new):
        self.fn, self.cache, self.n_new = fn, cache, n_new

    def __call__(self, k):
        return self.fn(k)


if __name__ == "__main__":
    main()