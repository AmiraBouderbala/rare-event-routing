# Plan du rapport

1. **Introduction** — problème : routage sous événements rares ; hypothèse (replay incident-aware > replay uniforme).
2. **Modélisation** — topologie (groupes A/B), trafic, incidents (liens, nœuds, surcharges, pics), état/action/récompense (voir README).
3. **Méthodes** — plus court chemin recalculé (délai de détection) ; DQN uniforme ; DQN + PER ; DQN incident-aware (tampons par catégorie, quotas).
4. **Protocole expérimental** — mélange d'entraînement, graines, 6 expériences, métriques, tests appariés (bootstrap).
5. **Résultats** — insérer `results/figures/comparaison_globale.png`, `metrique_*.png`, `chronologie_*.png`, `courbes_apprentissage.png`.
6. **Généralisation** — `generalisation_vus_vs_non_vus.png` (pannes des groupes A vs B).
7. **Discussion** — où l'incident-aware aide ou non, coût (mémoire, calcul), limites (une seule topologie, pannes en vol ignorées, temps de détection).
8. **Conclusion et perspectives** — plusieurs topologies, multi-graines, GNN, double DQN / dueling.

Tableaux à produire : `results/metrics/summary.csv` (moyennes ± écarts-types) et `results/metrics/hypothesis.json` (différences appariées).
