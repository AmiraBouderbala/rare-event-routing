# rare-event-routing — Routage réseau par DQN sous événements rares

Simulateur de réseau (NetworkX + Gymnasium, 10–20 nœuds) pour comparer des politiques de routage pendant des **incidents rares** :
pannes de liens, pannes de nœuds, pics de trafic et surcharges de nœuds.

**Hypothèse testée** : un replay sensible aux incidents (tampons séparés par type d'incident, avec ou sans priorités) améliore le
routage DQN pendant les événements rares par rapport au replay uniforme.

## Méthodes comparées

| Nom | Description |
|---|---|
| **Plus court chemin** | Dijkstra pondéré par le délai, **recalculé après chaque panne** (baseline classique demandée) |
| **DQN uniforme** (`uniform`) | DQN standard, replay uniforme (**baseline demandée**) |
| **Replay par catégorie** (`stratified`) | Un tampon par catégorie d'incident, tirage uniforme dans chacun, proportions du lot choisies (sans priorités) |
| **DQN + PER** (`per`) | Prioritized Experience Replay, un seul tampon |
| **Incident-aware** (`incident`) | Les deux ensemble : un tampon PER par catégorie, quotas par catégorie dans chaque lot |
| **Incident-aware + multi** | Incident-aware entraîné avec l'injection de pannes du profil `multi` (collègue, voir plus bas) |
| **DQN-L** (`dqnL`) | DQN avec un bloc de variables supplémentaires sur les voisins à 2 sauts dans l'état (voir « Méthode DQN-L ») |

Catégories d'incident (priorité décroissante en cas de chevauchement) : `node_fail > link_fail > overload > peak > normal`.

## Installation et démarrage rapide

```bash
pip install -r requirements.txt          # CPU suffisant
python train.py --quick                  # test rapide (15 épisodes par agent)
python train.py --agent all              # entraîne uniform, per, incident (150 épisodes chacun)
python evaluate.py                       # 6 expériences, métriques + graphiques
```

Windows/conda : en cas d'erreur OpenMP (`libiomp5md.dll`) à la fin de `evaluate.py`, ajouter en tête de `config.py`
`os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")`.

## Déroulement complet de l'étude

| Étape | Scripts | Sorties |
|---|---|---|
| 1. Modèles de base | `train.py`, `evaluate.py` | `uniform.pt`, `per.pt`, `incident.pt`, `results/metrics/summary.*` |
| 2. Réglage des proportions du replay par catégorie | `tune_proportions.py` (grille), `tune_adaptive.py` (recherche adaptative), `plot_tuning.py` | `results/models/tuning/`, `stratified_best_props.json`, `stratified.pt`, `figures/choix_proportions.png` |
| 3. Valeurs optimales + réentraînement final | `final_config.py`, `train_final.py` | `per_final_s*.pt`, `incident_final_s*.pt`, `incident_multi_final_s*.pt` |
| 4. Injection de pannes à l'entraînement (collègue) | `check_injection.py`, `run_boost.py`, `evaluate_boost.py` | `<agent>_<profil>_s*.pt`, `boost_*` |
| 5. Méthode DQN-L | `train_L.py` | `dqnL_s*.pt` |
| 6. Comparaison globale de toutes les méthodes | `evaluate_all.py` | `results/metrics/final/`, `results/figures/final/` |

### 2. Réglage des proportions

```bash
python tune_proportions.py --episodes 150 --eval-episodes 8 --grid "0.5,0.125,0.125,0.125,0.125;0.3,0.15,0.2,0.2,0.15;0.1,0.225,0.225,0.225,0.225"
python tune_adaptive.py --episodes 150 --eval-episodes 8 --import-csv --max-evals 6     # recherche locale adaptative
python plot_tuning.py --ref 2.51                                                       # graphique du choix (--ref : score du DQN uniforme)
```
Ordre des 5 proportions : normal, pic, panne de lien, panne de nœud, surcharge. Score de validation = perte moyenne pendant les
incidents sur 4 scénarios (pics, pannes de liens, pannes de nœuds, combiné), graines de validation 50000+ (distinctes du test final).
`tune_adaptive.py` mémorise ses évaluations (relancer la même commande reprend la recherche).

### 3. Modèles finaux

Renseigner les valeurs optimales dans `final_config.py` (`BEST_PROPS`, `PER_PARAMS`, `OTHER`), puis :
```bash
python train_final.py --quick                      # test (supprimer ensuite les modèles de test)
python train_final.py                              # per_final, incident_final, incident_multi_final (graine 0)
python train_final.py --models per_final incident_final --seeds 0 1 2
```
Les anciens modèles ne sont jamais écrasés (`<nom>_s<graine>.pt`). Valeurs utilisées pour les modèles finaux : proportions
(0.048, 0.238, 0.238, 0.238, 0.238), PER alpha=0.8, beta0=0.4, eps=1e-5.

### 6. Comparaison globale

Toutes les méthodes sont évaluées ensemble, dans les mêmes conditions (mêmes épisodes de test, mêmes incidents) :
```bash
python evaluate_all.py --only uniform stratified per_final incident_final incident_multi_final dqnL --out final
python evaluate_all.py --ref uniform --out toutes_versions        # sans --only : charge tous les modèles de results/models/
```
- Le plus court chemin est toujours inclus (baseline classique, sans fichier modèle).
- Les modèles `..._s0`, `..._s1`… sont fusionnés en un groupe (moyenne sur les graines d'entraînement) ; les valeurs par graine sont dans `per_seed.csv`.
- Le dossier `--out` sépare les résultats (`results/metrics/<out>/`, `results/figures/<out>/`).
- Les graines d'évaluation sont celles de `evaluate.py` (10000+) : les résultats des modèles communs sont identiques.
- Sorties : `summary.csv|json`, `differences_vs_<réf>.json` (différences appariées par graine, IC à 95 % par bootstrap, référence `incident_final` par défaut,
  changer avec `--ref`), `comparaison_globale_tous.png`, `metrique_*.png`, `generalisation_vus_vs_non_vus.png`, `chronologie_*.png`.

## Architecture

```
environment/   network.py (topologie) | incidents.py (pannes liens/nœuds, surcharges)
               simulator.py (paquets, trafic, files d'attente) | gym_env.py (environnement Gymnasium)
               features.py (bloc de variables L pour DQN-L)
agents/        model.py (MLP) | dqn.py (DQN, politique d'évaluation, politique DQN-L)
               replay_buffer.py (uniforme) | prioritized_buffer.py (PER + incident-aware)
               stratified_buffer.py (replay par catégorie, sans priorités)
baselines/     shortest_path.py
experiments/   normal_traffic | traffic_peaks | link_failures | node_failures | combined_incidents | unseen_failures
               common.py (exécution des épisodes) | boost.py (injection de pannes à l'entraînement)
evaluation/    metrics.py | plots.py          visualization/  network_visualizer.py
train.py  train_final.py  train_L.py  run_boost.py        entraînements
tune_proportions.py  tune_adaptive.py  plot_tuning.py      réglage des proportions
evaluate.py  evaluate_all.py  evaluate_boost.py            évaluations
final_config.py  config.py  check_injection.py             configuration / vérifications
results/  report/
```

## Modélisation

- **Topologie** : `generate_topology` (anneau + cordes, jamais complète, graine `topo_seed`=7 : 20 nœuds, 32 liens). Les liens sont séparés en
  **groupe A** (peuvent tomber à l'entraînement) et **groupe B** (jamais en panne à l'entraînement) ; même séparation pour les **nœuds**
  (`train_nodes`/`test_nodes`).
- **Trafic et incidents** : processus de Poisson (arrivées, pics, pannes, surcharges), **pré-générés à partir de la graine** de l'épisode :
  toutes les politiques voient exactement les mêmes événements.
- **Simulateur** : événements discrets. File d'attente par lien orienté (temps de transmission = taille / débit, perte si l'attente
  dépasse `link_queue_limit_ms`), file de traitement par nœud (un nœud surchargé traite `overload_factor` fois plus lentement), TTL.
  Causes de perte : lien/nœud en panne, débordement de file, TTL.
- **Décision** : routage saut par saut. **Action** = nœud voisin (masque = adjacence ; une panne n'est pas masquée, l'agent doit l'éviter).
- **État** (10·N+2 valeurs, N=20) : nœud courant, destination, et pour chaque voisin : lien/voisin en service, délai, attente dans la file du
  lien, distance restante (topologie intacte), déjà visité, charge et surcharge du voisin ; plus la fraction de liens en panne par nœud
  (information globale « connue » après `detection_delay_ms`), sauts restants, pic de trafic.
- **Récompense** : −délai du saut/échelle, +bonus à la livraison, −pénalité de perte.
- **Transitions** : les paquets s'entrelacent ; la transition (s, a, r, s') d'un paquet est complétée à son arrivée au nœud suivant
  et fournie dans `info["transitions"]`, avec la catégorie d'incident de l'état s.
- **Équité** : le plus court chemin ne connaît une panne qu'après `detection_delay_ms` (5 ms par défaut) ; pendant ce délai les paquets envoyés
  vers l'élément en panne sont perdus. Le DQN voit l'état des liens de ses voisins immédiatement (détection locale) et les pannes plus
  lointaines avec le même délai.

## Les stratégies de replay

- **Uniforme** : tirage uniforme dans un tampon circulaire.
- **Replay par catégorie** (`stratified`) : 5 tampons (un par catégorie), mémoire totale identique à l'uniforme (capacité / 5 chacun).
  Chaque lot respecte les proportions choisies ; tirage uniforme dans chaque tampon, sans priorités ni poids d'importance.
- **PER** : P(i) ∝ priorité^alpha (priorité = |erreur TD| + eps), poids d'importance, beta croissant au cours de l'entraînement.
- **Incident-aware** : replay par catégorie + PER dans chaque catégorie, avec poids d'importance corrigeant les quotas et les priorités.
  Les quotas sont `category_weights` dans `config.py` (réglés par `train.py --props` ou `final_config.py`).

## Méthode DQN-L

Bloc de variables **L** ajouté à l'état : pour chaque voisin v en service du nœud courant, `cap` (capacité du lien, rapportée à la
plus grande bande passante disponible), `nbr_q_mean` et `nbr_q_max` (moyenne et maximum du remplissage des files des liens sortants de v).
L'état passe de 202 à 262 entrées. Activation : `use_L=True` dans `Config` (désactivé par défaut : l'état est alors identique à celui des
autres modèles) ; calcul dans `environment/features.py`, utilisé à l'entraînement par l'environnement et à l'évaluation par `LDQNPolicy`.
Même DQN, mêmes hyper-paramètres, même mélange d'épisodes et replay uniforme que le DQN uniforme : seul l'état change.

```bash
python train_L.py --quick          # test ; supprimer ensuite results/models/dqnL_s0.pt
python train_L.py --seeds 0 1 2    # option : --kind incident pour combiner avec un autre replay
```
L'évaluation se fait avec les autres méthodes, dans la comparaison globale (section 6).

## Protocole et graines

| Usage | Graines |
|---|---|
| Topologie | 7 (`topo_seed`) |
| Entraînement | `train_seed` + numéro d'épisode (0, 1, …) ; mêmes suites d'épisodes pour tous les agents |
| Validation (réglage des proportions) | 50000+ |
| Test final (`evaluate.py`, `evaluate_all.py`) | 10000+ (`eval_seed0`) |

Mélange d'épisodes d'entraînement (`train.TRAIN_MIX`) : trafic normal 20 %, pics 15 %, pannes de liens 20 %, pannes/surcharges de nœuds 25 %,
combiné 20 %. Les pannes n'utilisent que le groupe A.

Expériences d'évaluation : `normal_traffic`, `traffic_peaks`, `link_failures`, `node_failures` (pannes + surcharges),
`combined_incidents` (tous les incidents, groupe A), `unseen_failures` (même mélange, pannes du **groupe B**, jamais vues à l'entraînement).

## Métriques

PDR (%), taux de perte (%), délai moyen (ms), débit utile (Mbps), **temps de récupération** (ms : durée entre le début d'une panne et la
dernière perte qu'elle cause, 0 si aucune), **perte pendant incidents** (% des paquets créés pendant un incident : pic, panne ou surcharge),
nombre de sauts. Les comparaisons de politiques utilisent des différences appariées par graine d'évaluation avec IC à 95 % (bootstrap).

## Résultats (modèles finaux, 1 graine d'entraînement, 20 épisodes de test)

Source : `results/metrics/final/summary.csv` (comparaison globale, section 6). PDR en %, perte pendant incidents en % (plus bas = mieux).

| Politique | Combiné : PDR | Combiné : perte incidents | Pannes non vues : PDR | Pannes non vues : perte incidents |
|---|---|---|---|---|
| Plus court chemin | 93.37 | 8.33 | 93.13 | 8.72 |
| DQN uniforme | 97.54 | 3.08 | 96.33 | 4.68 |
| Replay par catégorie | 98.18 | 2.27 | 97.30 | 3.39 |
| DQN + PER (optimisé) | 97.50 | 3.18 | 96.04 | 5.14 |
| Incident-aware (optimisé) | 95.74 | 5.56 | 94.63 | 7.02 |
| Incident-aware + multi | 98.11 | 2.30 | 97.14 | 3.53 |
| DQN-L | à remplir | à remplir | à remplir | à remplir |

Lecture :
- Les DQN battent le plus court chemin sous congestion (pics, combiné, pannes non vues), qui ne voit pas les files d'attente.
- Le replay par catégorie sans priorités est le plus régulier ; l'incident-aware optimisé fait moins bien que le DQN uniforme sur 4 scénarios sur 5.
  L'hypothèse de départ n'est donc **pas confirmée** avec ces modèles finaux.
- Le temps de récupération reste meilleur pour le plus court chemin sur les pannes non vues, et plus long pour les variantes avec PER sur les pannes de liens.
- DQN-L se compare directement au DQN uniforme (même DQN et même replay, seul l'état change) : voir sa ligne dans le tableau.

Limites : un seul entraînement par modèle (les IC ne couvrent que la variabilité des épisodes de test), une seule topologie, proportions et
paramètres PER réglés séparément puis combinés, réglage fait sur une graine de validation. Répéter avec `--seeds 0 1 2` pour des conclusions fermes.

## Extension : injection de pannes à l'entraînement (collègue)

Idée : au lieu de laisser les pannes rares à l'entraînement, on en génère davantage (inspiré de Makiyah 2026, FRRL 2025,
Song 2025 — adaptation, pas reproduction). **Seule la génération des pannes d'entraînement change** ; les 6 scénarios
d'évaluation, la topologie, les graines et les hyper-paramètres du DQN restent identiques. Sans option `--boost`, le code
se comporte exactement comme avant.

| Profil (`config.BOOST_PROFILES`) | Modification par rapport au précédent |
|---|---|
| `base` | taux actuels |
| `freq` | taux de pannes de liens et de nœuds ×2,5 ; durées 20–120 ms (au lieu de 40–90) |
| `multi` | `freq` + jusqu'à 3 pannes simultanées (au lieu de 2) |
| `target` | `freq` + liens tirés avec probabilité ∝ betweenness² (groupe A uniquement) |
| `progressive` | taux ×1 → ×3 au fil de l'entraînement, durées 20–120 ms (option) |

```bash
python check_injection.py                                             # vérifie ce que chaque profil injecte (sans torch)
python run_boost.py --quick                                           # test rapide (15 épisodes, 1 graine)
python run_boost.py --boosts base freq multi target --seeds 0 1 2     # entraînement complet (agent incident-aware)
python run_boost.py --boosts freq --seeds 0 1 2 --props <5 valeurs> --tag best   # avec des proportions optimisées
python evaluate_boost.py                                              # évaluation + comparaison vs base
```
Modèles : `results/models/<agent>_<profil>[_<tag>]_s<graine>.pt` ; sorties : `boost_summary.csv`, `boost_hypothesis.json`,
`figures/boost_comparaison.png`. Garde-fou : à l'entraînement, une erreur est levée si une panne touche un lien/nœud du groupe B.
Comparer un modèle boost à `incident` mesure l'effet de l'exposition aux pannes à l'entraînement, pas celui du replay.

## Modèles dans `results/models/`

| Fichier | Contenu |
|---|---|
| `uniform.pt`, `per.pt`, `incident.pt` | modèles de base (réglages par défaut) |
| `incident_quotas_defaut.pt` | copie d'`incident.pt` (quotas par défaut) |
| `stratified.pt` | replay par catégorie, meilleures proportions de la recherche |
| `per_final_s0.pt`, `incident_final_s0.pt`, `incident_multi_final_s0.pt` | modèles finaux (valeurs de `final_config.py`) |
| `dqnL_s0.pt` | DQN-L |
| `tuning/` | modèles candidats de la recherche de proportions |

## Reproductibilité

- Toute la configuration est dans `config.py` (graines, débits, taux d'incidents, hyper-paramètres DQN) et `final_config.py` (valeurs optimales).
- Tout tourne sur CPU. Les entraînements durent de l'ordre de 20 à 40 minutes par modèle sur un portable ; réduire `--episodes` pour un essai.
- Les valeurs de `config.py` (débits, taux d'incidents, facteur de surcharge) ont été choisies pour qu'un trafic normal soit sans perte
  et que les incidents provoquent des pertes mesurables avec le plus court chemin.