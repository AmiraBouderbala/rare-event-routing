# rare-event-routing — Routage réseau par DQN sous événements rares

Simulateur de réseau (NetworkX + Gymnasium, 10–20 nœuds) pour comparer des politiques de routage pendant des **incidents rares** :
pannes de liens, pannes de nœuds, pics de trafic et surcharges de nœuds.

**Hypothèse** : un replay sensible aux incidents (tampons séparés par type d'incident, avec ou sans priorités) améliore le routage DQN
pendant les événements rares par rapport au replay uniforme.

## Méthodes comparées

| Nom | Description |
|---|---|
| **Plus court chemin** | Dijkstra pondéré par le délai, recalculé après chaque panne (baseline classique) |
| **DQN uniforme** (`uniform`) | DQN standard, replay uniforme (baseline) |
| **Replay par catégorie** (`stratified`) | Un tampon par catégorie d'incident, tirage uniforme dans chacun, proportions du lot choisies (sans priorités) |
| **DQN + PER** (`per`) | Prioritized Experience Replay, un seul tampon |
| **Incident-aware** (`incident`) | Replay par catégorie + PER dans chaque catégorie, quotas par catégorie dans chaque lot |
| **Incident-aware + injection** | Incident-aware entraîné avec l'injection de pannes du profil `multi` |
| **DQN-L** (`dqnL`) | DQN dont l'état est enrichi d'un bloc de variables sur les voisins à 2 sauts |

Catégories d'incident (priorité décroissante en cas de chevauchement) : `node_fail > link_fail > overload > peak > normal`.

## Démarrage rapide

```bash
pip install -r requirements.txt          # CPU suffisant
python train.py --quick                  # test rapide (15 épisodes par agent)
python train.py --agent all              # entraîne uniform, per, incident (150 épisodes chacun)
python evaluate.py                       # 6 expériences, métriques et graphiques
```

## Déroulement de l'étude

```bash
# 1. Modèles de base
python train.py --agent all
python evaluate.py

# 2. Réglage des proportions du replay par catégorie (ordre : normal, pic, panne de lien, panne de nœud, surcharge)
python tune_proportions.py --episodes 150 --eval-episodes 8 --grid "0.5,0.125,0.125,0.125,0.125;0.3,0.15,0.2,0.2,0.15;0.1,0.225,0.225,0.225,0.225"
python tune_adaptive.py --episodes 150 --eval-episodes 8 --import-csv --max-evals 6     # recherche adaptative
python plot_tuning.py --ref 2.51                                                       # graphique du choix

# 3. Modèles finaux : renseigner final_config.py (proportions, paramètres PER), puis
python train_final.py                              # per_final, incident_final, incident_multi_final

# 4. DQN-L
python train_L.py

# 5. Comparaison globale de toutes les méthodes
python evaluate_all.py --only uniform stratified per_final incident_final incident_multi_final dqnL --out final
```

- Le réglage des proportions utilise des épisodes de **validation** (graines 50000+), distincts du test final. Score = perte moyenne
  pendant les incidents sur 4 scénarios.
- Valeurs finales : proportions (0.048, 0.238, 0.238, 0.238, 0.238) ; PER α=0.8, β₀=0.4, ε=1e-5.
- `evaluate_all.py` évalue toutes les méthodes sur les mêmes épisodes de test (graines 10000+) ; le plus court chemin est toujours inclus.
  Sorties dans `results/metrics/<out>/` et `results/figures/<out>/`, avec les différences appariées par graine (IC 95 % par bootstrap) par rapport
  à `--ref` (`incident_final` par défaut).

## Architecture du dépôt

```
rare-event-routing/
│
├── environment/                  Simulateur et environnement Gymnasium
│   ├── network.py                topologie (groupes de liens/nœuds A et B)
│   ├── incidents.py              pannes de liens/nœuds, surcharges
│   ├── simulator.py              paquets, trafic, files d'attente
│   ├── gym_env.py                environnement Gymnasium (état, action, récompense)
│   └── features.py               bloc de variables L (DQN-L)
│
├── agents/                       Agents DQN et stratégies de replay
│   ├── model.py                  réseau de neurones (MLP)
│   ├── dqn.py                    DQN et politiques d'évaluation (dont DQN-L)
│   ├── replay_buffer.py          replay uniforme
│   ├── prioritized_buffer.py     PER et replay incident-aware
│   └── stratified_buffer.py      replay par catégorie (sans priorités)
│
├── baselines/
│   └── shortest_path.py          plus court chemin recalculé après chaque panne
│
├── experiments/                  Scénarios d'évaluation
│   ├── normal_traffic.py
│   ├── traffic_peaks.py
│   ├── link_failures.py
│   ├── node_failures.py
│   ├── combined_incidents.py
│   ├── unseen_failures.py        pannes jamais vues à l'entraînement (groupe B)
│   ├── common.py                 exécution des épisodes
│   └── boost.py                  injection de pannes à l'entraînement
│
├── evaluation/
│   ├── metrics.py                métriques et tests appariés
│   └── plots.py                  graphiques de comparaison
│
├── visualization/
│   └── network_visualizer.py     affichage du réseau, des pannes et des paquets
│
├── results/                      Sorties (modèles, journaux, métriques, figures)
│   ├── models/                   modèles entraînés (.pt) ; tuning/ : candidats du réglage
│   ├── logs/                     journaux d'entraînement (.csv)
│   ├── metrics/                  résultats d'évaluation (.csv, .json)
│   └── figures/                  graphiques et animations
├── report/                       matériel du rapport
│
├── config.py                     configuration globale (graines, simulateur, DQN)
├── final_config.py               valeurs optimales retenues après réglage
├── train.py                      entraînement des agents de base
├── train_final.py                entraînement des modèles finaux
├── train_L.py                    entraînement de DQN-L
├── run_boost.py                  entraînement avec injection de pannes
├── tune_proportions.py           réglage des proportions (grille)
├── tune_adaptive.py              réglage des proportions (recherche adaptative)
├── plot_tuning.py                graphique du réglage
├── evaluate.py                   évaluation des modèles de base
├── evaluate_all.py               comparaison globale de toutes les méthodes
├── evaluate_boost.py             évaluation des profils d'injection
├── check_injection.py            vérification des pannes injectées
├── requirements.txt
└── README.md
```

## Modélisation

- **Topologie** : `generate_topology` (anneau + cordes, graine 7 : 20 nœuds, 32 liens). Les liens sont séparés en groupe A (peuvent tomber
  à l'entraînement) et groupe B (jamais en panne à l'entraînement), idem pour les nœuds.
- **Trafic et incidents** : processus de Poisson pré-générés à partir de la graine de l'épisode, donc identiques pour toutes les politiques.
- **Simulateur** : événements discrets, file d'attente par lien et par nœud, TTL. Pertes : lien/nœud en panne, débordement de file, TTL.
- **Décision** : routage saut par saut. Action = nœud voisin ; une panne n'est pas masquée, l'agent doit apprendre à l'éviter.
- **État** (10·N+2 valeurs, N=20) : nœud courant et destination ; par voisin, état du lien, délai, files, distance restante, charge ;
  pannes connues (après `detection_delay_ms`), TTL restant, pic de trafic.
- **Récompense** : −délai du saut, +bonus à la livraison, −pénalité de perte.
- **Équité** : le plus court chemin ne connaît une panne qu'après `detection_delay_ms` (5 ms) ; le DQN détecte localement les pannes de ses voisins.

## Stratégies de replay

- **Par catégorie** : 5 tampons (un par catégorie), même mémoire totale que l'uniforme ; lots composés selon des proportions fixées, tirage uniforme.
- **PER** : P(i) ∝ (|δᵢ| + ε)^α, poids d'importance, β croissant jusqu'à 1.
- **Incident-aware** : replay par catégorie + PER dans chaque catégorie. Quotas : `category_weights` (`config.py`, `final_config.py`).

## Méthode DQN-L

Bloc **L** ajouté à l'état : pour chaque voisin en service, `cap` (capacité du lien), `nbr_q_mean` et `nbr_q_max` (remplissage moyen et maximal
des files sortantes du voisin). L'état passe de 202 à 262 entrées (`use_L=True`, calcul dans `environment/features.py`). Même DQN, mêmes
hyper-paramètres, même mélange d'épisodes et replay uniforme que le DQN uniforme : seul l'état change.

## Injection de pannes à l'entraînement

Pour compenser la rareté des pannes, on en génère davantage à l'entraînement. Seule la génération des pannes d'entraînement change : scénarios
d'évaluation, topologie, graines et DQN restent identiques, et sans `--boost` le code est inchangé. Les pannes n'utilisent que le groupe A
(erreur levée sinon).

| Profil (`config.BOOST_PROFILES`) | Principe |
|---|---|
| `base` | taux actuels |
| `freq` | pannes ×2,5 plus fréquentes, durées 20–120 ms |
| `multi` | `freq` + jusqu'à 3 pannes simultanées |
| `target` | `freq` + liens tirés selon leur betweenness (groupe A) |
| `progressive` | taux croissant de ×1 à ×3 pendant l'entraînement |

```bash
python check_injection.py                                          # vérifie ce que chaque profil injecte
python run_boost.py --boosts base freq multi target --seeds 0 1 2  # entraînement (agent incident-aware)
python evaluate_boost.py                                           # comparaison des profils
```

## Protocole

- **Graines** : topologie 7 ; entraînement `train_seed` + n° d'épisode (mêmes suites pour tous les agents) ; validation 50000+ ; test 10000+.
- **Entraînement** (`train.TRAIN_MIX`) : trafic normal 20 %, pics 15 %, pannes de liens 20 %, pannes/surcharges de nœuds 25 %, combiné 20 %.
- **Expériences d'évaluation** : `normal_traffic`, `traffic_peaks`, `link_failures`, `node_failures`, `combined_incidents`, `unseen_failures`.
- **Métriques** : PDR, taux de perte, délai moyen, débit utile, temps de récupération, perte pendant incidents, nombre de sauts.

## Résultats

Les résultats complets (tableaux, figures, analyse et limites) sont présentés dans le rapport détaillé du projet. Les sorties brutes sont
générées dans `results/metrics/` et `results/figures/`.

## Reproductibilité

Toute la configuration est dans `config.py` et `final_config.py`. Tout tourne sur CPU (de l'ordre de 20 à 40 minutes par modèle de
150 épisodes) ; réduire `--episodes` pour un essai.