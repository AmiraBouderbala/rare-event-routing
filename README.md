# rare-event-routing — Routage réseau par DQN sous événements rares

Simulateur de réseau (NetworkX + Gymnasium, 10–20 nœuds) pour comparer, pendant des **incidents rares**
(pannes de liens/nœuds, pics de trafic, surcharges de nœuds) :

| Politique | Description |
|---|---|
| **Plus court chemin** | Dijkstra pondéré par le délai, **recalculé après chaque panne** (baseline classique demandée) |
| **DQN (replay uniforme)** | DQN standard, replay uniforme (**baseline demandée**) |
| **DQN + PER** | Prioritized Experience Replay |
| **DQN incident-aware** | Un tampon PER **par type d'incident** + quotas par catégorie dans chaque mini-lot (méthode proposée) |

**Hypothèse** : un replay sensible aux incidents améliore le routage DQN pendant les événements rares
par rapport au replay uniforme.

## Installation et utilisation

```bash
pip install -r requirements.txt          # CPU suffisant
python train.py --quick                  # test rapide (15 épisodes par agent)
python train.py --agent all              # entraîne uniform, per, incident (150 épisodes chacun par défaut)
python evaluate.py                       # 6 expériences x 4 politiques, métriques + graphiques
python evaluate.py --animate combined_incidents --animate-agent incident   # GIF d'un épisode
python -m experiments.link_failures      # (les modules d'expériences sont aussi importables)
```

Sorties : `results/models/*.pt`, `results/logs/*_train.csv`, `results/metrics/*.json|csv`, `results/figures/*.png|gif`.
Tout est configurable dans `config.py` (graines, débits, taux d'incidents, hyper-paramètres DQN...).

## Architecture

```
environment/   network.py (topologie, code du notebook) | incidents.py (pannes liens/nœuds, surcharges)
               simulator.py (paquets, trafic, files d'attente) | gym_env.py (environnement Gymnasium)
agents/        model.py (MLP) | dqn.py (DQN + politique d'évaluation)
               replay_buffer.py (uniforme) | prioritized_buffer.py (PER + replay par type d'incident)
baselines/     shortest_path.py
experiments/   normal_traffic | traffic_peaks | link_failures | node_failures | combined_incidents | unseen_failures
               (+ common.py : exécution des épisodes)
evaluation/    metrics.py | plots.py          visualization/  network_visualizer.py
train.py  evaluate.py  config.py  results/  report/
```

## Modélisation

- **Topologie** : `generate_topology` du notebook (anneau + cordes, jamais complète). Les liens sont séparés en
  **groupe A** (peuvent tomber à l'entraînement) et **groupe B** (jamais en panne à l'entraînement). J'ai ajouté la même
  séparation pour les **nœuds** (`train_nodes`/`test_nodes`, RNG séparé : le flux aléatoire de la topologie est inchangé).
- **Trafic** : `Packet`, `Scenario`, `TrafficGenerator` du notebook (processus de Poisson + pics). `Scenario` a trois champs
  supplémentaires (pannes de nœuds, surcharges). Le trafic et les incidents d'un épisode sont **pré-générés à partir de la graine** :
  toutes les politiques voient exactement les mêmes événements.
- **Simulateur** : événements discrets. File d'attente par lien orienté (temps de transmission = taille / débit, perte si l'attente
  dépasse `link_queue_limit_ms`), file de traitement par nœud (un nœud surchargé traite `overload_factor` fois plus lentement),
  TTL. Causes de perte : lien/nœud en panne, débordement de file, TTL.
- **Décision** : routage saut par saut. **Action** = nœud voisin (masque = adjacence ; une panne n'est pas masquée, l'agent doit l'éviter).
  **État** (10·N+2 valeurs) : nœud courant, destination, et pour chaque voisin : lien/voisin en service, délai, attente dans
  la file du lien, distance restante (topologie intacte), déjà visité, charge et surcharge du voisin ; plus la fraction de liens en
  panne par nœud (information globale « connue » après `detection_delay_ms`), sauts restants, pic de trafic.
  **Récompense** : −délai du saut/échelle, +bonus à la livraison, −pénalité de perte.
- **Transitions** : les paquets s'entrelacent ; la transition (s, a, r, s') d'un paquet est complétée à son arrivée au nœud suivant
  et fournie dans `info["transitions"]`.
- **Catégorie d'incident** d'une transition (état s) : `node_fail > link_fail > overload > peak > normal`.
- **Équité** : le plus court chemin ne connaît une panne qu'après `detection_delay_ms` (5 ms par défaut), comme un routage dont le
  recalcul n'est pas instantané ; pendant ce délai les paquets envoyés vers l'élément en panne sont perdus. Le DQN voit l'état des
  liens de ses voisins immédiatement (détection locale) et les pannes plus lointaines avec le même délai. Mettre
  `detection_delay_ms = 0` pour supprimer cet écart.
- **Replay incident-aware** : même mémoire totale que le replay uniforme, répartie en 5 tampons (un par catégorie) → les transitions
  rares ne sont pas écrasées ; quotas par catégorie dans chaque mini-lot (`category_weights`) ; PER à l'intérieur de chaque
  catégorie ; poids d'importance pour corriger le biais.

## Métriques

PDR (%), taux de perte (%), délai moyen (ms), débit utile (Mbps), **temps de récupération** (ms : durée entre le début d'une panne et la
dernière perte qu'elle cause, 0 si aucune), **perte pendant incidents** (% des paquets créés pendant un incident : pic, panne, surcharge),
nombre de sauts. `evaluate.py` affiche aussi la différence appariée (par graine) *incident-aware − uniforme* avec IC à 95 % (bootstrap) :
`results/metrics/hypothesis.json`.

## Reproductibilité et remarques

- Graines : topologie `topo_seed`, entraînement `train_seed`, évaluation `eval_seed0` (disjointe de l'entraînement).
- Les 3 agents suivent la même suite de scénarios d'entraînement ; seule la stratégie de replay change. Pour des conclusions solides,
  répéter l'entraînement avec plusieurs graines (`python train.py --seed 1`, ...) et comparer.
- Tout tourne sur CPU. Les temps d'entraînement dépendent de la machine ; réduire `--episodes` pour un essai.
- Les valeurs de `config.py` (débits, taux d'incidents, facteur de surcharge) ont été choisies pour qu'un trafic normal soit sans perte
  et que les incidents provoquent des pertes mesurables avec le plus court chemin ; à ajuster selon votre énoncé.

## Extension : injection de pannes à l'entraînement (sujet 3, piste « provoquer plus de pannes »)

Idée : au lieu de laisser les pannes rares à l'entraînement, on en génère davantage (inspiré de Makiyah 2026, FRRL 2025,
Song 2025 — adaptation, pas reproduction). **Seule la génération des pannes d'entraînement change** ; les 6 scénarios
d'évaluation, la topologie, les graines et les hyper-paramètres du DQN restent identiques. Sans option `--boost`, le code
se comporte exactement comme avant.

Profils (`config.BOOST_PROFILES`) :

| Profil | Modification par rapport au précédent |
|---|---|
| `base` | taux actuels |
| `freq` | taux de pannes de liens et de nœuds ×2,5 ; durées 20–120 ms (au lieu de 40–90) |
| `multi` | `freq` + jusqu'à 3 pannes simultanées (au lieu de 2) |
| `target` | `freq` + liens tirés avec probabilité ∝ betweenness² (groupe A uniquement) |
| `progressive` | taux ×1 → ×3 au fil de l'entraînement, durées 20–120 ms (option) |

```bash
python check_injection.py                                   # vérifie ce que chaque profil injecte (sans torch)
python run_boost.py --quick                                 # test rapide (15 épisodes, 1 graine)
python run_boost.py --boosts base freq multi target --seeds 0 1 2    # entraînement complet (agent incident-aware)
python evaluate_boost.py                                    # évaluation + comparaison vs base
```

Sorties : `results/models/<agent>_<profil>_s<graine>.pt` (les modèles d'origine ne sont pas écrasés),
`results/metrics/injection_counts.csv`, `boost_summary.csv`, `boost_hypothesis.json`, `results/figures/boost_comparaison.png`.
Garde-fou : à l'entraînement, une erreur est levée si une panne touche un lien/nœud du groupe B.
