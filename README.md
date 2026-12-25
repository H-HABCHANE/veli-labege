# Où placer des stations de VELI en autopartage autour de Labège ?

Les VELI (véhicules intermédiaires légers) se situent entre le vélo et la voiture. Ce projet simule leur partage pour les trajets domicile-travail vers deux pôles d'emploi au sud de Toulouse, Labège et Ramonville, à partir de données ouvertes. Il compare plusieurs façons de choisir 8 stations pour 60 véhicules.

> **Aussi dans ce dépôt : [mobilité entre villes avec PySpark](mobilite/README.md).** Reconnaissance du mode de transport sur
> 24,9 millions de points GPS, et part de l'avion entre villes espagnoles à partir de 262 millions de lignes de flux.

![Carte des stations](reports/carte.png)

> **À lire avant les chiffres.** Aucun service réel n'a été observé. L'attrait du VELI, sa vitesse et son prix sont des hypothèses. Les volumes de trajets ne sont donc pas des prévisions : les résultats utiles sont les comparaisons entre stratégies, sous les mêmes hypothèses.

## Résultats

Moyennes sur 60 journées simulées qui n'ont pas servi à choisir les stations.

| Choix des 8 stations | Trajets servis par jour | Demandes servies | km en voiture évités le matin |
|---|---|---|---|
| Arrêts de transport les plus desservis | 49 | 65 % | 121 |
| Lieux les plus actifs (habitants + emplois) | 248 | 63 % | 421 |
| Meilleure couverture, sans simuler le stock | 358 | 51 % | 582 |
| **Recherche guidée par la simulation** | **543** | **85 %** | **1 056** |

- **Tenir compte du stock de véhicules change le choix** : +185 trajets par jour (± 7) face à la meilleure couverture. Celle-ci attire des demandes, mais la moitié trouvent une station vide.
- **L'avantage reste positif dans les 11 variantes testées** (flotte, prix, attrait, poids du temps, bouchons, marche, accès à la M916), de +64 à +362 trajets.
- **Trois demandes sur quatre arrivent à la station en bus ou en métro**, dans la simulation : le VELI y sert surtout de dernier kilomètre.
- **Un trajet plus rapide peut servir moins de monde.** Avec les mêmes stations, ouvrir la M916 aux VELI augmente la demande mais fait passer les trajets servis d'environ 540 à 437 : les demandes du matin se concentrent sur une station (47 à 110 par jour), qui n'a que 16 places.

![Comparaison](reports/comparaison.png)

### Déplacer les véhicules pendant la journée

Un seul agent d'exploitation déplace jusqu'à 4 véhicules par rotation.

| Pilotage | Trajets servis par jour | Gain | Rotations par jour |
|---|---|---|---|
| Aucun | 543 | | 0 |
| **Règle prévisionnelle** (besoins moyens des jours passés) | **565** | **+22 ± 4** | 12 |
| Apprentissage par renforcement (double DQN), 3 graines | 555 à 558 | +12 à +15 | 23 à 27 |

L'agent appris fait mieux que l'absence de pilotage, mais **moins bien que la règle simple**, avec deux fois plus de rotations. Je garderais la règle.

### Contrôle par un second programme

La simulation a été réécrite dans la plateforme multi-agents [GAMA](https://gama-platform.org) ([gama/autopartage.gaml](gama/autopartage.gaml)), avec ses propres tirages aléatoires. Les deux versions partagent les temps de trajet et les utilités : ce contrôle porte sur la simulation, pas sur les données.

| Par jour | GAMA (120 répétitions) | Python (60) | Écart [95 %] |
|---|---|---|---|
| Trajets servis | 545,0 | 548,7 | −3,8 ± 8,9 |
| Demandes refusées | 96,9 | 92,7 | +4,2 ± 5,3 |
| Stations pleines à l'arrivée | 49,8 | 49,8 | 0,0 ± 6,2 |

## Méthode

1. **Réseau multicouche.** Routes et pistes OpenStreetMap pour la voiture, le vélo et le VELI. Horaires GTFS Tisséo d'un mardi (12 janvier 2027) pour le bus et le métro, parcourus à l'envers (*Connection Scan*) depuis l'heure d'arrivée voulue. Les VELI n'utilisent ni voie rapide ni piste cyclable.
2. **Population synthétique.** Les flux domicile-travail de l'INSEE fixent combien d'actifs vont de chaque commune à chaque pôle (14 communes, environ 8 900 actifs par jour). Les domiciles suivent les carreaux de 200 m, les lieux de travail les effectifs du répertoire Sirene.
3. **Choix du mode.** Logit entre voiture, transports, vélo, marche et VELI (seul ou après un bus). Les constantes sont calées sur les parts modales sans VELI.
4. **Simulation.** Départs, prises, retours, stations vides ou pleines, événement par événement.
5. **Optimisation.** 116 emplacements candidats, ajout glouton puis échanges, depuis quatre départs. Choix sur 4 journées, évaluation sur 60 autres.

## Hypothèses et limites

- **Parts modales** : 80 % de voiture, ordre de grandeur donné par le plan de mobilité du Sicoval pour ces pôles (enquête de 2013). La répartition du reste (transports 10 %, vélo 7 %, marche 3 %) est supposée.
- **VELI** : 28 km/h au plus en moyenne, 1,50 € par trajet, même attrait de départ que les transports en commun. Aucune de ces valeurs n'est mesurée.
- **Comportement** : une personne qui trouve la station vide renonce, sans essayer la station voisine. Cela pénalise les réseaux qui concentrent la demande, et pèse sur le résultat de la M916.
- **EqaSim n'est pas utilisé** : la population est plus simple (actifs vers deux pôles, pas de chaînes d'activités, ni études, ni achats).
- Pas de pente, de météo, de recharge ni de coût d'exploitation. Trains et cars hors Tisséo absents.
- La recherche de stations est une heuristique : elle ne garantit pas la meilleure solution.

## Reproduire

```bash
pip install -r requirements.txt
python src/optimiser.py base        # aussi : m916, peu_attirant, tres_attirant (plusieurs minutes)
python src/sensibilite.py
python src/exploitant.py --graine 0
pytest -q tests
```

`data/tables.npz` contient les temps de trajet déjà calculés. Pour repartir des sources : `python src/collecter.py`, puis `python src/preparer.py`. `src/figures.py` a besoin de ces sources.

Contrôle GAMA :

```bash
python src/exporter_gama.py exporter
docker run --rm -v "$PWD":/work gamaplatform/gama:2026.12.1 -batch repetitions /work/gama/autopartage.gaml
python src/exporter_gama.py comparer
```

Les 120 répétitions publiées regroupent deux populations (`exporter 70` et `exporter 80`). Dans l'interface de GAMA, l'expérience `carte` affiche les stations et les véhicules.

## Données

- © les contributeurs [OpenStreetMap](https://www.openstreetmap.org/copyright), licence ODbL
- Horaires [Tisséo](https://www.data.gouv.fr), licence ODbL
- INSEE : [flux domicile-travail 2023](https://www.insee.fr/fr/statistiques/8998300), carreaux Filosofi (diffusés par la Géoplateforme de l'IGN)
- Répertoire Sirene, par l'[API Recherche d'entreprises](https://recherche-entreprises.api.gouv.fr)

`data/tables.npz` est dérivé d'OpenStreetMap et des horaires Tisséo : il est diffusé sous licence ODbL.
