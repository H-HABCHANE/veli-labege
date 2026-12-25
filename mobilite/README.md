# Qui voyage entre deux villes, et comment ?

Deux études avec PySpark sur des données publiques :

1. **Reconnaître le mode de transport** à partir de traces GPS : 24,9 millions de points, 182 personnes (Geolife).
2. **Estimer la part de l'avion entre villes espagnoles** : 262 millions de lignes de flux issus des téléphones, un mois
   complet (octobre 2024), comparées aux passagers aériens d'Eurostat.

![Résultats](../reports/mobilite/resultats.png)

## 1. Mode de transport

Personnes testées jamais vues à l'entraînement (57 personnes, 42 569 fenêtres de 5 minutes, 5 modes).

| Méthode | Fenêtres bien classées [95 %] | F1 moyen |
|---|---|---|
| **Forêt aléatoire** (14 mesures : vitesse, arrêts, virages, fenêtres voisines) | **73 %** [66 ; 81] | 0,72 |
| Seuils sur la vitesse seule | 51 % [40 ; 62] | 0,43 |

- **Un découpage au hasard aurait annoncé 79 %.** Les habitudes d'une même personne se retrouveraient alors dans
  l'entraînement et dans le test.
- **Parts modales en distance** : l'erreur la plus forte est de 5 points (voiture estimée à 34 % au lieu de 29 %).
- Confusions principales : rail pris pour voiture (26 %) et voiture prise pour bus (23 %). Les lignes ferrées et les arrêts de
  bus ne sont pas utilisés ; ils aideraient sans doute.

## 2. Part de l'avion entre villes

**Le contrôle qui change tout : les Canaries.** Vers le continent, presque tout le monde prend l'avion. Les voyages vus par
les téléphones devraient donc égaler les passagers. Ils n'en représentent que 68 %, et de façon régulière : entre 58 et 66 %
pour la moitié centrale des 23 grandes liaisons. L'enquête suit les résidents, alors qu'Eurostat compte aussi les touristes et
les correspondances. Sans correction, 14 liaisons du continent auraient plus de passagers aériens que de voyages.

Après correction, sur 57 liaisons de plus de 200 km :

| Prévision des passagers aériens, villes retirées de l'ajustement | Erreur médiane | À moins d'un facteur 2 |
|---|---|---|
| **Selon le temps gagné par l'avion** | facteur 1,6 | 65 % |
| Même part de l'avion partout | facteur 2,0 | 51 % |

![Carte](../reports/mobilite/carte.png)

La carte interactive est dans [`reports/mobilite/carte.html`](../reports/mobilite/carte.html) (à télécharger puis ouvrir).

### Où un avion régional ferait-il gagner du temps ?

53 liaisons sans vol relevé par Eurostat, où un avion de type ATR ferait gagner au moins une heure. Les premières
([liste](../reports/mobilite/candidates.csv)) :

| Liaison | Voyages vus en octobre | Route | Train direct | Gain |
|---|---|---|---|---|
| Almería – Valencia | 48 000 | 4,6 h | aucun | 1,3 h |
| Granada – Valencia | 37 000 | 5,5 h | aucun | 2,2 h |
| Asturias – Vigo | 46 000 | 4,4 h | aucun | 1,3 h |
| Málaga – Murcia | 44 000 | 4,7 h | aucun | 1,5 h |
| Murcia – Sevilla | 29 000 | 6,1 h | aucun | 2,6 h |

**C'est une liste à étudier, pas une prévision de trafic.** Le modèle n'a vu que des liaisons déjà desservies, donc
favorables à l'avion : appliqué ailleurs, il est optimiste. Prix, fréquences et rentabilité ne sont pas étudiés.

## Limites

- Geolife : surtout Pékin, 2007-2012, peu de personnes. Cette partie prouve une méthode ; elle ne sert pas aux chiffres espagnols.
  Le fichier espagnol ne donne pas le mode.
- La correction de 68 % vient des Canaries et est supposée vraie sur le continent. Elle rapproche aussi un peu, par
  construction, la prévision de la vraie valeur sur les liaisons presque entièrement aériennes.
- Hypothèses, non mesurées : 2 h 30 autour du vol, 45 min autour du train, 700 km/h pour un jet et 450 km/h pour un avion
  régional.
- Temps de route sans trafic (OSRM). Trains directs seulement, d'après l'horaire de janvier 2027, alors que les voyages datent
  de 2024. Les cars ne sont pas distingués de la voiture.
- Eurostat ne suit que les aéroports principaux. Un petit aéroport, comme Badajoz, est donc écarté de la liste.
- Une ville veut dire ici une province, ou une île.

## Reproduire

```bash
pip install -r requirements.txt               # Java 17 ou plus récent pour Spark
python mobilite/marche.py && python mobilite/carte.py   # à partir des tableaux publiés dans data/mobilite

sh mobilite/collecter.sh                      # sources complètes : environ 5 Go
python mobilite/gps.py && python mobilite/modes.py
python mobilite/zones.py && python mobilite/volumes.py  # 262 millions de lignes en 5 min sur un PC portable à 4 cœurs
```

## Données

- [Geolife](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/), Microsoft Research :
  usage non commercial, non redistribué ici
- [Étude de mobilité par téléphonie](https://www.transportes.gob.es/ministerio/proyectos-singulares/estudios-de-movilidad-con-big-data),
  ministère espagnol des Transports
- Eurostat `avia_par_es`, horaires Renfe (AVE et longue distance), OurAirports, temps de route OSRM © contributeurs OpenStreetMap
