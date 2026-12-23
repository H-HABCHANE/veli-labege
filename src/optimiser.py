"""Choix des stations : méthodes simples contre recherche gloutonne avec échanges, évaluées sur des jours nouveaux.

Usage : python src/optimiser.py [base|m916|peu_attirant|tres_attirant]
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from simulation import RACINE, Parametres, Zone, simuler, stock_du_matin

K = 8
APPRENTISSAGE, TEST = range(4), range(1000, 1060)
SCENARIOS = {"base": {}, "m916": {"m916": True}, "peu_attirant": {"attrait_veli": -0.7},
             "tres_attirant": {"attrait_veli": 0.7}}


def valeur(zone, p, stations, jours):
    stock = stock_du_matin(zone, p, stations, APPRENTISSAGE)
    return [simuler(zone, p, stations, g, stock).bilan() for g in jours]


def score(zone, p, stations):
    return np.mean([b["servis"] for b in valeur(zone, p, stations, APPRENTISSAGE)])


def espacees(ordre, pos, k, ecart=400):
    choix = []
    for i in ordre:
        if all(np.hypot(*(pos[i] - pos[j])) >= ecart for j in choix):
            choix.append(int(i))
        if len(choix) == k:
            return choix


def couverture(zone, p, k=K):
    """Référence sans simulation : maximise l'attrait total des trajets, comme si les véhicules étaient illimités."""
    r = zone.tirage(p, APPRENTISSAGE[0])

    def attrait(c):
        return np.exp(-p.beta * zone.trajets_veli(p, c, r["dom"], r["trav"])[2]).sum()
    n = len(zone.t["sta"])
    choix = list(max(((i, j) for i in range(n) for j in range(i + 1, n)), key=attrait))
    while len(choix) < k:
        choix.append(max((i for i in range(n) if i not in choix), key=lambda i: attrait([*choix, i])))
    return [int(i) for i in choix]


def glouton(zone, p, k=K):
    """Ajoute une à une les stations qui augmentent le plus les trajets servis dans la simulation."""
    n = len(zone.t["sta"])
    choix = couverture(zone, p, 2)
    while len(choix) < k:
        choix.append(max((i for i in range(n) if i not in choix), key=lambda i: score(zone, p, [*choix, i])))
    return [int(i) for i in choix]


def echanger(zone, p, choix, passes=6):
    """Remplace une station par une autre tant que la simulation s'améliore."""
    choix, n = list(choix), len(zone.t["sta"])
    actuel = score(zone, p, choix)
    for _ in range(passes):
        avant = actuel
        for r in range(len(choix)):
            essais = [(score(zone, p, [*choix[:r], i, *choix[r + 1:]]), i) for i in range(n) if i not in choix]
            s, i = max(essais)
            if s > actuel:
                choix[r], actuel = i, s
        if actuel == avant:
            break
    return actuel, [int(i) for i in choix]


def comparer(nom):
    p, zone, rng = Parametres(**SCENARIOS[nom]), Zone(), np.random.default_rng(0)
    zone.calibrer(p)
    t = zone.t
    reseaux = {"arrets_les_plus_desservis": espacees(np.argsort(-t["passages"]), t["sta"], K),
               "lieux_les_plus_actifs": espacees(np.argsort(-t["activite"]), t["sta"], K),
               "couverture_sans_simulation": couverture(zone, p)}
    departs = {"glouton": glouton(zone, p), **reseaux}
    zone.cache.clear()                                          # rien à copier dans les processus
    with ProcessPoolExecutor(2) as ex:
        essais = dict(zip(departs, ex.map(echanger, [zone] * 4, [p] * 4, departs.values()), strict=True))
    reseaux["optimise"] = max(essais.values())[1]
    sortie = {"scenario": nom, "flotte": p.flotte, "stations": K, "jours_de_test": len(TEST),
              "departs": {n: round(float(e[0]), 1) for n, e in essais.items()}, "resultats": {}}
    bilans = {n: valeur(zone, p, s, TEST) for n, s in reseaux.items()}
    hasard = [np.mean([b["servis"] for b in valeur(zone, p, rng.choice(len(t["sta"]), K, replace=False), TEST[:10])])
              for _ in range(20)]
    sortie["hasard_servis"] = [round(float(v), 1) for v in (np.mean(hasard), np.max(hasard))]
    for n, b in bilans.items():
        servis = np.array([x["servis"] for x in b])
        diff = servis - np.array([x["servis"] for x in bilans["couverture_sans_simulation"]])
        sortie["resultats"][n] = {k: round(float(np.mean([x[k] for x in b])), 3) for k in b[0]} | {
            "gain_sur_couverture": round(float(diff.mean()), 1),
            "gain_ic95": round(float(1.96 * diff.std(ddof=1) / len(diff) ** 0.5), 1),
            "stations": [int(i) for i in reseaux[n]], "noms": [str(t["noms"][i]) for i in reseaux[n]],
            "stock": stock_du_matin(zone, p, reseaux[n], APPRENTISSAGE).tolist()}
    (RACINE / f"reports/stations_{nom}.json").write_text(json.dumps(sortie, indent=1, ensure_ascii=False))
    print(json.dumps(sortie, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    comparer(sys.argv[1] if len(sys.argv) > 1 else "base")
