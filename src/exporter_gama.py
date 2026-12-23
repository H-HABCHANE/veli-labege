"""Écrit data/gama pour gama/autopartage.gaml, puis compare les deux programmes. Usage : exporter|comparer."""

import json
import sys

import numpy as np

from optimiser import APPRENTISSAGE
from simulation import RACINE, Parametres, Zone, simuler, stock_du_matin

DOSSIER = RACINE / "data/gama"


def contexte():
    zone, p = Zone(), Parametres()
    zone.calibrer(p)
    stations = json.loads((RACINE / "reports/stations_base.json").read_text())["resultats"]["optimise"]["stations"]
    return zone, p, stations, stock_du_matin(zone, p, stations, APPRENTISSAGE)


def exporter(premiere=70):
    zone, p, stations, stock = contexte()
    DOSSIER.mkdir(exist_ok=True)
    tous = Parametres(presence=1.0)
    tirages = [zone.population(tous, np.random.default_rng(g)) for g in range(premiere, premiere + 3)]
    dom, trav = [np.concatenate([t[k] for t in tirages]) for k in (0, 1)]
    _, u, _ = zone.utilites(p, dom, trav)
    a, b, total, acces, _, roule = zone.trajets_veli(p, stations, dom, trav)
    u_veli = -p.beta * (total + p.cout_veli * 60 / p.valeur_temps) + p.constantes[1] + p.attrait_veli
    ok = np.isfinite(total)
    x0 = np.array([-6500, -7000])
    h = np.c_[zone.t["dom"][dom] - x0, np.maximum(u + p.constantes, -99), u_veli, total, acces, a, b][ok]
    np.savetxt(DOSSIER / "habitants.csv", h, "%.4f", ",")
    np.savetxt(DOSSIER / "stations.csv", np.c_[zone.t["sta"][stations] - x0, stock], "%.1f", ",")
    np.savetxt(DOSSIER / "conduite.csv", np.where(np.isfinite(roule), roule, 9999), "%.4f", ",")
    print(len(h), "habitants exportés")


def comparer():
    zone, p, stations, stock = contexte()
    g = np.loadtxt(DOSSIER / "resultats.csv", delimiter=",")
    py = np.array([[b[k] for k in ("servis", "refus", "detours")] for b in
                   (simuler(zone, p, stations, s, stock).bilan() for s in range(6000, 6060))])
    sortie = {"repetitions": [len(g), len(py)]}
    for i, nom in enumerate(("servis", "refus", "detours")):
        e = 1.96 * (g[:, i].var(ddof=1) / len(g) + py[:, i].var(ddof=1) / len(py)) ** 0.5
        sortie[nom] = {"gama": round(float(g[:, i].mean()), 1), "python": round(float(py[:, i].mean()), 1),
                       "ecart": round(float(g[:, i].mean() - py[:, i].mean()), 1), "ic95": round(float(e), 1)}
    (RACINE / "reports/gama.json").write_text(json.dumps(sortie, indent=1))
    print(json.dumps(sortie))


if __name__ == "__main__":
    exporter(*map(int, sys.argv[2:])) if sys.argv[1] == "exporter" else comparer()
