"""Que devient le choix des stations quand les hypothèses non mesurées changent ? -> reports/sensibilite.json"""

import json

import numpy as np

from optimiser import valeur
from simulation import RACINE, Parametres, Zone

JOURS = range(1000, 1030)
CAS = {"base": {}, "flotte 30": {"flotte": 30}, "flotte 90": {"flotte": 90}, "flotte 120": {"flotte": 120},
       "VELI peu attirant": {"attrait_veli": -0.7}, "VELI très attirant": {"attrait_veli": 0.7},
       "minute deux fois moins lourde": {"beta": 0.03}, "minute 1,5 fois plus lourde": {"beta": 0.09},
       "trajet à 3 euros": {"cout_veli": 3.0}, "bouchons plus forts": {"bouchons": 1.8},
       "marche limitée à 8 minutes": {"marche_max": 8.0}, "M916 ouverte aux VELI": {"m916": True}}


def main():
    zone = Zone()
    r = json.loads((RACINE / "reports/stations_base.json").read_text())["resultats"]
    sortie = {}
    for nom, change in CAS.items():
        p = Parametres(**change)
        zone.calibrer(p)
        b = {n: valeur(zone, p, r[n]["stations"], JOURS) for n in ("optimise", "couverture_sans_simulation")}
        s = {n: np.array([x["servis"] for x in v]) for n, v in b.items()}
        d = s["optimise"] - s["couverture_sans_simulation"]
        sortie[nom] = {"servis": round(float(s["optimise"].mean()), 1),
                       "part_servie": round(float(np.mean([x["part_servie"] for x in b["optimise"]])), 3),
                       "par_vehicule": round(float(np.mean([x["trajets_par_vehicule"] for x in b["optimise"]])), 2),
                       "km_voiture_evites": round(float(np.mean([x["km_voiture_evites"] for x in b["optimise"]]))),
                       "avantage_sur_couverture": round(float(d.mean()), 1),
                       "ic95": round(float(1.96 * d.std(ddof=1) / len(d) ** 0.5), 1)}
        print(nom, sortie[nom], flush=True)
    (RACINE / "reports/sensibilite.json").write_text(json.dumps(sortie, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
