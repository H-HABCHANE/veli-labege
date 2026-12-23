"""Construit les tables de temps entre domiciles, stations candidates et emplois -> data/tables.npz."""

import json
from collections import defaultdict

import numpy as np

from collecter import BRUT, POLES
from reseau import Couche, Transports, charger_osm, marche, xy

JOUR = "20270112"                                       # mardi hors vacances scolaires
HEURES = np.array([8.0, 8.25, 8.5, 8.75, 9.0]) * 3600   # arrivées visées pour le calcul des temps en bus et métro
PAS, RAYON, SEUIL = 500, 400, 350


def emplois_par_carreau(emplois):
    g = defaultdict(float)
    for e in emplois:
        g[(e["commune"], round(e["lat"] / 0.0018), round(e["lon"] / 0.0025))] += e["effectif"]
    cles = sorted(g)
    return (np.array([list(POLES).index(c) for c, _, _ in cles]), xy([a * 0.0018 for _, a, _ in cles],
            [b * 0.0025 for _, _, b in cles]), np.array([g[c] for c in cles]))


def candidates(domiciles, actifs, travail, effectif, tc):
    """Grille de 500 m autour des deux pôles, limitée aux endroits actifs, plus les arrêts les plus desservis."""
    coins = xy([43.505, 43.585], [1.462, 1.560])
    gx, gy = [np.arange(coins[0, i], coins[1, i], PAS) for i in (0, 1)]
    g = np.array([(x, y) for x in gx for y in gy])

    def activite(p):
        return ((np.hypot(*(p - domiciles).T) < RAYON) @ actifs) + ((np.hypot(*(p - travail).T) < RAYON) @ effectif)
    pts = [(p, f"grille {i}") for i, p in enumerate(g) if activite(p) >= SEUIL]
    dans = np.flatnonzero(((tc.pos > coins[0]) & (tc.pos < coins[1])).all(1))
    par_nom = defaultdict(list)
    for s in dans:
        par_nom[tc.noms[s]].append(s)
    passages = {n: int(tc.passages.reindex(v).fillna(0).sum()) for n, v in par_nom.items()}
    arrets = [n for n in sorted(passages, key=passages.get, reverse=True)[:12]]
    arrets += [n for n in par_nom if "SNCF" in n.upper() or n == "Gare de Labège"]
    arrets = list(dict.fromkeys(arrets))
    pts += [(tc.pos[par_nom[n]].mean(0), n) for n in arrets]
    pos = np.array([p for p, _ in pts])
    return pos, [n for _, n in pts], np.array([activite(p) for p in pos]), \
        np.array([passages.get(n, 0) for _, n in pts])


def main():
    f, c, e = [json.loads((BRUT / f"{n}.json").read_text()) for n in ("flux", "carreaux", "emplois")]
    c = [x for x in c if x["actifs"] > 0]
    dom, act = xy([x["lat"] for x in c], [x["lon"] for x in c]), np.array([x["actifs"] for x in c])
    codes = sorted({x["origine"] for x in f})
    com = np.array([codes.index(x["commune"]) for x in c])
    pole, trav, eff = emplois_par_carreau(e)
    flux = np.zeros((len(codes), len(POLES)))
    for x in f:
        flux[codes.index(x["origine"]), list(POLES).index(x["pole"])] = x["actifs"]
    tc = Transports(BRUT / "gtfs.zip", JOUR)
    sta, noms, activite, passages = candidates(dom, act, trav, eff, tc)
    print(len(dom), "domiciles", len(trav), "lieux d'emploi", len(sta), "stations candidates", flush=True)
    voies, noeuds = charger_osm(BRUT / "osm_voies.json")
    couches = {m: Couche(voies, noeuds, m) for m in ("voiture", "velo", "veli", "veli_m916")}
    cibles = np.vstack([trav, sta])
    t_tc = tc.temps(dom, cibles, HEURES)
    n = len(trav)
    tables = {"dom": dom, "actifs": act, "commune": com, "pole": pole, "trav": trav, "effectif": eff, "flux": flux,
              "sta": sta, "activite": activite, "passages": passages, "noms": np.array(noms), "codes": np.array(codes),
              "voiture": couches["voiture"].matrice(dom, trav), "velo": couches["velo"].matrice(dom, trav),
              "pied": marche(dom, trav), "tc": t_tc[:, :n], "tc_sta": t_tc[:, n:], "pied_sta": marche(dom, sta),
              "sta_trav": marche(sta, trav), "veli": couches["veli"].matrice(sta, sta),
              "veli_m916": couches["veli_m916"].matrice(sta, sta)}
    tables = {k: v.astype(np.float32) if v.dtype == float else v for k, v in tables.items()}
    np.savez_compressed(BRUT.parent / "tables.npz", **tables)


if __name__ == "__main__":
    main()
