"""Carte interactive (reports/mobilite/carte.html) et figures du README."""

import json

import folium
import matplotlib
import numpy as np
import pandas as pd
from commun import RAPPORTS
from marche import ROUTE_MIN_KM, charger, part_corrigee, prevoir

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLEU, ORANGE, GRIS = "#1f5fa8", "#d9661f", "#8a8f98"


def carte(p: pd.DataFrame, t: pd.DataFrame, cand: pd.DataFrame) -> None:
    m = folium.Map([39.5, -4.5], zoom_start=6, tiles="Esri.WorldGrayCanvas")
    vus = json.loads((RAPPORTS / "marche.json").read_text())["controle_canaries"]["vus"]
    existant = folium.FeatureGroup("Liaisons aériennes du continent, octobre 2024").add_to(m)
    vers_iles = folium.FeatureGroup("Liaisons aériennes avec les îles", show=False).add_to(m)
    nouveau = folium.FeatureGroup("Sans vol relevé, gain de temps estimé").add_to(m)

    def trait(groupe, r, couleur, epaisseur, texte):
        folium.PolyLine(
            [[t.lat[r.a], t.lon[r.a]], [t.lat[r.b], t.lon[r.b]]],
            color=couleur,
            weight=epaisseur,
            opacity=0.65,
            tooltip=folium.Tooltip(texte),
        ).add_to(groupe)

    for r in p[p.passagers.notna()].itertuples():
        part = "" if r.ile else f"<br>part de l'avion : {100 * part_corrigee(r.voyages, r.passagers, vus):.0f} %"
        trait(
            vers_iles if r.ile else existant,
            r,
            BLEU,
            1 + 6 * (r.passagers / 2e5) ** 0.5,
            f"<b>{r.liaison}</b><br>{r.passagers:,.0f} passagers aériens<br>{r.voyages:,.0f} voyages (mobiles){part}",
        )
    for r in cand.head(15).itertuples():
        trait(
            nouveau,
            r,
            ORANGE,
            4,
            f"<b>{r.liaison}</b><br>{r.voyages:,.0f} voyages par mois<br>gain : {r.gain_h:.1f} h"
            f"<br>{r.avion_mois:,.0f} passagers aériens estimés par mois",
        )
    for r in t.itertuples():
        folium.CircleMarker(
            [r.lat, r.lon],
            radius=2 + 6 * (r.pop / 6.8e6) ** 0.5,
            color="#333",
            weight=1,
            fill=True,
            tooltip=f"{r.nom} : {r.pop:,.0f} habitants",
        ).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(RAPPORTS / "carte.html")


def figures(p: pd.DataFrame) -> None:
    res, modes = (json.loads((RAPPORTS / f).read_text()) for f in ("marche.json", "modes.json"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    c = p[~p.ile & p.passagers.notna() & (p.vol_oiseau_km > ROUTE_MIN_KM) & p.sol_h.notna()]
    gain = c.sol_h - c.jet_h
    part = 100 * part_corrigee(c.voyages, c.passagers, res["controle_canaries"]["vus"])
    a.scatter(gain, part, s=8 + c.passagers / 1500, color=BLEU, alpha=0.6, linewidth=0)
    x = np.linspace(gain.min(), gain.max(), 100)
    a.plot(x, 100 * prevoir(res["part_avion"]["coefficients"], x), color=ORANGE, lw=2)
    for i in c[c.liaison.isin(["Barcelona – Madrid", "Madrid – Valencia", "Barcelona – Sevilla"])].index:
        a.annotate(c.liaison[i], (gain[i], part[i]), xytext=(9, -11), textcoords="offset points", fontsize=8)
    a.set(
        xlabel="Heures gagnées par l'avion, de porte à porte (hypothèses du texte)",
        ylabel="Part de l'avion (%)",
        title="Plus l'avion fait gagner de temps, plus il est choisi",
    )
    conf = np.array(modes["confusion"], float)
    conf = 100 * conf / conf.sum(1, keepdims=True)
    b.imshow(conf, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(conf)):
        for j in range(len(conf)):
            b.text(j, i, f"{conf[i, j]:.0f}", ha="center", va="center", color="white" if conf[i, j] > 55 else "#222")
    b.set(
        xticks=range(len(conf)),
        yticks=range(len(conf)),
        xlabel="Mode reconnu",
        ylabel="Mode réel",
        title="Reconnaissance du mode, en % (personnes jamais vues)",
    )
    b.set_xticklabels(modes["modes"])
    b.set_yticklabels(modes["modes"])
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    fig.savefig(RAPPORTS / "resultats.png", dpi=130)


if __name__ == "__main__":
    paires, territoires = charger()
    carte(paires, territoires, pd.read_csv(RAPPORTS / "candidates.csv", dtype={"a": str, "b": str}))
    figures(paires)
