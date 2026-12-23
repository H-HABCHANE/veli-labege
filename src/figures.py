"""Figures du README. Usage : python src/figures.py"""

import json

import matplotlib.pyplot as plt
import numpy as np

from collecter import BRUT
from reseau import xy
from simulation import RACINE

BLEU, ORANGE, ENCRE, GRIS = "#257de0", "#f47230", "#191919", "#666666"
NOMS = {"arrets_les_plus_desservis": "Arrêts les plus desservis", "lieux_les_plus_actifs": "Lieux les plus actifs",
        "couverture_sans_simulation": "Couverture, sans simulation", "optimise": "Recherche avec simulation"}
plt.rcParams.update({"font.size": 10, "text.color": ENCRE, "axes.labelcolor": GRIS, "xtick.color": GRIS,
                     "ytick.color": ENCRE, "axes.spines.top": False, "axes.spines.right": False})


def lire(nom):
    return json.loads((RACINE / f"reports/{nom}.json").read_text())


def carte():
    r = lire("stations_base")["resultats"]["optimise"]
    with np.load(RACINE / "data/tables.npz") as z:
        dom, act, trav, eff, sta = (z[k] for k in ("dom", "actifs", "trav", "effectif", "sta"))
    fig, ax = plt.subplots(figsize=(8, 7.2))
    e = json.loads((BRUT / "osm_voies.json").read_text())["elements"]
    n = {x["id"]: (x["lat"], x["lon"]) for x in e if x["type"] == "node"}
    for v in e:
        c = v.get("tags", {}).get("highway")
        if c in ("motorway", "trunk", "primary", "secondary", "tertiary"):
            p = xy(*zip(*[n[k] for k in v["nodes"]], strict=True)) / 1000
            ax.plot(*p.T, color="#c4c4c4", lw=2.2 if c in ("motorway", "trunk") else 0.8, zorder=1)
    ax.scatter(*dom.T / 1000, s=act / 6, marker="s", color="#dcdcdc", lw=0, zorder=0, label="Habitants (INSEE)")
    ax.scatter(*trav.T / 1000, s=eff / 6, color=ORANGE, alpha=0.75, lw=0, zorder=2, label="Emplois (répertoire Sirene)")
    s = sta[r["stations"]] / 1000
    ax.scatter(*s.T, s=230, color=BLEU, ec="white", lw=2, zorder=3, label="Stations retenues, véhicules à 5 h")
    for p, k in zip(s, r["stock"], strict=True):
        ax.annotate(str(k), p, ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=4)
    for nom, (la, lo) in {"Métro Ramonville": (43.5559, 1.4774), "Gare Labège Innopole": (43.5479, 1.5136)}.items():
        p = xy([la], [lo])[0] / 1000
        ax.plot(*p, "D", color=ENCRE, ms=6, mec="white", zorder=5)
        ax.annotate(nom, p, xytext=(9, 7), textcoords="offset points", fontsize=9, zorder=6,
                    bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1})
    ax.set(xlim=(-1.9, 5.9), ylim=(-4.6, 3.4), aspect="equal", xlabel="km", ylabel="km")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, markerscale=0.7, fontsize=9)
    fig.savefig(RACINE / "reports/carte.png", dpi=130, bbox_inches="tight")


def comparaison():
    r = lire("stations_base")["resultats"]
    s = {k: v for k, v in lire("sensibilite").items() if k != "base"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.75})
    v = [r[k]["servis"] for k in NOMS]
    a.barh(list(NOMS.values()), v, height=0.5, color=BLEU)
    for i, x in enumerate(v):
        a.annotate(f"{x:.0f}", (x, i), xytext=(5, 0), textcoords="offset points", va="center")
    a.set_title("Trajets servis par jour, 60 véhicules, 8 stations", loc="left", fontsize=10)
    a.set_xlim(0, max(v) * 1.15)
    n = list(s)[::-1]
    b.errorbar([s[k]["avantage_sur_couverture"] for k in n], n, xerr=[s[k]["ic95"] for k in n], fmt="o", ms=8,
               color=BLEU, lw=2)
    b.axvline(0, color=GRIS, lw=1)
    b.set_title("Trajets gagnés face à la couverture, selon l'hypothèse", loc="left", fontsize=10)
    for ax in (a, b):
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
    fig.savefig(RACINE / "reports/comparaison.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    carte()
    comparaison()
