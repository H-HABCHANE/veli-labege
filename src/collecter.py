"""Télécharge les données ouvertes dans data/brut. Usage : python src/collecter.py (environ 5 minutes)."""

import csv
import io
import json
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

BRUT = Path(__file__).resolve().parents[1] / "data/brut"
ZONE = "43.48,1.35,43.67,1.60"
POLES = {"31254": "Labège", "31446": "Ramonville-Saint-Agne"}
COMMUNES = ["Toulouse", "Ramonville-Saint-Agne", "Castanet-Tolosan", "Saint-Orens-de-Gameville", "Labège",
            "Escalquens", "Auzeville-Tolosane", "Balma", "Quint-Fonsegrives", "Pompertuzat", "Péchabou",
            "Belberaud", "Auzielle", "Lauzerville"]
# Milieu des tranches d'effectif salarié du répertoire Sirene
EFFECTIF = {"01": 1.5, "02": 4, "03": 7.5, "11": 15, "12": 35, "21": 75, "22": 150, "31": 225, "32": 375,
            "41": 750, "42": 1500, "51": 3500, "52": 7500, "53": 12000}
GTFS = "https://www.data.gouv.fr/api/1/datasets/r/64318177-f5b5-4144-a6be-2d0f22d26c77"
FLUX = ("https://www.insee.fr/fr/statistiques/fichier/8998300/"
        "base-flux-mobilite-domicile-lieu-travail-2023_csv.zip")
VOIES = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|cycleway|path|pedestrian|"
         "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link")


def lire(url, donnees=None, essais=4):
    for i in range(essais):
        try:
            r = urllib.request.Request(url, donnees, {"User-Agent": "veli-etude/1.0"})
            return urllib.request.urlopen(r, timeout=180).read()
        except OSError:
            if i == essais - 1:
                raise
            time.sleep(3 * (i + 1))


def fichier(nom, url, donnees=None):
    if not (BRUT / nom).exists():
        (BRUT / nom).write_bytes(lire(url, donnees))
        print("ok", nom, flush=True)


def flux():
    fichier("flux.zip", FLUX)
    with zipfile.ZipFile(BRUT / "flux.zip") as z:
        texte = io.TextIOWrapper(z.open(z.namelist()[0]), "utf-8")
        lignes = [x for x in csv.DictReader(texte, delimiter=";") if x["DCLT"] in POLES]
    return [{"origine": x["CODGEO"], "nom": x["LIBGEO"], "pole": x["DCLT"], "actifs": float(x["NBFLUX_C23_ACTOCC15P"])}
            for x in lignes]


def est_nombre(x):
    try:
        return bool(float(x))
    except (TypeError, ValueError):     # adresses non diffusibles
        return False


def etablissements(commune):
    sortie, page = [], 1
    while True:
        q = {"code_commune": commune, "etat_administratif": "A", "tranche_effectif_salarie": ",".join(EFFECTIF),
             "per_page": 25, "page": page, "limite_matching_etablissements": 100, "minimal": "true",
             "include": "matching_etablissements"}
        r = json.loads(lire("https://recherche-entreprises.api.gouv.fr/search?" + urllib.parse.urlencode(q)))
        for e in r["results"]:
            for t in e["matching_etablissements"]:
                n = EFFECTIF.get(t.get("tranche_effectif_salarie") or "")
                if n and t["etat_administratif"] == "A" and t["commune"] == commune and est_nombre(t.get("latitude")):
                    sortie.append({"commune": commune, "lat": float(t["latitude"]), "lon": float(t["longitude"]),
                                   "effectif": n})
        if page >= r["total_pages"]:
            return sortie
        page += 1
        time.sleep(0.16)


def main():
    BRUT.mkdir(parents=True, exist_ok=True)
    fichier("gtfs.zip", GTFS)
    f = [x for x in flux() if x["nom"] in COMMUNES]
    (BRUT / "flux.json").write_text(json.dumps(f, ensure_ascii=False))
    carreaux = []
    for code in sorted({x["origine"] for x in f}):
        q = {"SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "COUNT": 5000,
             "TYPENAMES": "INSEE.FILOSOFI.INDICATORS:carreaux_200m", "OUTPUTFORMAT": "application/json",
             "CQL_FILTER": f"depcom='{code}'"}
        for e in json.loads(lire("https://data.geopf.fr/wfs/ows?" + urllib.parse.urlencode(q)))["features"]:
            p, xy = e["properties"], e["geometry"]["coordinates"][0][0][:4]
            carreaux.append({"commune": code, "lat": round(sum(c[1] for c in xy) / 4, 6),
                             "lon": round(sum(c[0] for c in xy) / 4, 6),
                             "actifs": p["ind_25_39"] + p["ind_40_54"] + p["ind_55_64"] / 2})
    (BRUT / "carreaux.json").write_text(json.dumps(carreaux))
    print("carreaux", len(carreaux), flush=True)
    emplois = [e for p in POLES for e in etablissements(p)]
    (BRUT / "emplois.json").write_text(json.dumps(emplois))
    print("établissements", len(emplois), "effectif", sum(e["effectif"] for e in emplois), flush=True)
    q = f"[out:json][timeout:160];way[highway~'^({VOIES})$']({ZONE});out body;>;out skel qt;"
    fichier("osm_voies.json", "https://overpass-api.de/api/interpreter", urllib.parse.urlencode({"data": q}).encode())


if __name__ == "__main__":
    main()
