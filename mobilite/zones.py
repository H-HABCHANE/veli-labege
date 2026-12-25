"""Territoires (provinces, ou îles pour les archipels), aéroports, temps de route et de train.

python mobilite/zones.py      # écrit data/mobilite/{zones,territoires,liaisons}.csv
"""

import io
import json
import struct
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from commun import BRUT, RACINE

ESPAGNE, SORTIE = BRUT / "espagne", RACINE / "data/mobilite"
ARCHIPELS = {"07", "35", "38"}
JOUR_TRAIN = 20270113  # un mercredi ordinaire de l'horaire publié


def km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def plus_proche(lat, lon, lats, lons) -> np.ndarray:
    return km(
        np.asarray(lat)[:, None], np.asarray(lon)[:, None], np.asarray(lats)[None], np.asarray(lons)[None]
    ).argmin(1)


def centroides() -> pd.DataFrame:
    from pyproj import Transformer

    shp = (ESPAGNE / "zonificacion_gaus_centroides.shp").read_bytes()
    dbf = (ESPAGNE / "zonificacion_gaus_centroides.dbf").read_bytes()
    n, entete, taille = struct.unpack("<IHH", dbf[4:12])
    ids = [dbf[entete + i * taille + 1 : entete + i * taille + 1 + dbf[48]].decode("utf-8").strip() for i in range(n)]
    xy = np.array([struct.unpack("<2d", shp[100 + 28 * i + 12 : 100 + 28 * i + 28]) for i in range(n)])
    lon, lat = Transformer.from_crs(25830, 4326, always_xy=True).transform(*xy.T)
    return pd.DataFrame({"zone": ids, "lat": lat, "lon": lon})


def lire_liaisons_air() -> pd.DataFrame:
    """Passagers mensuels (deux sens réunis) par paire d'aéroports espagnols ; chaque paire est déclarée deux fois."""
    d = json.loads((ESPAGNE / "air.json").read_text())
    dim, n = d["dimension"], d["size"][d["id"].index("airp_pr")]
    mois = dim["freq"]["category"]["index"]["M"] * n
    paires = {}
    for cle, i in dim["airp_pr"]["category"]["index"].items():
        pays1, a, pays2, b = cle.split("_")
        if pays1 == pays2 == "ES" and str(mois + i) in d["value"]:
            paires[tuple(sorted((a, b)))] = d["value"][str(mois + i)]
    return pd.DataFrame([(*p, v) for p, v in paires.items()], columns=["a", "b", "passagers"])


def temps_train(zones: pd.DataFrame) -> pd.DataFrame:
    """Train direct le plus rapide et nombre de trains directs par jour entre territoires."""
    z = zipfile.ZipFile(ESPAGNE / "renfe.zip")

    def lire(nom):
        t = pd.read_csv(io.BytesIO(z.read(nom)), dtype=str, skipinitialspace=True)
        t.columns = t.columns.str.strip()
        return t.apply(lambda c: c.str.strip())

    cal = lire("calendar.txt")
    actifs = cal[
        (cal.wednesday == "1") & (cal.start_date.astype(int) <= JOUR_TRAIN) & (cal.end_date.astype(int) >= JOUR_TRAIN)
    ]
    trips = lire("trips.txt")
    trips = trips[trips.service_id.isin(actifs.service_id)]
    stops = lire("stops.txt")
    i = plus_proche(stops.stop_lat.astype(float), stops.stop_lon.astype(float), zones.lat, zones.lon)
    stops["t"] = zones.territoire.to_numpy()[i]
    s = lire("stop_times.txt")
    s = s[s.trip_id.isin(trips.trip_id)].merge(stops[["stop_id", "t"]], on="stop_id")
    for c in ("arrival_time", "departure_time"):
        h = s[c].str.split(":", expand=True).astype(int)
        s[c] = h[0] + h[1] / 60
    p = s.merge(s, on="trip_id", suffixes=("", "2"))
    p["h"] = p.arrival_time2 - p.departure_time
    p = p[(p.h > 0) & (p.t != p.t2)]
    p["a"], p["b"] = np.minimum(p.t, p.t2), np.maximum(p.t, p.t2)
    return p.groupby(["a", "b"]).agg(train_h=("h", "min"), trains_jour=("trip_id", "nunique")).reset_index()


def main() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    rel = pd.read_csv(ESPAGNE / "relacion.csv", sep="|", dtype=str).dropna(subset=["gau_mitma", "municipio_ine"])
    province = rel.groupby("gau_mitma")["municipio_ine"].agg(lambda c: c.str[:2].mode()[0])
    zones = centroides()
    zones["province"] = zones.zone.map(province)
    zones = zones.dropna(subset=["province"]).reset_index(drop=True)
    pop = pd.read_csv(ESPAGNE / "poblacion_gaus.csv", sep="|", names=["zone", "pop"], dtype={"zone": str})
    zones = zones.merge(pop, on="zone", how="left").fillna({"pop": 0})
    perdues = pop[(pop["pop"] > 0) & ~pop.zone.isin(zones.zone)]
    if len(
        perdues
    ):  # arrivé une fois : les noms accentués étaient mal lus, et 4,7 millions d'habitants disparaissaient
        raise ValueError(f"{len(perdues)} zones habitées sans position : {list(perdues.zone[:5])}")

    aero = pd.read_csv(ESPAGNE / "airports.csv")
    aero = aero[
        (aero.iso_country == "ES") & (aero.scheduled_service == "yes") & aero.ident.str.match(r"^(LE|GC|GE)..$")
    ]
    # Archipels : une île par aéroport principal
    iles = zones.province.isin(ARCHIPELS)
    pistes = aero[aero.ident.str.startswith("GC") | aero.ident.isin(["LEPA", "LEIB", "LEMH"])]
    zones["territoire"] = zones.province
    zones.loc[iles, "territoire"] = pistes.ident.to_numpy()[
        plus_proche(zones[iles].lat, zones[iles].lon, pistes.latitude_deg, pistes.longitude_deg)
    ]
    zones["territoire"] = zones.territoire.replace("GCTS", "GCXO")  # Tenerife a deux aéroports
    noms = pd.read_csv(ESPAGNE / "nombres_gaus.csv", sep="|", dtype=str).set_index("ID")["name"]
    tete = zones.sort_values("pop").groupby("territoire").tail(1).set_index("territoire").sort_index()
    tete["nom"] = tete.zone.map(noms).str.replace(r"^GAU ", "", regex=True)
    tete["pop"] = zones.groupby("territoire")["pop"].sum()
    tete["ile"] = tete.index.str.len() == 4

    aero["t"] = zones.territoire.to_numpy()[plus_proche(aero.latitude_deg, aero.longitude_deg, zones.lat, zones.lon)]
    vers = aero.set_index("ident")["t"]
    air = lire_liaisons_air()
    air["ta"], air["tb"] = air.a.map(vers), air.b.map(vers)
    print("aéroports sans territoire :", sorted(set(air.a[air.ta.isna()]) | set(air.b[air.tb.isna()])))
    air = air.dropna().query("ta != tb")
    air["a"], air["b"] = np.minimum(air.ta, air.tb), np.maximum(air.ta, air.tb)
    air = air.groupby(["a", "b"], as_index=False)["passagers"].sum()

    paires = pd.DataFrame([(a, b) for i, a in enumerate(tete.index) for b in tete.index[i + 1 :]], columns=["a", "b"])
    A, B = tete.loc[paires.a], tete.loc[paires.b]
    paires["vol_oiseau_km"] = km(A.lat.to_numpy(), A.lon.to_numpy(), B.lat.to_numpy(), B.lon.to_numpy()).round(1)
    terre = tete[~tete.ile & ~tete.index.isin(["51", "52"])]
    url = (
        "https://router.project-osrm.org/table/v1/driving/"
        + ";".join(f"{x:.4f},{y:.4f}" for x, y in zip(terre.lon, terre.lat, strict=True))
        + "?annotations=duration"
    )
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "etude-mobilite"}), timeout=60) as r:
        d = np.array(json.load(r)["durations"]) / 3600
    rang = {t: i for i, t in enumerate(terre.index)}
    paires["route_h"] = [
        round((d[rang[a], rang[b]] + d[rang[b], rang[a]]) / 2, 2) if a in rang and b in rang else np.nan
        for a, b in zip(paires.a, paires.b, strict=True)
    ]
    paires = paires.merge(temps_train(zones).round(2), "left", ["a", "b"]).merge(air, "left", ["a", "b"])
    suivis = set(air.a) | set(air.b)  # Eurostat ne suit que les aéroports principaux
    paires["aeroports"] = paires.a.isin(suivis) & paires.b.isin(suivis)

    zones[["zone", "territoire"]].to_csv(SORTIE / "zones.csv", index=False)
    tete[["nom", "lat", "lon", "pop", "ile"]].round(4).to_csv(SORTIE / "territoires.csv")
    paires.to_csv(SORTIE / "liaisons.csv", index=False)
    print(
        len(zones),
        "zones,",
        len(tete),
        "territoires,",
        len(paires),
        "paires,",
        paires.passagers.notna().sum(),
        "avec avion,",
        paires.train_h.notna().sum(),
        "avec train direct",
    )


if __name__ == "__main__":
    main()
