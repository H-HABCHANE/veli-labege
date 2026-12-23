"""Réseau multicouche : routes et pistes OSM (plus courts chemins) et transports en commun GTFS (horaires réels)."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

LAT0, LON0 = 43.55, 1.48
VITESSE = {"motorway": 90, "trunk": 70, "primary": 45, "secondary": 40, "tertiary": 35, "unclassified": 35,
           "residential": 25, "living_street": 15}          # km/h en voiture, hors bouchons
DOUX = {"cycleway", "path", "pedestrian"}
VELO, VELI_MAX, MARCHE, DETOUR = 15.0, 28.0, 4.8, 1.3       # km/h ; détour à pied par rapport au vol d'oiseau
CHANGEMENT = 60                                             # secondes pour monter dans un véhicule


def xy(lat, lon):
    """Projection plane locale en mètres, suffisante à l'échelle d'une agglomération."""
    return np.c_[(np.asarray(lon) - LON0) * 111320 * np.cos(np.radians(LAT0)), (np.asarray(lat) - LAT0) * 110574]


def marche(a, b):
    """Secondes de marche entre deux ensembles de points."""
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    return d * DETOUR / (MARCHE / 3.6)


class Couche:
    """Une couche du réseau (voiture, velo, veli, ou veli_m916 si la M916 est autorisée)."""

    def __init__(self, voies, noeuds, mode):
        ids = {n: i for i, n in enumerate(noeuds)}
        pts = np.array(list(noeuds.values()))
        pos = xy(pts[:, 0], pts[:, 1])
        lignes, colonnes, temps = [], [], []
        accessible = np.zeros(len(pos), bool)               # on n'entre pas sur une voie rapide en pleine voie
        for v in voies:
            t = v["tags"]
            classe = t["highway"].removesuffix("_link")
            if mode == "voiture" and (classe in DOUX or t.get("access") in ("private", "no")):
                continue
            if mode != "voiture" and classe == "motorway":
                continue
            m916 = "916" in t.get("ref", "") or (t["highway"] == "trunk_link" and t.get("motorroad") != "yes")
            if classe == "trunk" and (mode in ("velo", "veli") or (mode == "veli_m916" and not m916)):
                continue
            if mode.startswith("veli") and classe in DOUX:           # quadricycle léger : pas de piste cyclable
                continue
            if mode == "velo" and (t.get("bicycle") == "no" or classe == "pedestrian"):
                continue
            km_h = VITESSE.get(classe, 25)
            km_h = VELO if mode == "velo" else km_h if mode == "voiture" else min(VELI_MAX, km_h)
            k = np.array([ids[n] for n in v["nodes"] if n in ids])
            accessible[k] |= classe not in ("motorway", "trunk")
            d = np.hypot(*(pos[k[1:]] - pos[k[:-1]]).T)
            sens = t.get("oneway:bicycle", t.get("oneway")) if mode == "velo" else t.get("oneway")
            unique = sens in ("yes", "1", "true") or t.get("junction") == "roundabout" or classe == "motorway"
            a, b = (k[1:], k[:-1]) if sens == "-1" else (k[:-1], k[1:])
            for u, w in ((a, b),) if unique or sens == "-1" else ((a, b), (b, a)):
                lignes.append(u)
                colonnes.append(w)
                temps.append(d / (km_h / 3.6))
        i, j = np.concatenate(lignes), np.concatenate(colonnes)
        t = np.concatenate(temps)
        ordre = np.lexsort((t, j, i))                       # arcs doubles : on garde le plus rapide
        i, j, t = i[ordre], j[ordre], np.maximum(t[ordre], 1e-3)
        garde = np.r_[True, (np.diff(i) != 0) | (np.diff(j) != 0)]
        n = len(pos)
        self.temps = csr_matrix((t[garde], (i[garde], j[garde])), shape=(n, n))
        _, comp = connected_components(self.temps, connection="strong")
        self.utiles = np.flatnonzero((comp == np.bincount(comp).argmax()) & accessible)
        self.arbre, self.pos = cKDTree(pos[self.utiles]), pos

    def accrocher(self, points):
        d, k = self.arbre.query(points)
        return self.utiles[k], d

    def matrice(self, origines, destinations):
        """Temps entre points. Le bout de trajet jusqu'au réseau est compté à 15 km/h."""
        (o, do), (d, dd) = self.accrocher(origines), self.accrocher(destinations)
        inverse = len(d) < len(o)
        g, src, cible = (self.temps.T.tocsr(), d, o) if inverse else (self.temps, o, d)
        m = np.vstack([dijkstra(g, indices=src[k:k + 64])[:, cible] for k in range(0, len(src), 64)])
        m = m.T if inverse else m
        return m + (do[:, None] + dd[None, :]) / (15 / 3.6)


def charger_osm(chemin):
    e = json.loads(chemin.read_text())["elements"]
    noeuds = {x["id"]: (x["lat"], x["lon"]) for x in e if x["type"] == "node"}
    return [x for x in e if x["type"] == "way"], noeuds


def secondes(serie):
    h = serie.str.split(":", expand=True).astype(int)
    return h[0] * 3600 + h[1] * 60 + h[2]


class Transports:
    def __init__(self, chemin, date, debut=5 * 3600, fin=22 * 3600):
        with zipfile.ZipFile(chemin) as z:
            def table(nom, cols):
                return pd.read_csv(io.BytesIO(z.read(nom)), usecols=cols, dtype=str)
            jours = table("calendar_dates.txt", ["service_id", "date", "exception_type"])
            actifs = set(jours[(jours.date == date) & (jours.exception_type == "1")].service_id)
            voyages = table("trips.txt", ["trip_id", "service_id", "route_id"])
            voyages = voyages[voyages.service_id.isin(actifs)]
            st = table("stop_times.txt", ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"])
            st = st[st.trip_id.isin(set(voyages.trip_id))].copy()
            arrets = table("stops.txt", ["stop_id", "stop_name", "stop_lat", "stop_lon"])
        arrets = arrets[arrets.stop_id.isin(set(st.stop_id))].reset_index(drop=True)
        self.noms = arrets.stop_name.to_numpy()
        self.pos = xy(arrets.stop_lat.astype(float), arrets.stop_lon.astype(float))
        num = dict(zip(arrets.stop_id, range(len(arrets)), strict=True))
        st["a"], st["d"], st["s"] = secondes(st.arrival_time), secondes(st.departure_time), st.stop_id.map(num)
        st["t"] = pd.factorize(st.trip_id)[0]
        st = st.assign(q=st.stop_sequence.astype(int)).sort_values(["t", "q"])
        suite = st.shift(-1)
        c = pd.DataFrame({"t": st.t, "de": st.s, "vers": suite.s, "dep": st.d, "arr": suite.a})[st.t == suite.t]
        self.connexions = c[(c.dep >= debut) & (c.arr <= fin)].astype(int).sort_values("dep").to_numpy()
        self.passages = st[(st.d >= 7 * 3600) & (st.d < 9.5 * 3600)].groupby("s").size()
        arbre = cKDTree(self.pos)
        self.voisins = []
        for s, v in enumerate(arbre.query_ball_point(self.pos, 400 / DETOUR)):
            v = np.array([k for k in v if k != s], int)
            self.voisins.append((v, np.hypot(*(self.pos[v] - self.pos[s]).T) * DETOUR / (MARCHE / 3.6)))

    def depart_au_plus_tard(self, cibles, heures, marche_max=900):
        """Pour chaque arrêt, dernière heure où y être pour atteindre chaque cible avant chaque heure limite.

        Parcours des connexions à l'envers (Connection Scan). Résultat : arrêts x cibles x heures (-inf si impossible).
        """
        egress = marche(self.pos, cibles)
        egress[egress > marche_max] = np.inf
        s = (np.asarray(heures, float)[None, None, :] - egress[:, :, None]).reshape(len(self.pos), -1)
        a_bord = np.zeros((self.connexions[:, 0].max() + 1, s.shape[1]), bool)
        for t, de, vers, dep, arr in self.connexions[::-1]:
            ok = a_bord[t] | (s[vers] >= arr)
            if not ok.any():
                continue
            a_bord[t] = ok
            mieux = ok & (dep - CHANGEMENT > s[de])
            if mieux.any():
                s[de, mieux] = dep - CHANGEMENT
                v, w = self.voisins[de]
                if len(v):
                    bloc = s[v]
                    s[v] = np.where(mieux, np.maximum(bloc, dep - CHANGEMENT - w[:, None]), bloc)
        return s.reshape(len(self.pos), len(cibles), len(heures))

    def temps(self, origines, cibles, heures, marche_max=900):
        """Durée porte à porte moyenne, marche et attente comprises. Infinie si une des heures est impossible."""
        s = self.depart_au_plus_tard(cibles, heures, marche_max)
        acces = marche(origines, self.pos)
        sortie = np.full((len(origines), len(cibles)), np.inf)
        for i, ligne in enumerate(acces):
            k = np.flatnonzero(ligne <= marche_max)
            if len(k):
                depart = (s[k] - ligne[k, None, None]).max(0)
                sortie[i] = (np.asarray(heures) - depart).mean(1)
        return sortie
