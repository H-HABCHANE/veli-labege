"""Une journée d'autopartage : choix modal logit, puis stock limité de véhicules dans chaque station."""

import heapq
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
MODES = ["voiture", "tc", "velo", "pied", "veli"]


@dataclass
class Parametres:
    """Hypothèses du modèle. Seule la part de la voiture vient d'une source locale (voir README)."""
    beta: float = 0.06                  # poids d'une minute dans le logit
    valeur_temps: float = 12.0          # euros par heure
    presence: float = 0.75              # actifs qui se déplacent un jour donné
    bouchons: float = 1.4               # temps voiture en pointe / temps à vide
    stationner: float = 5.0             # minutes
    cout_voiture_km: float = 0.15
    prise_veli: float = 4.0             # minutes pour prendre et rendre le véhicule
    cout_veli: float = 1.5              # euros par trajet
    marche_max: float = 12.0            # minutes jusqu'à une station
    parts: tuple = (0.80, 0.10, 0.07, 0.03)     # voiture, transports, vélo, marche, sans VELI
    attrait_veli: float = 0.0           # écart entre la constante du VELI et celle des transports
    flotte: int = 60
    places: int = 16                    # par station
    m916: bool = False
    constantes: np.ndarray = field(default=None, repr=False)


class Zone:
    def __init__(self, chemin=RACINE / "data/tables.npz"):
        with np.load(chemin) as z:
            self.t = {k: z[k] for k in z.files}
        self.cache, self.filtrer, self.memo, self.reseau_memo = {}, True, {}, None

    def population(self, p, rng):
        """Tire les actifs du jour : domicile selon la population, emploi selon les effectifs, heures aléatoires."""
        t, dom, trav = self.t, [], []
        for c in range(t["flux"].shape[0]):
            ici = np.flatnonzero(t["commune"] == c)
            for k in range(t["flux"].shape[1]):
                n = rng.binomial(round(float(t["flux"][c, k])), p.presence)
                la = np.flatnonzero(t["pole"] == k)
                poids_d, poids_t = t["actifs"][ici].astype(float), t["effectif"][la].astype(float)
                dom.append(rng.choice(ici, n, p=poids_d / poids_d.sum()))
                trav.append(rng.choice(la, n, p=poids_t / poids_t.sum()))
        dom, trav = np.concatenate(dom), np.concatenate(trav)
        arrivee = np.clip(rng.normal(8.75, 0.65, len(dom)), 6.5, 11) * 60
        depart = np.clip(arrivee + rng.normal(8.9, 0.7, len(dom)) * 60, 15 * 60, 21 * 60)
        return dom, trav, arrivee, depart

    def utilites(self, p, dom, trav):
        """Temps (minutes) et utilité des quatre modes existants, sans les constantes."""
        t = self.t
        voiture = t["voiture"][dom, trav] / 60
        km = voiture * 0.55                                     # environ 33 km/h de moyenne à vide
        temps = np.stack([voiture * p.bouchons + p.stationner, t["tc"][dom, trav] / 60, t["velo"][dom, trav] / 60,
                          t["pied"][dom, trav] / 60], 1).astype(float)
        cout = np.zeros_like(temps)
        cout[:, 0] = km * p.cout_voiture_km
        temps[temps > 180] = np.inf
        return temps, -p.beta * (temps + cout * 60 / p.valeur_temps), km

    def calibrer(self, p, graine=12345):
        """Ajuste les constantes pour retrouver les parts modales observées sans VELI."""
        dom, trav, *_ = self.population(p, np.random.default_rng(graine))
        _, u, _ = self.utilites(p, dom, trav)
        c, cible = np.zeros(4), np.array(p.parts)
        for _ in range(200):
            e = np.exp(u + c)
            c += np.log(cible / (e / e.sum(1, keepdims=True)).mean(0))
            c -= c[0]
        p.constantes = c
        return c

    def tirage(self, p, graine):
        """Tout l'aléa d'une journée. Gardé en mémoire : deux réseaux de stations sont comparés sur les mêmes jours."""
        cle = (graine, p.presence, p.beta, p.parts, p.m916, p.marche_max, p.attrait_veli, p.cout_veli, p.prise_veli)
        if cle not in self.cache:
            rng = np.random.default_rng(graine)
            dom, trav, arrivee, depart = self.population(p, rng)
            temps, u, km = self.utilites(p, dom, trav)
            fixe = u + p.constantes
            u = fixe + rng.gumbel(size=u.shape)
            if len(self.cache) > 150:
                self.cache.clear()
            r = {"dom": dom, "trav": trav, "arrivee": arrivee, "depart": depart, "temps": temps, "u": u, "km": km,
                 "sans": u.argmax(1), "g_matin": rng.gumbel(size=len(dom)), "g_soir": rng.gumbel(size=len(dom)),
                 "tc_soir": fixe[:, 1] + rng.gumbel(size=len(dom))}
            garde = self.clients_possibles(p, r) if self.filtrer else slice(None)
            self.cache[cle] = {k: v[garde] for k, v in r.items()}
        return self.cache[cle]

    def demande(self, p, stations, graine):
        """Meilleur trajet VELI de chacun et volonté de le prendre le matin. Le dernier réseau reste en mémoire."""
        r = self.tirage(p, graine)
        cle = (tuple(int(i) for i in stations), p.m916, p.marche_max, p.prise_veli)
        if cle != self.reseau_memo:
            self.reseau_memo, self.memo = cle, {}
        if (graine, id(r)) not in self.memo:
            trajets = self.trajets_veli(p, stations, r["dom"], r["trav"])
            fixe = -p.beta * (trajets[2] + p.cout_veli * 60 / p.valeur_temps) + p.constantes[1] + p.attrait_veli
            veut = np.flatnonzero(fixe + r["g_matin"] > r["u"].max(1))
            self.memo[(graine, id(r))] = (r, trajets, fixe, veut)
        return self.memo[(graine, id(r))]

    def clients_possibles(self, p, r):
        """Garde ceux qui prendraient un VELI si toutes les stations candidates existaient : même résultat."""
        t = self.t
        fin = t["sta_trav"] / 60
        fin = np.where(fin <= p.marche_max, fin, np.inf)
        roule = t["veli_m916" if p.m916 else "veli"] / 60 + p.prise_veli
        suite = np.stack([(roule + fin[:, k]).min(1) for k in range(fin.shape[1])])
        pied = t["pied_sta"][r["dom"]] / 60
        acces = np.minimum(np.where(pied <= p.marche_max, pied, np.inf), t["tc_sta"][r["dom"]] / 60)
        total = (acces + suite[r["trav"]]).min(1) - 1e-3        # borne basse, marge pour les arrondis
        u = -p.beta * (total + p.cout_veli * 60 / p.valeur_temps) + p.constantes[1] + p.attrait_veli
        return (u + r["g_matin"] > r["u"].max(1)) | ((r["sans"] == 1) & (u + r["g_soir"] > r["tc_soir"]))

    def trajets_veli(self, p, stations, dom, trav):
        """Meilleur couple (station de départ, station d'arrivée) de chacun, accès à pied ou en transports."""
        t = self.t
        s = np.asarray(stations)
        pied = t["pied_sta"][np.ix_(dom, s)] / 60
        tc = t["tc_sta"][np.ix_(dom, s)] / 60
        acces = np.minimum(np.where(pied <= p.marche_max, pied, np.inf), tc)
        roule = t["veli_m916" if p.m916 else "veli"][np.ix_(s, s)] / 60 + p.prise_veli
        roule = np.where(np.eye(len(s), dtype=bool), np.inf, roule)
        fin = t["sta_trav"][np.ix_(s, trav)].T / 60
        fin = np.where(fin <= p.marche_max, fin, np.inf)
        total = acces[:, :, None] + roule[None] + fin[:, None, :]
        k = total.reshape(len(dom), -1).argmin(1)
        a, b = np.divmod(k, len(s))
        i = np.arange(len(dom))
        return a, b, total[i, a, b], acces[i, a], roule[a, b], roule


class Journee:
    """Avance événement par événement. `deplacer` permet à un exploitant de rééquilibrer les stations."""

    def __init__(self, zone, p, stations, graine, stock=None):
        self.p, self.stations, n = p, stations, len(stations)
        r, (a, b, total, acces, conduite, self.roule), fixe, self.veut = zone.demande(p, stations, graine)
        arrivee, depart, temps, self.km, self.sans = (r[k] for k in ("arrivee", "depart", "temps", "km", "sans"))
        dom = r["dom"]                                          # `sans` : mode choisi si le VELI n'existait pas
        # Le soir, seuls ceux qui ne sont pas venus en voiture ou à vélo peuvent choisir : bus ou VELI
        u_soir, tc_soir = fixe + r["g_soir"], r["tc_soir"]
        self.temps_sans = temps[np.arange(len(dom)), self.sans]
        self.total, self.a, self.b, self.conduite = total, a, b, conduite
        self.places = np.full(n, p.places)
        self.stock = np.array(stock if stock is not None else self._partage(n, p.flotte), int)
        self.demandes = np.zeros((n, 2), int)                   # par station : demandes, demandes non servies
        self.servis, self.refus, self.detours, self.km_voiture, self.gain = 0, 0, 0, 0.0, 0.0
        self.t, self.file, self.k = 0.0, [], 0
        self.veli_matin = np.zeros(len(dom), bool)
        self.voulait_soir = (u_soir > tc_soir) & np.isfinite(total)
        for i in self.veut:
            self._ajouter(arrivee[i] - total[i] + acces[i], "matin", i)
        venus = np.flatnonzero(self.voulait_soir & (self.sans == 1))
        for i in np.union1d(venus, self.veut):
            self._ajouter(depart[i] + total[i] - acces[i] - conduite[i], "soir", i)

    @staticmethod
    def _partage(n, flotte):
        return np.full(n, flotte // n) + (np.arange(n) < flotte % n)

    def _ajouter(self, t, nature, *infos):
        self.k += 1
        heapq.heappush(self.file, (float(t), self.k, nature, infos))

    def avancer(self, fin):
        while self.file and self.file[0][0] <= fin:
            self.t, _, nature, infos = heapq.heappop(self.file)
            if nature == "rendre":
                self._rendre(*infos)
            elif nature == "livrer":
                self._livrer(*infos)
            else:
                self._demander(nature, *infos)
        self.t = fin
        return self

    def _demander(self, nature, i):
        if nature == "soir" and not (self.voulait_soir[i] and (self.veli_matin[i] or self.sans[i] == 1)):
            return                                              # venu en voiture ou à vélo : repart de même
        de, vers = (self.a[i], self.b[i]) if nature == "matin" else (self.b[i], self.a[i])
        self.demandes[de, 0] += 1
        if self.stock[de] == 0:
            self.demandes[de, 1] += 1
            self.refus += 1
            return
        self.stock[de] -= 1
        self.servis += 1
        if nature == "matin":
            self.veli_matin[i] = True
            if self.sans[i] == 0:
                self.km_voiture += self.km[i]
            self.gain += self.temps_sans[i] - self.total[i]
        self._ajouter(self.t + self.roule[de, vers], "rendre", vers)

    def _rendre(self, s):
        if self.stock[s] < self.places[s]:
            self.stock[s] += 1
            return
        libres = np.flatnonzero(self.stock < self.places)       # station pleine : la plus proche qui a une place
        s2 = libres[self.roule[s, libres].argmin()]
        self.detours += 1
        self._ajouter(self.t + self.roule[s, s2], "rendre", s2)

    def deplacer(self, de, vers, n, duree):
        n = int(min(n, self.stock[de], max(0, self.places[vers] - self.stock[vers])))
        if n:
            self.stock[de] -= n
            self._ajouter(self.t + duree, "livrer", vers, n)
        return n

    def _livrer(self, s, n):
        for _ in range(n):
            self._rendre(s)

    def bilan(self):
        total = self.servis + self.refus
        return {"demandes": total, "servis": self.servis, "refus": self.refus,
                "part_servie": self.servis / max(total, 1), "km_voiture_evites": self.km_voiture,
                "detours": self.detours, "trajets_par_vehicule": self.servis / self.p.flotte}


def stock_du_matin(zone, p, stations, graines):
    """Répartition de nuit : proportionnelle aux demandes du matin observées sur des jours passés."""
    d = np.zeros(len(stations))
    for g in graines:
        _, (a, *_), _, veut = zone.demande(p, stations, g)
        d += np.bincount(a[veut], minlength=len(stations))
    stock, reste = np.zeros(len(stations), int), min(p.flotte, p.places * len(stations))
    for _ in range(reste):                                      # un par un, où le besoin par véhicule est le plus fort
        stock[np.where(stock < p.places, (d + 1e-6) / (stock + 1), -1).argmax()] += 1
    return stock


def simuler(zone, p, stations, graine, stock=None):
    return Journee(zone, p, stations, graine, stock).avancer(26 * 60)
