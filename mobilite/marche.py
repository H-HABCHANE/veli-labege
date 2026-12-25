"""Part de l'avion entre villes, et liaisons où un avion régional ferait gagner du temps.

python mobilite/marche.py     # lit data/mobilite, écrit reports/mobilite/{marche.json,candidates.csv,carte.html}
"""

import json

import numpy as np
import pandas as pd
from commun import RACINE, RAPPORTS
from scipy.optimize import minimize

DONNEES = RACINE / "data/mobilite"
JOURS = 31
# Hypothèses, pas des mesures : 2 h 30 pour l'accès, les contrôles et la sortie ; 45 min de plus pour le train
FIXE_AVION_H, FIXE_TRAIN_H = 2.5, 0.75
KMH_JET, KMH_REGIONAL = 700, 450
ROUTE_MIN_KM = 200  # à vol d'oiseau : en dessous, l'avion n'a pas d'intérêt
SIEGES, REMPLISSAGE = 72, 0.75  # un aller-retour quotidien d'ATR 72
GAIN_MIN_H = 1.0  # en dessous, un voyageur ne change pas ses habitudes
GARDE = ["liaison", "a", "b", "vol_oiseau_km", "voyages", "route_h", "train_h", "trains_jour", "gain_h", "avion_mois"]
GARDE += ["vols_jour"]
UN_VOL = 2 * SIEGES * REMPLISSAGE * JOURS


def charger() -> tuple[pd.DataFrame, pd.DataFrame]:
    t = pd.read_csv(DONNEES / "territoires.csv", dtype={"territoire": str}).set_index("territoire")
    p = pd.read_csv(DONNEES / "liaisons.csv", dtype={"a": str, "b": str})
    v = pd.read_csv(DONNEES / "voyages.csv", dtype={"a": str, "b": str})
    p = p.merge(v[["a", "b", "voyages"]], "left", ["a", "b"]).fillna({"voyages": 0})
    p["liaison"] = p.a.map(t.nom) + " – " + p.b.map(t.nom)
    p["ile"] = p.a.map(t.ile) | p.b.map(t.ile)
    p["sol_h"] = np.fmin(p.route_h, p.train_h + FIXE_TRAIN_H)
    p["jet_h"] = FIXE_AVION_H + p.vol_oiseau_km / KMH_JET
    p["regional_h"] = FIXE_AVION_H + p.vol_oiseau_km / KMH_REGIONAL
    return p, t


def ajuster(gain: np.ndarray, part: np.ndarray) -> np.ndarray:
    """Logit agrégé (quasi-binomial) : part de l'avion selon les heures qu'il fait gagner. Accepte une part de 1."""

    def perte(c):
        u = c[0] + c[1] * gain
        return np.mean(np.logaddexp(0, u) - part * u)

    return minimize(perte, [-1.0, 0.5], method="BFGS").x


def prevoir(coef: np.ndarray, gain) -> np.ndarray:
    return 1 / (1 + np.exp(-(coef[0] + coef[1] * np.asarray(gain))))


def part_corrigee(voyages, passagers, vus: float):
    """Les téléphones ne voient qu'une fraction `vus` des voyages en avion, mais bien ceux par le sol."""
    sol = np.maximum(voyages - vus * passagers, 0)
    return passagers / (sol + passagers)


def passagers_estimes(part, voyages, vus: float):
    """Inverse de `part_corrigee` : passagers aériens à partir de la part et des voyages vus."""
    return part * voyages / (1 - part + vus * part)


def erreur(vrai, estime) -> float:
    """Facteur d'erreur médian : 1,5 veut dire « une fois sur deux, à moins de 1,5 fois la vraie valeur »."""
    return float(np.exp(np.median(np.abs(np.log(np.asarray(estime) / np.asarray(vrai))))))


def main() -> None:
    p, t = charger()
    res = {"voyages_plus_de_200_km": float(p[p.vol_oiseau_km > ROUTE_MIN_KM].voyages.sum())}
    # 1. Canaries – continent : ni route, ni ferry rapide. Voyages vus / passagers = ce que voient les téléphones
    can_a, can_b = p.a.str.startswith("GC"), p.b.str.startswith("GC")
    iles = p[(can_a ^ can_b) & p.passagers.notna()]
    vus = float(iles.voyages.sum() / iles.passagers.sum())
    rapport = iles.voyages / iles.passagers
    grandes = iles.passagers >= 10_000
    res["controle_canaries"] = {
        "liaisons": len(iles),
        "vus": vus,
        "quartiles_grandes_liaisons": rapport[grandes].quantile([0.25, 0.5, 0.75]).round(2).tolist(),
        "grandes_liaisons": int(grandes.sum()),
        "correlation_log": float(np.corrcoef(np.log(iles.voyages + 1), np.log(iles.passagers))[0, 1]),
    }
    # 2. Part de l'avion sur le continent, testée en retirant à chaque fois les deux territoires de la liaison
    c = p[~p.ile & p.passagers.notna() & (p.vol_oiseau_km > ROUTE_MIN_KM) & p.sol_h.notna()].copy()
    c["part"], c["gain"] = part_corrigee(c.voyages, c.passagers, vus), c.sol_h - c.jet_h
    modele, constante = np.empty(len(c)), np.empty(len(c))
    for i, (a, b) in enumerate(zip(c.a, c.b, strict=True)):
        r = c[~(c.a.isin([a, b]) | c.b.isin([a, b]))]
        coef = ajuster(r.gain.to_numpy(), r.part.to_numpy())
        modele[i] = passagers_estimes(prevoir(coef, c.gain.iloc[i]), c.voyages.iloc[i], vus)
        constante[i] = passagers_estimes(r.part.median(), c.voyages.iloc[i], vus)
    coef = ajuster(c.gain.to_numpy(), c.part.to_numpy())
    res["part_avion"] = {
        "liaisons": len(c),
        "plus_de_passagers_que_de_voyages_vus": int((c.passagers > c.voyages).sum()),
        "sans_voyage_au_sol_apres_correction": int((c.part >= 1).sum()),
        "coefficients": coef.tolist(),
        "facteur_erreur": erreur(c.passagers, modele),
        "facteur_erreur_part_constante": erreur(c.passagers, constante),
        "a_moins_d_un_facteur_2": float((np.abs(np.log(modele / c.passagers)) < np.log(2)).mean()),
        "a_moins_d_un_facteur_2_part_constante": float((np.abs(np.log(constante / c.passagers)) < np.log(2)).mean()),
        "part_totale": float(c.passagers.sum() / (c.passagers / c.part).sum()),
    }
    # 3. Liaisons sans vol relevé par Eurostat entre deux villes suivies : gain de temps et volume attendu
    n = p[~p.ile & p.passagers.isna() & (p.vol_oiseau_km > ROUTE_MIN_KM) & p.sol_h.notna() & p.aeroports].copy()
    n["gain_h"] = (n.sol_h - n.regional_h).round(2)
    n["avion_mois"] = passagers_estimes(prevoir(coef, n.gain_h), n.voyages, vus).round()
    n["vols_jour"] = (n.avion_mois / UN_VOL).round(2)
    n = n[n.gain_h >= GAIN_MIN_H].sort_values("avion_mois", ascending=False)
    n[GARDE].to_csv(RAPPORTS / "candidates.csv", index=False)
    res["candidates"] = {"liaisons": len(n), "un_aller_retour_par_jour": int((n.vols_jour >= 1).sum())}
    (RAPPORTS / "marche.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(n[GARDE].head(12).to_string())


if __name__ == "__main__":
    main()
