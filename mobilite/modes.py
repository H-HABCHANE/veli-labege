"""Reconnaître le mode de transport d'une fenêtre GPS (Spark ML), et ce que valent les parts modales obtenues.

    python mobilite/modes.py      # après gps.py, écrit reports/mobilite/modes.json

Les personnes testées ne sont jamais dans l'entraînement. Réglages fixés avant la mesure, aucun réglage sur le test.
"""

import json

import numpy as np
from commun import BRUT, RAPPORTS, session
from gps import MESURES, MODES, VOISINES
from pyspark.ml.classification import DecisionTreeClassifier, RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import functions as F

NOMS = sorted(set(MODES.values()))
PLIS = 5


def plis(volumes: dict[str, int]) -> dict[str, int]:
    """Répartit les personnes en groupes de taille proche : la plus grosse d'abord, dans le groupe le moins rempli."""
    charge, choix = [0] * PLIS, {}
    for p, n in sorted(volumes.items(), key=lambda x: (-x[1], x[0])):
        k = charge.index(min(charge))
        choix[p], charge[k] = k, charge[k] + n
    return choix


def scores(vrai: np.ndarray, predit: np.ndarray) -> dict:
    f1 = {}
    for i, nom in enumerate(NOMS):
        vp = ((vrai == i) & (predit == i)).sum()
        f1[nom] = float(2 * vp / max(1, (vrai == i).sum() + (predit == i).sum()))
    return {"exactitude": float((vrai == predit).mean()), "f1_moyen": float(np.mean(list(f1.values()))), "f1": f1}


def intervalle(personne, vrai, predit, cle: str, tirages: int = 1000) -> list[float]:
    """Intervalle à 95 % en retirant au sort des personnes entières : leurs fenêtres se ressemblent."""
    rng, qui = np.random.default_rng(0), [np.flatnonzero(personne == p) for p in np.unique(personne)]
    v = []
    for _ in range(tirages):
        i = np.concatenate([qui[k] for k in rng.integers(len(qui), size=len(qui))])
        v.append(scores(vrai[i], predit[i])[cle])
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def parts(mode: np.ndarray, poids: np.ndarray) -> dict:
    return {nom: float(poids[mode == i].sum() / poids.sum()) for i, nom in enumerate(NOMS)}


def main() -> None:
    spark = session()
    d = spark.read.parquet(str(BRUT / "gps/fenetres.parquet")).where(F.col("mode").isin(NOMS))
    groupe = plis({r["personne"]: r["count"] for r in d.groupBy("personne").count().collect()})
    table = spark.createDataFrame(list(groupe.items()), "personne string, pli int")
    numero = F.create_map(*[F.lit(x) for i, n in enumerate(NOMS) for x in (n, float(i))])
    d = d.join(F.broadcast(table), "personne").withColumn("label", numero[F.col("mode")])
    d = VectorAssembler(inputCols=MESURES + VOISINES, outputCol="mesures").transform(d)
    d = VectorAssembler(inputCols=["v_med"], outputCol="vitesse").transform(d)
    d = d.withColumn("hasard", F.pmod(F.xxhash64("personne", "trajet", "n"), F.lit(PLIS))).cache()

    foret = RandomForestClassifier(
        featuresCol="mesures",
        numTrees=100,
        maxDepth=12,
        seed=0,
        probabilityCol="p_foret",
        rawPredictionCol="r_foret",
        predictionCol="foret",
    )
    seuils = DecisionTreeClassifier(
        featuresCol="vitesse",
        maxDepth=3,
        seed=0,
        probabilityCol="p_seuils",
        rawPredictionCol="r_seuils",
        predictionCol="seuils",
    )
    res = {}
    for colonne in ("pli", "hasard"):
        lignes = []
        for k in range(PLIS):
            appr, test = d.where(F.col(colonne) != k), d.where(F.col(colonne) == k)
            test = foret.fit(appr).transform(test)
            if colonne == "pli":
                test = seuils.fit(appr).transform(test)
            else:
                test = test.withColumn("seuils", F.lit(0.0))
            lignes += test.select("personne", "label", "foret", "seuils", "distance").collect()
        personne = np.array([x[0] for x in lignes])
        vrai, fo, se, dist = (np.array([x[i] for x in lignes]) for i in range(1, 5))
        if colonne == "hasard":
            res["foret_decoupage_au_hasard"] = scores(vrai, fo)
            continue
        for nom, pred in (("foret", fo), ("seuils_de_vitesse", se)):
            res[nom] = scores(vrai, pred) | {
                f"{c}_ic95": intervalle(personne, vrai, pred, c) for c in ("exactitude", "f1_moyen")
            }
        res["confusion"] = [[int(((vrai == i) & (fo == j)).sum()) for j in range(len(NOMS))] for i in range(len(NOMS))]
        res["parts_distance"] = {"reel": parts(vrai, dist), "estime": parts(fo, dist)}
        res["fenetres"], res["personnes"], res["modes"] = len(vrai), len(np.unique(personne)), NOMS
    (RAPPORTS / "modes.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
