"""Des traces GPS brutes aux fenêtres de 5 minutes prêtes à classer (PySpark).

    python mobilite/gps.py        # lit data/brut/gps/geolife, écrit data/brut/gps/fenetres.parquet

Une personne ne dit jamais quand elle change de mode : les traces sont coupées en fenêtres fixes, sans utiliser les
étiquettes. Celles-ci servent seulement à entraîner et à vérifier.
"""

import json

from commun import BRUT, RAPPORTS, metres, session
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

COUPURE_S = 20 * 60  # silence qui sépare deux déplacements
FENETRE_S = 5 * 60
VITESSE_MAX = 100.0  # m/s : au-delà, point GPS aberrant (les vols sont exclus de l'étude)
MODES = {
    "walk": "marche",
    "bike": "vélo",
    "bus": "bus",
    "car": "voiture",
    "taxi": "voiture",
    "train": "rail",
    "subway": "rail",
}
MESURES = ["v_med", "v_p85", "v_max", "v_std", "arret", "accel", "virage", "droiture"]
VOISINES = [f"{c}_{q}" for q in ("avant", "apres") for c in ("v_med", "v_p85", "arret")]


def lire_points(spark, dossier: str) -> DataFrame:
    lignes = (
        spark.read.text(f"{dossier}/*/Trajectory/*.plt")
        .withColumn("personne", F.regexp_extract(F.input_file_name(), r"/(\d{3})/Trajectory/", 1))
        .coalesce(64)
    )  # 18 670 petits fichiers : sans cela, 10 000 tâches
    c = F.split("value", ",")
    return lignes.where(F.size(c) == 7).select(  # les 6 lignes d'en-tête n'ont pas 7 champs
        "personne",
        F.try_to_timestamp(F.concat_ws(" ", c[5], c[6]), F.lit("yyyy-MM-dd HH:mm:ss")).alias("t"),
        c[0].cast("double").alias("lat"),
        c[1].cast("double").alias("lon"),
    )


def lire_etiquettes(spark, dossier: str) -> DataFrame:
    c = F.split("value", "\t")
    noms = F.create_map(*[F.lit(x) for paire in MODES.items() for x in paire])
    h = F.lit("yyyy/MM/dd HH:mm:ss")
    return (
        spark.read.text(f"{dossier}/*/labels.txt")
        .withColumn("personne", F.regexp_extract(F.input_file_name(), r"/(\d{3})/labels", 1))
        .select(
            "personne",
            F.try_to_timestamp(c[0], h).alias("debut"),
            F.try_to_timestamp(c[1], h).alias("fin"),
            F.coalesce(noms[F.trim(c[2])], F.lit("autre")).alias("mode"),
        )
        .where("debut < fin")
    )


def nettoyer(points: DataFrame) -> DataFrame:
    """Retire doublons et positions impossibles, puis numérote les déplacements de chaque personne."""
    w = Window.partitionBy("personne").orderBy("t")
    p = points.where(
        "t is not null and abs(lat) <= 90 and abs(lon) <= 180 and not (lat = 0 and lon = 0)"
    ).dropDuplicates(["personne", "t"])
    for _ in range(2):  # un point aberrant fausse la vitesse à l'aller et au retour : la seconde passe nettoie le reste
        p = (
            p.withColumn("dt", F.unix_timestamp("t") - F.unix_timestamp(F.lag("t").over(w)))
            .withColumn("d", metres(F.lag("lat").over(w), F.lag("lon").over(w), F.col("lat"), F.col("lon")))
            .where(f"dt is null or dt > {COUPURE_S} or d / dt <= {VITESSE_MAX}")
        )
    neuf = F.when(F.col("dt").isNull() | (F.col("dt") > COUPURE_S), 1).otherwise(0)
    return (
        p.withColumn("trajet", F.sum(neuf).over(w))
        .withColumn("d", F.when(neuf == 0, F.col("d")))
        .withColumn("dt", F.when(neuf == 0, F.col("dt")))
        .withColumn("v", F.col("d") / F.col("dt"))
    )


def etiqueter(points: DataFrame, etiquettes: DataFrame) -> DataFrame:
    e = etiquettes.select(F.col("personne").alias("p2"), "debut", "fin", "mode")
    return (
        points.join(
            F.broadcast(e),
            (F.col("personne") == F.col("p2")) & F.col("t").between(F.col("debut"), F.col("fin")),
            "left",
        )
        .drop("p2", "debut", "fin")
        .dropDuplicates(["personne", "t"])
    )


def fenetres(points: DataFrame) -> DataFrame:
    """Une ligne par fenêtre : vitesse, arrêts, accélérations, virages, et vitesse des fenêtres voisines."""
    cle = ["personne", "trajet"]
    w = Window.partitionBy(*cle).orderBy("t")
    cap = F.atan2(
        F.radians(F.col("lon") - F.lag("lon").over(w)) * F.cos(F.radians("lat")),
        F.radians(F.col("lat") - F.lag("lat").over(w)),
    )
    p = (
        points.withColumn("cap", F.when(F.col("d") > 3, cap))
        .withColumn("a", F.abs(F.col("v") - F.lag("v").over(w)) / F.greatest(F.col("dt"), F.lit(1)))
        .withColumn("tour", F.abs(F.col("cap") - F.lag("cap").over(w)))
        .withColumn("tour", F.least(F.col("tour"), F.lit(6.283185307) - F.col("tour")))
        .withColumn(
            "n",
            F.floor((F.unix_timestamp("t") - F.min(F.unix_timestamp("t")).over(Window.partitionBy(*cle))) / FENETRE_S),
        )
    )
    f = (
        p.groupBy(*cle, "n")
        .agg(
            F.count("v").alias("points"),
            F.sum("dt").alias("duree"),
            F.sum("d").alias("distance"),
            F.percentile_approx("v", 0.5).alias("v_med"),
            F.percentile_approx("v", 0.85).alias("v_p85"),
            F.percentile_approx("v", 0.95).alias("v_max"),
            F.stddev("v").alias("v_std"),
            F.avg((F.col("v") < 0.5).cast("int")).alias("arret"),
            F.avg("a").alias("accel"),
            F.avg("tour").alias("virage"),
            metres(F.min_by("lat", "t"), F.min_by("lon", "t"), F.max_by("lat", "t"), F.max_by("lon", "t")).alias(
                "direct"
            ),
            F.mode("mode").alias("mode"),
            F.count("mode").alias("etiquetes"),
            F.count("*").alias("total"),
            F.count_distinct("mode").alias("modes"),
        )
        .withColumn("droiture", F.least(F.lit(1.0), F.col("direct") / F.greatest(F.col("distance"), F.lit(1.0))))
    )
    v = Window.partitionBy(*cle).orderBy("n")
    for c in ("v_med", "v_p85", "arret"):
        f = f.withColumn(f"{c}_avant", F.lag(c).over(v)).withColumn(f"{c}_apres", F.lead(c).over(v))
    # Fenêtre utile : au moins 10 points et 2 minutes. Étiquette gardée si elle couvre 80 % des points, sans mélange.
    pur = (F.col("etiquetes") >= 0.8 * F.col("total")) & (F.col("modes") == 1)
    return (
        f.where("points >= 10 and duree >= 120")
        .withColumn("mode", F.when(pur, F.col("mode")))
        .na.fill(0.0, ["v_std", "accel", "virage"])
        .na.fill(-1.0, VOISINES)
        .select(*cle, "n", "points", "duree", "distance", *MESURES, *VOISINES, "mode")
    )


def main() -> None:
    spark = session()
    dossier = str(BRUT / "gps/geolife/*/Data")
    bruts = lire_points(spark, dossier)
    propres = nettoyer(bruts).cache()
    f = fenetres(etiqueter(propres, lire_etiquettes(spark, dossier)))
    f.write.mode("overwrite").parquet(str(BRUT / "gps/fenetres.parquet"))
    f = spark.read.parquet(str(BRUT / "gps/fenetres.parquet"))
    bilan = {
        "points_bruts": bruts.count(),
        "points_gardes": propres.count(),
        "personnes": propres.select("personne").distinct().count(),
        "trajets": propres.select("personne", "trajet").distinct().count(),
        "fenetres": f.count(),
        "etiquetees": {r["mode"]: r["count"] for r in f.where("mode is not null").groupBy("mode").count().collect()},
        "personnes_etiquetees": f.where("mode is not null").select("personne").distinct().count(),
    }
    RAPPORTS.mkdir(parents=True, exist_ok=True)
    (RAPPORTS / "gps.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(bilan, ensure_ascii=False))


if __name__ == "__main__":
    main()
