"""Voyages entre territoires espagnols en octobre 2024, d'après les téléphones (PySpark).

python mobilite/volumes.py    # lit data/brut/espagne/*.csv.gz, écrit data/mobilite/voyages.csv
"""

import time

from commun import BRUT, RACINE, session
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

SORTIE = RACINE / "data/mobilite"
SCHEMA = (
    "fecha int, periodo int, origen string, destino string, distancia string, actividad_origen string, "
    "actividad_destino string, estudio_origen_posible string, estudio_destino_posible string, residencia string, "
    "renta string, edad string, sexo string, viajes double, viajes_km double"
)


def agreger(flux: DataFrame, zones: DataFrame) -> DataFrame:
    """Voyages par jour et par paire de territoires, deux sens réunis."""
    o = zones.select(F.col("zone").alias("origen"), F.col("territoire").alias("o"))
    d = zones.select(F.col("zone").alias("destino"), F.col("territoire").alias("d"))
    return (
        flux.join(F.broadcast(o), "origen")
        .join(F.broadcast(d), "destino")
        .where("o <> d")
        .groupBy("fecha", F.least("o", "d").alias("a"), F.greatest("o", "d").alias("b"))
        .agg(F.sum("viajes").alias("voyages"))
    )


def main() -> None:
    debut, spark = time.time(), session()
    flux = spark.read.csv(str(BRUT / "espagne/*_Viajes_GAU.csv.gz"), sep="|", header=True, schema=SCHEMA)
    zones = spark.read.csv(str(SORTIE / "zones.csv"), header=True)
    # Une seule lecture des fichiers : somme par couple de zones, gardée sur disque, puis passage aux territoires
    couples = flux.groupBy("fecha", "origen", "destino").agg(F.sum("viajes").alias("viajes"), F.count("*").alias("n"))
    couples.write.mode("overwrite").parquet(str(BRUT / "espagne/couples.parquet"))
    couples = spark.read.parquet(str(BRUT / "espagne/couples.parquet"))
    n = couples.agg(F.sum("n")).first()[0]
    jours = agreger(couples, zones).toPandas()
    espagnoles = ~F.col("origen").rlike("^(FR|PT|externo)")
    absents = couples.where(espagnoles).join(F.broadcast(zones), couples.origen == zones.zone, "left_anti")
    perdu = (absents.agg(F.sum("viajes")).first()[0] or 0) / couples.agg(F.sum("viajes")).first()[0]
    v = jours.groupby(["a", "b"]).agg(voyages=("voyages", "sum"), jours=("fecha", "nunique")).round(1).reset_index()
    v.to_csv(SORTIE / "voyages.csv", index=False)
    print(
        f"{n:,} lignes, {jours.fecha.nunique()} jours, {len(v)} paires, {v.voyages.sum():,.0f} voyages, "
        f"{100 * perdu:.3f} % des voyages sans territoire, "
        f"{time.time() - debut:.0f} s"
    )


if __name__ == "__main__":
    main()
