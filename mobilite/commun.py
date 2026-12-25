"""Session Spark et distances."""

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

RACINE = Path(__file__).resolve().parent.parent
BRUT = RACINE / "data/brut"
RAPPORTS = RACINE / "reports/mobilite"


def session(coeurs: int = 4) -> SparkSession:
    s = (
        SparkSession.builder.master(f"local[{coeurs}]")
        .appName("mobilite")
        .config("spark.driver.memory", "4g")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", str(4 * coeurs))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    s.sparkContext.setLogLevel("ERROR")
    return s


def metres(lat1, lon1, lat2, lon2):
    """Distance à vol d'oiseau entre deux colonnes de points (haversine)."""
    a = (
        F.sin(F.radians(lat2 - lat1) / 2) ** 2
        + F.cos(F.radians(lat1)) * F.cos(F.radians(lat2)) * F.sin(F.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * 6_371_000 * F.asin(F.least(F.lit(1.0), F.sqrt(a)))
