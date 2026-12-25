import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mobilite"))
pytest.importorskip("pyspark")
import commun  # noqa: E402
import gps  # noqa: E402
import marche  # noqa: E402
import modes  # noqa: E402
import volumes  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = commun.session(2)
    yield s
    s.stop()


@pytest.fixture(scope="module")
def dossier(tmp_path_factory):
    """Une personne marche 12 min (1,4 m/s), s'arrête 30 min, puis roule 12 min (14 m/s)."""
    d = tmp_path_factory.mktemp("geolife") / "007"
    (d / "Trajectory").mkdir(parents=True)
    lignes, lat = ["en-tête"] * 6, 40.0

    def ligne(s, lat):
        return f"{lat:.6f},116.0,0,100,39745.1,2008-10-24,{4 + s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"

    for s in range(0, 720, 5):
        lat += 7 / 111_195
        lignes.append(ligne(s, lat))
    lignes.append(ligne(722, 48.0))  # saut impossible
    lignes.append(lignes[-2])  # doublon
    for s in range(2520, 3240, 5):
        lat += 70 / 111_195
        lignes.append(ligne(s, lat))
    (d / "Trajectory/a.plt").write_text("\r\n".join(lignes) + "\r\n")
    (d / "labels.txt").write_text(
        "Start Time\tEnd Time\tTransportation Mode\n"
        "2008/10/24 04:00:00\t2008/10/24 04:13:00\twalk\n"
        "2008/10/24 04:41:00\t2008/10/24 04:55:00\ttaxi\n"
    )
    return str(d.parent)


def test_nettoyage_et_decoupage(spark, dossier):
    bruts = gps.lire_points(spark, dossier)
    assert bruts.count() == 144 + 1 + 1 + 144
    p = gps.nettoyer(bruts).toPandas()
    assert len(p) == 288 and p.trajet.nunique() == 2 and p.lat.max() < 41
    assert p[p.trajet == 1].v.median() == pytest.approx(1.4, rel=0.03)


def test_fenetres_et_etiquettes(spark, dossier):
    p = gps.nettoyer(gps.lire_points(spark, dossier))
    f = gps.fenetres(gps.etiqueter(p, gps.lire_etiquettes(spark, dossier))).orderBy("trajet", "n").toPandas()
    assert list(f["mode"]) == ["marche"] * 3 + ["voiture"] * 3
    assert f.v_med.iloc[-1] == pytest.approx(14, rel=0.03)
    assert f.droiture.min() > 0.95 and f.arret.max() == 0  # la fenêtre compte aussi le pas venu de la précédente
    assert f.v_med_avant.iloc[0] == -1 and f.v_med_avant.iloc[3] == -1  # jamais de voisine prise dans un autre trajet


def test_une_personne_reste_dans_un_seul_groupe():
    g = modes.plis({f"{i:03d}": n for i, n in enumerate([100, 40, 30, 30, 20, 20, 10, 5])})
    assert len(g) == 8 and set(g.values()) == set(range(modes.PLIS))


def test_scores():
    v = np.array([0, 0, 1, 1])
    s = modes.scores(v, np.array([0, 1, 1, 1]))
    assert s["exactitude"] == 0.75 and s["f1"][modes.NOMS[1]] == pytest.approx(0.8)
    assert modes.parts(v, np.array([1.0, 1, 1, 3]))[modes.NOMS[1]] == pytest.approx(4 / 6)


def test_volumes_deux_sens_reunis(spark):
    flux = spark.createDataFrame(
        [(1, "x", "y", 5.0), (1, "y", "x", 3.0), (1, "x", "x2", 9.0), (1, "x", "externe", 4.0)],
        "fecha int, origen string, destino string, viajes double",
    )
    zones = spark.createDataFrame([("x", "B"), ("x2", "B"), ("y", "A")], "zone string, territoire string")
    r = volumes.agreger(flux, zones).collect()
    assert [(x.a, x.b, x.voyages) for x in r] == [("A", "B", 8.0)]


def test_logit_retrouve_ses_coefficients():
    x = np.linspace(-2, 4, 20)
    assert marche.ajuster(x, marche.prevoir([-3, 0.8], x)) == pytest.approx([-3, 0.8], abs=0.01)
    assert marche.erreur([10, 10, 10], [20, 10, 5]) == pytest.approx(2)


def test_correction_des_voyages_en_avion_mal_vus():
    # 100 passagers dont 60 vus, et 300 voyages par le sol : le téléphone annonce 360 voyages
    part = marche.part_corrigee(360, 100, 0.6)
    assert part == pytest.approx(0.25)
    assert marche.passagers_estimes(part, 360, 0.6) == pytest.approx(100)
    assert marche.part_corrigee(50, 100, 0.6) == 1  # jamais de voyages au sol négatifs


def test_les_noms_accentues_sont_lus():
    """Malaga et ses 4,7 millions de voisins avaient disparu des premiers calculs."""
    import pandas as pd

    z = pd.read_csv(commun.RACINE / "data/mobilite/zones.csv", dtype=str).set_index("zone").territoire
    assert z["GAU Málaga"] == "29" and z["GAU A Coruña"] == "15" and z["GAU Donostia/San Sebastián"] == "20"
