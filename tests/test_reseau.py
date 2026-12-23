import zipfile

import numpy as np
import pytest

from reseau import CHANGEMENT, LAT0, LON0, Couche, Transports, marche, xy

NOEUDS = {1: (43.55, 1.480), 2: (43.55, 1.490), 3: (43.55, 1.500), 4: (43.56, 1.490)}


def voie(noeuds, **tags):
    return {"nodes": noeuds, "tags": tags}


def points(*n):
    return xy([NOEUDS[i][0] for i in n], [NOEUDS[i][1] for i in n])


def test_projection():
    p = xy([LAT0, LAT0 + 0.01], [LON0, LON0])
    assert p[0] == pytest.approx([0, 0]) and p[1, 1] == pytest.approx(1105.74)


def test_temps_et_sens_unique():
    # 1 -> 2 en sens unique ; retour possible seulement par 4
    v = [voie([1, 2], highway="residential", oneway="yes"), voie([2, 4], highway="residential"),
         voie([4, 1], highway="residential")]
    m = Couche(v, {k: NOEUDS[k] for k in (1, 2, 4)}, "voiture").matrice(points(1, 2), points(1, 2))
    direct = np.hypot(*(points(2) - points(1))[0]) / (25 / 3.6)
    assert m[0, 1] == pytest.approx(direct, rel=1e-3)
    assert m[1, 0] > 1.5 * direct


def test_veli_interdit_sur_voie_express_et_piste():
    v = [voie([1, 2], highway="trunk", ref="M 916"), voie([1, 4], highway="residential"),
         voie([4, 2], highway="residential"), voie([1, 2], highway="cycleway")]
    n = {k: NOEUDS[k] for k in (1, 2, 4)}
    t = {m: Couche(v, n, m).matrice(points(1), points(2))[0, 0] for m in ("voiture", "velo", "veli", "veli_m916")}
    long = np.hypot(*(points(4) - points(1))[0]) + np.hypot(*(points(4) - points(2))[0])
    assert t["veli"] == pytest.approx(long / (25 / 3.6), rel=1e-3)      # détour par 4
    assert t["veli_m916"] < t["veli"]
    assert t["velo"] == pytest.approx(np.hypot(*(points(2) - points(1))[0]) / (15 / 3.6), rel=1e-3)


def test_on_n_entre_pas_sur_une_voie_rapide_en_pleine_voie():
    n = {1: NOEUDS[1], 5: (43.5502, 1.490), 3: NOEUDS[3], 4: NOEUDS[4]}
    v = [voie([1, 5, 3], highway="trunk", ref="M 916"), voie([1, 4, 3], highway="residential")]
    c = Couche(v, n, "veli_m916")
    assert 1 not in c.accrocher(xy([43.5505], [1.490]))[0] and len(c.utiles) == 3


def test_autoroute_reservee_aux_voitures():
    v = [voie([1, 2], highway="motorway"), voie([2, 1], highway="motorway"), voie([2, 3], highway="residential")]
    n = {k: NOEUDS[k] for k in (1, 2, 3)}
    assert Couche(v, n, "veli_m916").temps[0].nnz == 0 and Couche(v, n, "voiture").temps[0].nnz == 1


@pytest.fixture
def gtfs(tmp_path):
    """Ligne A -> B (8:00-8:10 et 8:30-8:40), puis ligne B -> C (8:12-8:20). Un service un autre jour."""
    f = tmp_path / "g.zip"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("calendar_dates.txt", "service_id,date,exception_type\nS,20270112,1\nX,20270113,1\n")
        z.writestr("trips.txt", "trip_id,service_id,route_id\nt1,S,1\nt2,S,1\nt3,S,2\nt4,X,2\n")
        z.writestr("stops.txt", "stop_id,stop_name,stop_lat,stop_lon\nA,A,43.55,1.40\nB,B,43.55,1.45\nC,C,43.55,1.50\n")
        z.writestr("stop_times.txt", "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                   "t1,08:00:00,08:00:00,A,1\nt1,08:10:00,08:10:00,B,2\nt2,08:30:00,08:30:00,A,1\n"
                   "t2,08:40:00,08:40:00,B,2\nt3,08:12:00,08:12:00,B,1\nt3,08:20:00,08:20:00,C,2\n"
                   "t4,08:42:00,08:42:00,B,1\nt4,08:45:00,08:45:00,C,2\n")
    return Transports(f, "20270112")


def test_depart_au_plus_tard(gtfs):
    h = 3600
    s = gtfs.depart_au_plus_tard(gtfs.pos[[1, 2]], [8.25 * h, 9 * h])
    a = list(gtfs.noms).index("A")
    assert s[a, 0, 0] == 8 * h - CHANGEMENT             # vers B avant 8 h 15 : départ de 8 h 00
    assert s[a, 0, 1] == 8.5 * h - CHANGEMENT           # vers B avant 9 h 00 : départ de 8 h 30
    assert s[a, 1, 0] == -np.inf                        # C impossible avant 8 h 15
    assert s[a, 1, 1] == 8 * h - CHANGEMENT             # correspondance à B ; le service du 13 est ignoré


def test_temps_porte_a_porte(gtfs):
    t = gtfs.temps(gtfs.pos[[0]], gtfs.pos[[1, 2]], [9 * 3600])
    assert t[0] == pytest.approx([31 * 60, 61 * 60])


def test_marche():
    assert marche(np.zeros((1, 2)), np.array([[0.0, 800]]))[0, 0] == pytest.approx(800 * 1.3 / (4.8 / 3.6))
