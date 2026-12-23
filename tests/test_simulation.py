import numpy as np
import pytest

from exploitant import CHARGE, Exploitation, entrainer, journee, politique_dqn, regle, rien
from optimiser import couverture, echanger, espacees, glouton, score
from simulation import Journee, simuler, stock_du_matin

TOUTES = [0, 1, 2, 3, 4]


def test_calibration_retrouve_les_parts(zone, params):
    dom, trav, *_ = zone.population(params, np.random.default_rng(12345))
    _, u, _ = zone.utilites(params, dom, trav)
    e = np.exp(u + params.constantes)
    assert (e / e.sum(1, keepdims=True)).mean(0) == pytest.approx(params.parts, abs=1e-3)


def test_population_suit_les_flux(zone, params):
    n = np.zeros((2, 2))
    for g in range(20):
        dom, trav, *_ = zone.population(params, np.random.default_rng(g))
        np.add.at(n, (zone.t["commune"][dom], zone.t["pole"][trav]), 1 / 20)
    assert n == pytest.approx(zone.t["flux"] * params.presence, rel=0.05)


def test_trajet_veli_par_force_brute(zone, params):
    t, m = zone.t, 60
    a, b, total, *_ = zone.trajets_veli(params, TOUTES, np.array([3, 7]), np.array([2, 5]))
    for k, (d, w) in enumerate([(3, 2), (7, 5)]):
        essais = []
        for i in TOUTES:
            for j in TOUTES:
                pied, fin = t["pied_sta"][d, i] / m, t["sta_trav"][j, w] / m
                acces = min(pied if pied <= params.marche_max else np.inf, t["tc_sta"][d, i] / m)
                if i != j and fin <= params.marche_max:
                    essais.append(acces + t["veli"][i, j] / m + params.prise_veli + fin)
        assert total[k] == pytest.approx(min(essais)) if essais else np.isinf(total[k])


@pytest.mark.parametrize("graine", range(5))
def test_conservation_des_vehicules(zone, params, graine):
    j = Journee(zone, params, TOUTES, graine)
    for h in range(6, 24):
        j.avancer(h * 60)
        en_route = sum(1 if n == "rendre" else i[1] if n == "livrer" else 0 for _, _, n, i in j.file)
        assert j.stock.sum() + en_route == params.flotte
        assert (j.stock >= 0).all() and (j.stock <= params.places).all()
    b = j.avancer(26 * 60).bilan()
    assert b["servis"] + b["refus"] == b["demandes"] == j.demandes[:, 0].sum() and b["servis"] > 0
    assert j.stock.sum() == params.flotte


def test_sans_vehicule_tout_est_refuse(zone, params):
    b = simuler(zone, params, TOUTES, 0, np.zeros(5)).bilan()
    assert b["servis"] == 0 and b["refus"] > 0


def test_reproductible_et_sans_effet_de_cache(zone, params):
    a = simuler(zone, params, TOUTES, 3).bilan()
    simuler(zone, params, [0, 1, 2, 3], 3)
    zone.cache.clear()
    assert simuler(zone, params, TOUTES, 3).bilan() == a


@pytest.mark.parametrize("graine", range(4))
def test_filtre_des_clients_ne_change_rien(zone, params, graine):
    a = [simuler(zone, params, s, graine).bilan() for s in (TOUTES, [0, 2, 3, 4])]
    zone.cache.clear()
    zone.filtrer = False
    try:
        assert a == [simuler(zone, params, s, graine).bilan() for s in (TOUTES, [0, 2, 3, 4])]
    finally:
        zone.filtrer = True
        zone.cache.clear()


def test_stock_du_matin(zone, params):
    s = stock_du_matin(zone, params, TOUTES, range(2))
    assert s.sum() == params.flotte and s.max() <= params.places


def test_glouton_au_moins_aussi_bon_que_les_paires_voisines(zone, params):
    valeur, c = echanger(zone, params, glouton(zone, params, k=3))
    assert valeur >= score(zone, params, couverture(zone, params, 3))
    assert len(set(c)) == 3
    s = score(zone, params, c)
    for r in range(3):
        for i in set(TOUTES) - set(c):
            assert score(zone, params, [*c[:r], i, *c[r + 1:]]) <= s


def test_espacees():
    pos = np.array([[0, 0], [100, 0], [1000, 0], [2000, 0]])
    assert espacees([0, 1, 2, 3], pos, 3) == [0, 2, 3]


@pytest.fixture
def env(zone, params):
    return Exploitation(zone, params, TOUTES, stock_du_matin(zone, params, TOUTES, range(2)))


def test_ne_rien_faire_egale_la_simulation(zone, params, env):
    b = journee(env, rien, 11)
    assert b.pop("rotations") == 0 and b == simuler(zone, params, TOUTES, 11, env.stock0).bilan()


def test_rotation_valide(env):
    env.reset(1)
    m = env.permises()
    a = int(np.flatnonzero(m)[1])
    de, _ = env.actions[a]
    avant = env.j.stock[de]
    assert env.j.deplacer(*env.actions[a], CHARGE, 10) <= CHARGE
    assert env.j.stock[de] >= avant - CHARGE


def test_exploitant_ne_cree_pas_de_vehicule(env):
    journee(env, regle, 2)
    assert env.j.stock.sum() == env.p.flotte


def test_dqn_apprend_sans_erreur(env):
    q = entrainer(env, 100)
    assert journee(env, politique_dqn(q), 4)["servis"] >= 0
