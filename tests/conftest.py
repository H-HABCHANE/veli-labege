import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def zone(tmp_path_factory):
    """Petite ville fictive : 30 carreaux habités, 6 lieux d'emploi, 5 stations."""
    from reseau import marche
    rng = np.random.default_rng(1)
    dom, trav, sta = rng.uniform(0, 6000, (30, 2)), rng.uniform(0, 3000, (6, 2)), rng.uniform(0, 4000, (5, 2))

    def temps(a, b, km_h):
        return np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)) * 1.3 / (km_h / 3.6)
    t = {"dom": dom, "trav": trav, "sta": sta, "actifs": np.ones(30) * 40, "effectif": np.arange(1.0, 7),
         "commune": np.arange(30) % 2, "pole": np.arange(6) % 2, "flux": np.array([[300.0, 200], [250, 150]]),
         "voiture": temps(dom, trav, 35), "velo": temps(dom, trav, 15), "pied": marche(dom, trav),
         "tc": temps(dom, trav, 12), "tc_sta": temps(dom, sta, 12), "pied_sta": marche(dom, sta),
         "sta_trav": marche(sta, trav), "veli": temps(sta, sta, 28), "veli_m916": temps(sta, sta, 30)}
    f = tmp_path_factory.mktemp("t") / "tables.npz"
    np.savez(f, **t)
    from simulation import Zone
    return Zone(f)


@pytest.fixture
def params(zone):
    from simulation import Parametres
    p = Parametres(flotte=20, places=6, marche_max=20, attrait_veli=1.5)
    zone.calibrer(p)
    return p
