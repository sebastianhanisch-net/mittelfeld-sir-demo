"""Eingefrorene Zahlen (`mfs_vorgerechnet.json`): Aufbau, innere Stimmigkeit, und eine Stichprobe wird mit `tools/vorrechnen.py --check` neu gerechnet und verglichen.

Die Zahlen sind NICHT das Orakel der Demo (das sind die Tests in test_oracle_mittelfeld_sir.py); sie sind nur die Rechnung, die live zu lange dauert. Hier wird geprüft, dass sie
(1) vollständig sind, (2) aus demselben Code wie die Live-Rechnung stammen (neu gerechnete Zellen sind gleich), (3) zu den exakten Live-Werten bei kleinem N passen."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import mfs_constants as C
import mfs_vorgerechnet as V
from mfs_gleichung import endanteil
from mfs_kette import ausbruch_statistik, endgroesse_verteilung

WURZEL = Path(__file__).resolve().parent.parent


def _vorrechnen():
    pytest.importorskip("scipy")
    spec = importlib.util.spec_from_file_location("mfs_vorrechnen_werkzeug", WURZEL / "tools" / "vorrechnen.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mfs_vorrechnen_werkzeug"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_alle_zellen_des_rasters_sind_da():
    d = V.daten()
    for n in C.N_EINGEFROREN:
        for r0 in C.R0_OPTIONEN:
            for i0 in C.I0_OPTIONEN:
                z = V.exakt(n, r0, i0)
                assert z is not None and set(z["theta"]) == {str(t) for t in C.THETA_OPTIONEN}, (n, r0, i0)
                if r0 >= 1.5:
                    assert V.sim_endgroessen(n, r0, i0, 4000) is not None and len(V.sim_endgroessen(n, r0, i0, 4000)) == 4000
    assert set(d["leiter"]) == {"10000|2.0|1", "10000|2.0|5"} and set(d["hybrid"]) == {"10000|1.5|1", "10000|2.0|1", "10000|3.0|1"} and set(d["kurven"]) == {"10000|2.0|1", "10000|2.0|100"}
    for z in d["hybrid"].values():
        assert set(z["k"]) == {str(k) for k in C.K_OPTIONEN}
    for z in d["leiter"].values():
        assert set(z["tau"]) == {str(t) for t in C.TAU_OPTIONEN} == set(z["langevin"])
    assert {"i0_eins", "i0_wurzel", "r0_minus", "r0_plus", "steigung_mittel_i0_eins"} <= set(d["kritisch"])
    assert V.meta()["frozen_seed"] == 20261220


def test_nicht_definierte_ausbruchsgrenzen_sind_null_in_der_datei():
    """N = 3000, I0 = 100: 2 % von N sind 60 ≤ 100, also nicht definiert (null); 5 % sind 150 > 100, also definiert."""
    z = V.exakt(3000, 2.0, 100)["theta"]
    assert z["2"] is None and z["5"] is not None and z["30"] is not None
    assert V.exakt(3000, 2.0, 1)["theta"]["2"] is not None


def test_innere_stimmigkeit_der_exakten_zellen():
    for n in C.N_EINGEFROREN:
        for r0 in (1.1, 2.0):
            z = V.exakt(n, r0, 1)
            thetas = [z["theta"][str(t)] for t in C.THETA_OPTIONEN]
            assert all(0 < t[0] <= 1 for t in thetas)
            assert all(a[0] >= b[0] for a, b in zip(thetas, thetas[1:]))          # die Ausbruchswahrscheinlichkeit fällt mit θ
            assert all(a[1] <= b[1] + 1e-12 for a, b in zip(thetas, thetas[1:]))   # das bedingte Mittel steigt mit θ
            assert z["z"] == pytest.approx(endanteil(r0, 1 / n), abs=1e-11)  # in der Datei auf 12 Stellen gerundet
            assert 0 < z["mean_alle"] < z["z"] + 1e-9


def test_eingefrorene_exakte_zellen_passen_zur_live_rechnung_bei_kleinem_n():
    """Gegenprobe über die Ränder: dieselbe Rechnung bei N = 1000 live und die Skalierung (Fehler ∝ 1/N) zwischen N = 1000 live und 3000 eingefroren."""
    p = endgroesse_verteilung(1000, 2.0, 1)
    _, mean, _ = ausbruch_statistik(p, 1000, 0.10)
    f3000 = V.exakt(3000, 2.0, 1)["theta"]["10"]
    err1000 = mean / 1000 - endanteil(2.0, 1e-3)
    err3000 = f3000[1] - V.exakt(3000, 2.0, 1)["z"]
    assert math.log(abs(err1000 / err3000)) / math.log(3.0) == pytest.approx(1.0, abs=0.05)   # Steigung −1


def test_simulation_passt_zur_exakten_verteilung_der_eingefrorenen_zelle():
    n, r0, i0 = 3000, 2.0, 1
    f = V.sim_endgroessen(n, r0, i0, 4000)
    z = V.exakt(n, r0, i0)
    p_out = z["theta"]["10"][0]
    out = f[f >= 300]
    assert abs(out.size / 4000 - p_out) < 4 * math.sqrt(p_out * (1 - p_out) / 4000)
    se = out.std(ddof=1) / math.sqrt(out.size)
    assert abs(out.mean() / n - z["theta"]["10"][1]) < 4 * se / n


def test_stichprobe_neu_gerechnet_ist_gleich_der_datei():
    v = _vorrechnen()
    fehler = v.pruefe(False)
    assert not fehler, fehler[:5]


def test_dp_mit_lfilter_gleich_der_python_schleife():
    v = _vorrechnen()
    for n, r0, i0 in ((200, 2.0, 1), (300, 1.1, 5), (150, 3.0, 20)):
        assert np.abs(v.dp_lfilter(n, r0, i0) - endgroesse_verteilung(n, r0, i0)).max() < 1e-12


def test_gleich_vergleicht_genau_und_meldet_abweichungen():
    v = _vorrechnen()
    assert v.gleich({"a": [1, 2.0, None]}, {"a": [1, 2.0 + 1e-12, None]}) == []
    assert v.gleich({"a": 1.0}, {"a": 1.1}) and v.gleich({"a": 1}, {"a": 2}) and v.gleich({"a": [1]}, {"a": [1, 2]}) and v.gleich({"a": 1}, {"b": 1})
    assert v.runden({"x": float("nan"), "y": [0.123456789012345678]}) == {"x": None, "y": [0.123456789012]}
