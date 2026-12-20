"""Randfälle: I0 = N, nicht definierte Ausbruchsgrenze, fehlende vorgerechnete Zellen, kleinste und größte Regler, Zufalls-Seed an den Rändern, Kürzung der Läufe in Experiment 3."""

import math

import numpy as np
import pytest

import mfs_constants as C
import mfs_evaluation as E
import mfs_vorgerechnet as V
from mfs_kette import endgroesse_verteilung


def test_i0_gleich_n_jeder_lauf_ist_ein_ausbruch_und_die_frage_ist_nicht_definiert():
    p = endgroesse_verteilung(100, 2.0, 100)
    assert p[100] == pytest.approx(1.0)
    for th in C.THETA_OPTIONEN:
        e = E.analysiere_e1(100, 2.0, 100, th, 100, 1.0, 1)
        assert not e.definiert
        art, text = E.verdict_gleichung(e)
        assert art == "warning" and "Nicht definiert" in text


def test_grenze_bei_i0_gleich_theta_n_ist_nicht_definiert_darueber_schon():
    assert not E.analysiere_e1(1000, 2.0, 100, 10, 100, 1.0, 1).definiert      # I0 = 100 = 10 % von 1000
    assert E.analysiere_e1(1000, 2.0, 100, 5, 100, 1.0, 1).definiert is False  # 100 ≥ 50
    assert E.analysiere_e1(1000, 2.0, 20, 5, 100, 1.0, 1).definiert            # 20 < 50
    assert E.analysiere_e1(100, 2.0, 20, 30, 100, 1.0, 1).definiert            # 20 < 30


def test_fehlende_vorgerechnete_zellen_werden_gemeldet_statt_geraten():
    assert E.analysiere_e2(10000, 1.5, 1, 10, 40, "fest", 1) is None
    assert E.analysiere_e2(3000, 2.0, 1, 10, 40, "fest", 1) is None
    assert E.analysiere_e3(10000, 1.5, 1, 10, 0.2, 300, 1) is None
    assert E.analysiere_e3(3000, 2.0, 1, 10, 0.2, 300, 1) is None
    assert E.analysiere_e4(10000, 2.0, 1, 20, 50, 1) is None          # nur θ = 10 % vorgerechnet
    assert E.analysiere_e4(10000, 1.1, 1, 10, 50, 1) is None
    assert E.analysiere_e4(10000, 2.0, 5, 10, 50, 1) is None
    assert V.exakt(10000, 2.5, 1) is None and V.sim_endgroessen(10000, 1.1, 1, 100) is None


def test_gross_n_ohne_simulation_hat_die_exakte_rechnung_aber_keine_simulationszahl():
    e = E.analysiere_e1(10000, 1.1, 1, 10, 1000, 1.0, 1)
    assert e is not None and e.definiert and e.quelle_exakt == "eingefroren" and e.quelle_sim == "nicht vorgerechnet"
    assert e.sim_n_out == 0 and math.isnan(e.sim_mean)
    art, text = E.verdict_gleichung(e)
    assert art == "warning" and "nan" not in text


def test_eingefrorene_simulation_gibt_bei_weniger_laeufen_den_anfang():
    a = V.sim_endgroessen(3000, 2.0, 1, 30)
    b = V.sim_endgroessen(3000, 2.0, 1, 4000)
    assert len(a) == 30 and len(b) == 4000 and (a == b[:30]).all() and b.max() <= 3000 and b.min() >= 1


def test_zufalls_seed_aendert_live_aber_nicht_die_vorgerechneten_zahlen():
    a = E.analysiere_e1(300, 2.0, 1, 10, 300, 1.0, 1)
    b = E.analysiere_e1(300, 2.0, 1, 10, 300, 1.0, 2)
    assert a.sim_mean != b.sim_mean and a.rel == b.rel and a.noetig == b.noetig        # das Verdikt hängt nicht am Zufalls-Seed
    c = E.analysiere_e1(10000, 2.0, 1, 10, 300, 1.0, 1)
    d = E.analysiere_e1(10000, 2.0, 1, 10, 300, 1.0, 999999)
    assert c.sim_mean == d.sim_mean and c.sim_n_out == d.sim_n_out
    for seed in (0, C.SEED_MAX):
        assert E.analysiere_e1(100, 2.0, 1, 10, 30, 1.0, seed).definiert


def test_dasselbe_verdikt_bei_jeder_laeufezahl_und_jedem_zufalls_seed():
    texte = set()
    for laeufe in C.LAEUFE_OPTIONEN:
        e = E.analysiere_e1(100, 2.0, 1, 10, laeufe, 1.0, 7)
        art, text = E.verdict_gleichung(e)
        assert art == "warning"
        texte.add(text.split("Mit ")[0])         # alles vor dem Satz über die Sichtbarkeit
    assert len(texte) == 1


def test_toleranz_aendert_die_klasse_an_der_schwelle():
    e = E.analysiere_e1(1000, 1.5, 1, 10, 100, 0.5, 1)          # Unterschied −0,995 %
    assert E.verdict_gleichung(e)[0] == "warning"
    e = E.analysiere_e1(1000, 1.5, 1, 10, 100, 1.0, 1)
    assert E.verdict_gleichung(e)[0] == "info"                   # genügt nur bei dieser Ausbruchsgrenze
    e = E.analysiere_e1(1000, 1.5, 1, 10, 100, 5.0, 1)
    assert E.verdict_gleichung(e)[0] in ("info", "success")      # alle θ bis 5,6 %: bei 5 % noch „nur dieses θ“ (θ = 2 %: −5,59 %)


def test_e2_mit_wenigen_ausbruchslaeufen_bricht_nicht_ab():
    e = E.analysiere_e2(100, 1.1, 1, 30, 60, "ausgerichtet", 1)
    assert e is not None and e.kurven >= 0
    art, text = E.verdict_kurven(e)
    assert art in ("info", "success", "warning") and "nan" not in text.replace("Kurven", "")


def test_e3_kuerzung_haelt_die_schritte_unter_der_grenze_auch_im_ungünstigen_fall():
    for r0, i0, tau in ((2.0, 1, 0.01), (3.0, 5, 0.01), (1.1, 1, 0.01)):
        e = E.analysiere_e3(1000, r0, i0, 20 if i0 >= 100 else 10, tau, 1000, 3)
        for z in e.zeilen[1:]:
            assert z["kosten_gesamt"] <= 2.5 * C.E3_SCHRITTE_MAX, (r0, i0, tau, z["kosten_gesamt"])
        assert e.laeufe_tau >= min(C.E3_PILOT, 1000)
    e = E.analysiere_e3(1000, 2.0, 1, 10, 0.5, 100, 3)
    assert not e.laeufe_gekuerzt and e.laeufe_tau == 100


def test_hybrid_mit_schwelle_ueber_dem_gipfel_hat_keine_paare_und_bricht_nicht_ab():
    e = E.analysiere_e4(100, 1.1, 1, 10, 200, 5)
    art, text = E.verdict_hybrid(e)
    assert art == "warning" and "nan" not in text


def test_hybrid_gepaart_gleiche_ausbrueche_in_beiden_verfahren():
    e = E.analysiere_e4(1000, 2.0, 1, 10, 20, 11)
    assert e.laeufe == C.E4_LAEUFE and 0 < e.ausbrueche < e.laeufe and 0 < e.erreicht <= 1.0
    assert e.paar_n <= e.ausbrueche and abs(e.paar_mittel) < 0.5 and 0 < e.ereignis_anteil < 1
