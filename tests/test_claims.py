"""Jede Zahl der README wird hier mit ihrer Voraussetzung nachgerechnet: dieselben Auswertungsfunktionen wie in der App (`mfs_evaluation.py`), die Zeichenkette wird aus dem Ergebnis
gebaut und muss in der README stehen. Die Zeilen „Messung dieser README“ benutzen den Zufalls-Seed 2026 (die Zufallsquelle ist plattformfest; die Zahlen sind auf die gedruckten
Stellen gerundet). Zusätzlich die Gegenproben zu absoluten Aussagen (Fehler ∝ 1/N, Mittelkurve flacher)."""

from pathlib import Path

import pytest

import mfs_evaluation as E
import mfs_vorgerechnet as V
from mfs_gleichung import euler_endanteil

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
SEED = 2026


def _in_readme(text):
    assert text in README, f"nicht in der README: {text!r}"


def _e1(n, r0=2.0, i0=1, theta=10, laeufe=1000):
    return E.analysiere_e1(n, r0, i0, theta, laeufe, 1.0, SEED)


def test_unterschied_je_n_und_groesster_betrag_ueber_theta():
    ns = (100, 300, 1000, 3000, 10000)
    es = [_e1(n) for n in ns]
    _in_readme("N = 100: {}, N = 300: {}, N = 1.000: {}, N = 3.000: {}, N = 10.000: {} der Gleichung".format(*[E.pct(e.rel) for e in es]))
    assert all(e.rel < 0 for e in es)  # „liegt immer darunter“: bei diesen fünf N
    _in_readme("N = 100: {}, N = 300: {}, N = 1.000: {} der Gleichung".format(*[E.pct(e.rel_alle) for e in es[:3]]))
    assert E.klasse_gleichung(es[2].rel, es[2].rel_alle, 1.0) == "jede"


def test_steigungen_und_noetige_laeufe():
    z = E.fehler_gegen_n(2.0, 1, 10)
    a, b = z[-2], z[-1]
    assert (a["n"], b["n"]) == (3000, 10000)
    _in_readme("Steigung " + E.de(E.steigung(a["n"], a["err"], b["n"], b["err"]), 2))
    _in_readme("Streuung je Lauf: Steigung " + E.de(E.steigung(a["n"], a["sd"], b["n"], b["sd"]), 2))
    # bei kleineren N ist die Steigung des Fehlers steiler (Aussagenprüfung): jede Zahl der README steht hier
    s = [E.steigung(x["n"], x["err"], y["n"], y["err"]) for x, y in zip(z[:-1], z[1:])]
    _in_readme("N = 100 auf 300: {}, N = 300 auf 1.000: {}, N = 1.000 auf 3.000: {}".format(*[E.de(v, 2) for v in s[:3]]))
    assert s[0] < s[1] < s[2] < -1.0 and abs(s[3] + 1.0) < 0.05
    _in_readme("N = 100: {} Läufe, N = 300: {}, N = 1.000: {}, N = 3.000: {}, N = 10.000: {} Läufe".format(*[E.zahl(x["noetig"]) for x in z]))
    e = _e1(10000, laeufe=2000)
    assert not e.sichtbar and E.klasse_gleichung(e.rel, e.rel_alle, 1.0) == "jede"


def test_genuegt_und_sichtbar_sind_zwei_verschiedene_aussagen():
    klein = _e1(100, laeufe=30)
    assert not klein.sichtbar and E.verdict_gleichung(klein)[0] == "warning"
    _in_readme("N = 100 mit 30 Läufen: nicht sichtbar, genügt aber nicht (" + E.pct(klein.rel) + ")")
    mittel = _e1(1000, laeufe=1000)
    assert not mittel.sichtbar and E.verdict_gleichung(mittel)[0] == "success"
    for n in (30, 2000, 10 ** 6):                        # das Urteil hängt nicht an der Läufezahl
        assert E.verdict_gleichung(_e1(100, laeufe=30))[0] == E.verdict_gleichung(E.analysiere_e1(100, 2.0, 1, 10, 2000, 1.0, SEED))[0]


def test_r0_zeile():
    e = {r0: _e1(1000, r0) for r0 in (1.1, 1.2, 1.5, 3.0)}
    rt = {r0: dict(x.rel_theta) for r0, x in e.items()}
    _in_readme("R0 = 1,1: {} (θ = 2 %: {}, θ = 30 %: {})".format(E.pct(e[1.1].rel), E.pct(rt[1.1][2]), E.pct(rt[1.1][30])))
    _in_readme("R0 = 1,2: {} (θ = 2 %: {})".format(E.pct(e[1.2].rel), E.pct(rt[1.2][2])))
    _in_readme("R0 = 1,5: {} (größter Betrag über θ: {})".format(E.pct(e[1.5].rel), E.pct(e[1.5].rel_alle)))
    _in_readme("R0 = 3: {} (größter Betrag {})".format(E.pct(e[3.0].rel), E.pct(e[3.0].rel_alle)))
    assert e[1.1].vorzeichenwechsel and e[1.2].vorzeichenwechsel and not e[1.5].vorzeichenwechsel


def test_simulation_mit_zufalls_seed_2026():
    e = _e1(1000)
    _in_readme("Simulationsmittel {} ± {} ({} Ausbruchsläufe, Standardfehler) gegen exakt {} und Gleichung {}".format(E.de(e.sim_mean, 4), E.de(e.sim_se, 4), e.sim_n_out, E.de(e.ex_mean, 4), E.de(e.z, 4)))


def test_kurven_live_und_vorgerechnet():
    a = E.analysiere_e2(1000, 2.0, 1, 10, 40, "fest", SEED)
    _in_readme("Gipfel der Mittelkurve bei fester Uhr {} ± {}, ein einzelner Lauf im Mittel {}, Gleichung {}; am Anstieg ausgerichtet (Uhr bei 5 % von N auf null) {} ± {}".format(
        E.de(a.peak_mk, 4), E.de(a.peak_mk_sd, 4), E.de(a.peak_lauf, 4), E.de(a.g_hoehe, 4), E.de(a.peak_al, 4), E.de(a.peak_al_sd, 4)))
    assert a.peak_mk < a.peak_lauf - 2 * (a.peak_lauf_se ** 2 + a.peak_mk_sd ** 2) ** 0.5
    b = E.analysiere_e2(10000, 2.0, 1, 10, 40, "fest", SEED)
    _in_readme("Mittelkurve {} ± {}, ausgerichtet {} ± {}, Streuung der Gipfelzeit {} ± {} (Grenzwert für ein Anfangsinfiziertes: {})".format(
        E.de(b.peak_mk, 4), E.de(b.peak_mk_sd, 4), E.de(b.peak_al, 4), E.de(b.peak_al_sd, 4), E.de(b.sd_tpk, 2), E.de(b.sd_tpk_se, 2), E.de(E.gumbel_streuung(2.0), 2)))
    assert b.kurven == 400
    c = E.analysiere_e2(1000, 2.0, 20, 10, 40, "fest", SEED)
    _in_readme("I0 = 1: {} ± {}, I0 = 20: {} ± {} Genesungsdauern".format(E.de(a.sd_tpk, 2), E.de(a.sd_tpk_se, 2), E.de(c.sd_tpk, 2), E.de(c.sd_tpk_se, 2)))
    # Einzelziehungen mit 40 Läufen: Streuung über die Zufalls-Seeds 1 bis 6 (Aussagenprüfung: die scharfen Zahlen sind nicht belastbar, die Richtung schon)
    s1 = [E.rechne_e2(1000, 2.0, 1, 10, 40, "fest", s).sd_tpk for s in range(1, 7)]
    s20 = [E.rechne_e2(1000, 2.0, 20, 10, 40, "fest", s).sd_tpk for s in range(1, 7)]
    _in_readme("bei I0 = 1 zwischen {} und {}, bei I0 = 20 zwischen {} und {}".format(E.de(min(s1), 2), E.de(max(s1), 2), E.de(min(s20), 2), E.de(max(s20), 2)))
    assert max(s20) < min(s1)                                       # die Richtung ist in jeder der sechs Ziehungen dieselbe
    # Vorzeichen der Gipfelzeit-Abweichung bei 40 Kurven: nicht vom Zufall zu trennen
    _in_readme("Zufalls-Seed 2026: {} ± {}, also weniger als 2 Standardfehler".format(E.de(a.tpk_minus_g, 2), E.de(a.tpk_se, 2)))
    assert abs(a.tpk_minus_g) < 2.0 * a.tpk_se


def test_gipfel_der_mittelkurve_streut_mit_dem_zufalls_seed():
    klein = [E.rechne_e2(1000, 2.0, 1, 10, 40, "fest", s).peak_mk for s in range(1, 7)]
    assert E.analysiere_e2(1000, 2.0, 1, 10, 40, "fest", SEED).peak_mk < min(klein)   # „0,1159 ist ein Wert am unteren Rand“ (kleiner als alle sechs)
    gross = [E.rechne_e2(1000, 2.0, 1, 10, 400, "fest", s).peak_mk for s in range(1, 4)]
    _in_readme("für die Zufalls-Seeds 1 bis 6 zwischen {} und {}, bei 400 Kurven (Zufalls-Seeds 1 bis 3) zwischen {} und {}".format(E.de(min(klein), 4), E.de(max(klein), 4), E.de(min(gross), 4), E.de(max(gross), 4)))
    assert max(klein) - min(klein) > 3 * (max(gross) - min(gross))      # mehr Kurven, weniger Streuung


def test_leiter_vorgerechnet_und_live():
    zeilen = {}
    for tau in (0.5, 0.2, 0.05, 0.01):
        e = E.analysiere_e3(10000, 2.0, 1, 10, tau, 300, SEED)
        zeilen[tau] = e
        assert e.zeilen[1]["runs"] == 4000
    _in_readme("Schritt 0,5: Fehler {} (Euler der Gleichung {})".format(E.sci(zeilen[0.5].zeilen[1]["err"]), E.sci(zeilen[0.5].euler_err)))
    z = zeilen[0.2]
    _in_readme("Schritt 0,2: {} ± {} (Euler {})".format(E.sci(z.zeilen[1]["err"]), E.sci(z.zeilen[1]["se"]), E.sci(z.euler_err)))
    z = zeilen[0.05]
    _in_readme("Schritt 0,05: {} ± {} (Euler {})".format(E.sci(z.zeilen[1]["err"]), E.sci(z.zeilen[1]["se"]), E.sci(z.euler_err)))
    z = zeilen[0.01]
    assert abs(z.zeilen[1]["err"]) < 2 * z.zeilen[1]["se"] and abs(z.zeilen[2]["err"]) < 2 * z.zeilen[2]["se"]
    _in_readme("bei 0,01 ist der Fehler mit diesen 4.000 Läufen nicht von null zu trennen (Tau-Leaping {} ± {}, Euler {})".format(
        E.sci(z.zeilen[1]["err"]), E.sci(z.zeilen[1]["se"]), E.sci(z.euler_err)))
    lv = {tau: zeilen[tau].zeilen[2] for tau in zeilen}
    _in_readme("Langevin: {} bei Schritt 0,5, {} ± {} bei 0,2, {} ± {} bei 0,05 und {} ± {} bei 0,01".format(
        E.sci(lv[0.5]["err"]), E.sci(lv[0.2]["err"]), E.sci(lv[0.2]["se"]), E.sci(lv[0.05]["err"]), E.sci(lv[0.05]["se"]), E.sci(lv[0.01]["err"]), E.sci(lv[0.01]["se"])))
    # „nur knapp über der Schwelle von 2 Standardfehlern“: der Euler-Fehler wäre mit diesem Standardfehler 2 bis 3 Standardfehler groß
    assert 2.0 < z.euler_err / z.zeilen[1]["se"] < 3.5
    # der Fehler des Verfahrens ist von der Größe des Euler-Fehlers (Verhältnis 1 bis 1,05 bei τ ≥ 0,2)
    for tau in (0.5, 0.2):
        assert zeilen[tau].zeilen[1]["err"] / zeilen[tau].euler_err == pytest.approx(1.0, abs=0.05)
    live = E.analysiere_e3(1000, 2.0, 1, 10, 0.2, 300, SEED)
    _in_readme("Tau-Leaping: {} der Läufe unter der Ausbruchsgrenze, exakt {}; Skellam-Rechnung für die Frühphase {}".format(E.de(live.zeilen[1]["ext"], 3), E.de(live.ex_ext, 3), E.de(live.skellam, 3)))


def test_hybrid_vorgerechnet_und_live():
    h50 = E.analysiere_e4(10000, 2.0, 1, 10, 50, SEED)
    h200 = E.analysiere_e4(10000, 2.0, 1, 10, 200, SEED)
    _in_readme("K = 50: Gipfelzeit {} ± {}, Streuung der Endgröße {} der Ereignisliste, {} der Ereignisse; K = 200: {} ± {}, {}, {}".format(
        E.de(h50.paar_mittel, 3), E.de(h50.paar_se, 3), E.pct(h50.sd_verhaeltnis, 0), E.pct(h50.ereignis_anteil, 1), E.de(h200.paar_mittel, 3), E.de(h200.paar_se, 3),
        E.pct(h200.sd_verhaeltnis, 0), E.pct(h200.ereignis_anteil, 1)))
    live = E.analysiere_e4(1000, 2.0, 1, 10, 50, SEED)
    _in_readme("K = 50: Gipfelzeit {} ± {}, Streuung {}, {} der Ereignisse".format(E.de(live.paar_mittel, 3), E.de(live.paar_se, 3), E.pct(live.sd_verhaeltnis, 0), E.pct(live.ereignis_anteil, 1)))
    assert (E.k_max(2.0, 1000), E.k_max(1.5, 1000)) == (76, 31)
    _in_readme("(76 Infizierte bei R0 = 2, 31 bei R0 = 1,5, N = 1.000)")


def test_kritischer_fall():
    k = V.kritisch()
    st = k["steigung_mittel_i0_eins"]
    q = k["i0_wurzel"]
    _in_readme("lokaler Steigung {} bis {}".format(E.de(min(st), 2), E.de(max(st), 2)))
    _in_readme("(q10/N^(2/3) {} → {}, q90/N^(2/3) {} → {})".format(E.de(q[0]["q10_n23"], 2), E.de(q[-1]["q10_n23"], 2), E.de(q[0]["q90_n23"], 2), E.de(q[-1]["q90_n23"], 2)))
    assert q[0]["n"] == 100 and q[-1]["n"] == 30000 and q[-1]["q10_n23"] < 0.7 * q[0]["q10_n23"] and q[-1]["q90_n23"] > 1.05 * q[0]["q90_n23"]
    mittel = [r["mean"] / r["n"] ** (2.0 / 3.0) for r in q]
    median = [r["q50_n23"] for r in q]
    _in_readme("liegt das Mittel bei {} bis {} mal N^(2/3), der Median bei {} bis {} mal N^(2/3)".format(E.de(min(mittel), 2), E.de(max(mittel), 2), E.de(min(median), 2), E.de(max(median), 2)))
    assert max(median) < 0.9 and min(mittel) > 1.0              # „etwa N^(2/3)“ wäre beim Median bis 22 % daneben
    assert E.text_kritisch().count("mal N^(2/3)") == 2          # die App sagt dasselbe wie die README


def test_r0_gleich_eins_endanteil_geht_gegen_null():
    """App-Tabelle „Wo die Annahmen enden“: der Endanteil der Gleichung geht bei R0 = 1 mit wachsendem N gegen null (I0 = 1 und I0 = round(N^(1/3)))."""
    from mfs_gleichung import endanteil
    for i0 in (lambda n: 1, lambda n: round(n ** (1 / 3))):
        z = [endanteil(1.0, i0(n) / n) for n in (100, 1000, 10000, 30000)]
        assert all(a > b for a, b in zip(z[:-1], z[1:])) and z[-1] < 0.05


def test_r0_drei_genuegt_bei_n_100_nur_fuer_theta_10():
    """App-Hilfetext: „R0 = 3 genügt bei θ = 10 % schon bei N = 100“; bei θ = 2 % nicht (Aussagenprüfung)."""
    e = E.analysiere_e1(100, 3.0, 1, 10, 1000, 1.0, SEED)
    assert abs(e.rel) < 0.01 and abs(dict(e.rel_theta)[2]) > 0.05


# ------------------------------------------------------------------------------------------------------------------------ Gegenproben zu absoluten Aussagen
def test_gegenprobe_fehler_faellt_nicht_ueberall_wie_eins_durch_n():
    """„Der Fehler fällt wie 1/N“ gilt bei R0 = 2 (Steigung −1,00 bei N = 3.000 auf 10.000), nicht bei R0 = 1,5 und N = 100 bis 300 (Steigung etwa −0,78) und nicht bei R0 = 1,1."""
    z15 = E.fehler_gegen_n(1.5, 1, 10, ns=(100, 300))
    s = E.steigung(100, z15[0]["err"], 300, z15[1]["err"])
    assert -0.9 < s < -0.65, s
    assert E.verdict_fehler_n(z15, 1.5, 1, 10)[0] == "info"
    z11 = E.fehler_gegen_n(1.1, 1, 10)
    art, text = E.verdict_fehler_n(z11, 1.1, 1, 10)
    assert art == "info" and "Steigung" in text or "Vorzeichen" in text


def test_gegenprobe_mittelkurve_flacher_nur_bei_wenigen_anfangsinfizierten():
    """Die Mittelkurve ist bei I0 = 1 deutlich flacher als ein typischer Lauf (N = 10.000: Unterschied 0,03); bei I0 = 100 ist der Unterschied weniger als ein Fünftel davon."""
    a = E.analysiere_e2(10000, 2.0, 1, 10, 40, "fest", SEED)
    b = E.analysiere_e2(10000, 2.0, 100, 10, 40, "fest", SEED)
    assert (b.peak_lauf - b.peak_mk) < 0.2 * (a.peak_lauf - a.peak_mk)


def test_euler_fehler_der_readme_stimmt_mit_dem_modul():
    z = E.exakt_zelle(10000, 2.0, 5)
    assert euler_endanteil(2.0, 5 / 10000, 0.5) - z.z == pytest.approx(3.1e-2, abs=5e-4)
