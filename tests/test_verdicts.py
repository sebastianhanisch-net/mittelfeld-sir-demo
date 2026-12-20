"""Verdikte (reine Funktionen): jede Klasse und jeder Zweig an handgesetzten Zeilen, Schwellen inklusive, jede Zahl im Text, Gegenfälle.

Das Verdikt „Gleichung genügt“ hängt nur am EXAKTEN relativen Unterschied; die Läufezahl entscheidet allein über das Wort „sichtbar“."""

import math

import pytest

import mfs_evaluation as E


def _e1(**kw):
    """E1-Zeile von Hand: Gleichung 0,80, exaktes Mittel 0,79 (Unterschied −1,25 %), alle θ in der Toleranz bis auf die Vorgabe."""
    basis = dict(n=1000, r0=2.0, i0=1, theta=10, laeufe=1000, toleranz=1.0, definiert=True, z=0.80, p_out=0.5, ex_mean=0.79, ex_sd=0.03, err=-0.01, rel=-0.0125,
                 rel_theta=((2, -0.02), (5, -0.015), (10, -0.0125), (20, -0.0125), (30, -0.0125)), rel_alle=0.02, vorzeichenwechsel=False, sichtbar=False, noetig=3000.0,
                 sim_n_out=500, sim_mean=0.79, sim_se=0.001, quelle_exakt="live", quelle_sim="live", ext_exakt=0.5)
    basis.update(kw)
    return E.E1(**basis)


# ------------------------------------------------------------------------------------------------------------------------ Klassen
def test_klasse_gleichung_grenzen_sind_inklusive():
    assert E.klasse_gleichung(0.005, 0.01, 1.0) == "jede"          # rel_alle genau gleich der Toleranz: genügt
    assert E.klasse_gleichung(0.005, 0.0100001, 1.0) == "diese"
    assert E.klasse_gleichung(0.01, 0.02, 1.0) == "diese"          # |rel| genau gleich der Toleranz
    assert E.klasse_gleichung(-0.0100001, 0.02, 1.0) == "nein"
    assert E.klasse_gleichung(0.0, 0.0, 0.5) == "jede"
    assert E.klasse_gleichung(0.04, 0.05, 5.0) == "jede"


def test_verdikt_genuegt_fuer_jede_ausbruchsgrenze():
    art, text = E.verdict_gleichung(_e1(rel=-0.0022, rel_alle=0.0055, err=-0.0018, ex_mean=0.7954, z=0.7972))
    assert art == "success"
    assert "genügt für jede Ausbruchsgrenze" in text and "0,55 %" in text and "-0,22 %" in text and "0,7972" in text and "0,7954" in text and "Toleranz 1,0 %" in text


def test_verdikt_genuegt_nur_bei_dieser_ausbruchsgrenze():
    art, text = E.verdict_gleichung(_e1(rel=-0.0099, rel_alle=0.0559, toleranz=1.0))
    assert art == "info" and "genügt nur bei θ = 10 %" in text and "5,59 %" in text


def test_verdikt_genuegt_nur_zufaellig_bei_vorzeichenwechsel():
    art, text = E.verdict_gleichung(_e1(rel=0.001, rel_alle=0.2366, vorzeichenwechsel=True, rel_theta=((2, -0.2366), (5, -0.089), (10, 0.001), (20, 0.101), (30, 0.218))))
    assert art == "info" and "nur zufällig" in text and "-23,66 %" in text and "Vorzeichen" in text


def test_verdikt_genuegt_nicht_nennt_den_unterschied_und_die_toleranz():
    art, text = E.verdict_gleichung(_e1(rel=-0.0596, rel_alle=0.06, z=0.8002, ex_mean=0.7525))
    assert art == "warning" and "genügt nicht" in text and "-5,96 %" in text and "1,0 %" in text
    assert "Vorzeichen" not in text


def test_verdikt_genuegt_nicht_mit_vorzeichenwechsel_nennt_beide_enden():
    art, text = E.verdict_gleichung(_e1(rel=0.2762, rel_alle=0.9, vorzeichenwechsel=True, rel_theta=((2, -0.1859), (5, 0.067), (10, 0.2762), (20, 0.57), (30, 0.9))))
    assert art == "warning" and "27,62 %" in text and "-18,59 %" in text and "90,00 %" in text and "wechselt das Vorzeichen" in text


def test_verdikt_haengt_nicht_an_der_laeufezahl_nur_das_wort_sichtbar():
    nein = {}
    for n in (20, 2000, 10 ** 6):
        sichtbar = E.ist_sichtbar(-0.0477, 0.168, 0.4975, n)
        art, text = E.verdict_gleichung(_e1(rel=-0.0596, rel_alle=0.06, laeufe=n, sichtbar=sichtbar, noetig=100.0))
        nein[n] = (art, ("nicht sichtbar" in text))
        assert art == "warning" and "genügt nicht" in text
    assert nein[20][1] and not nein[2000][1] and not nein[10 ** 6][1]
    art, text = E.verdict_gleichung(_e1(rel=-0.0022, rel_alle=0.0055, sichtbar=True, laeufe=100000))
    assert art == "success" and "ist der Unterschied sichtbar" in text  # sichtbar und trotzdem „genügt“


def test_verdikt_nicht_definiert_nennt_die_grenze_in_agenten():
    art, text = E.verdict_gleichung(_e1(definiert=False, i0=100, n=1000, theta=10))
    assert art == "warning" and "Nicht definiert" in text and "100 Agenten" in text and "I0 = 100" in text
    art, text = E.verdict_gleichung(_e1(definiert=False, i0=5, n=100, theta=5))
    assert "5 Agenten" in text


def test_sichtbar_und_noetige_laeufe_sind_dieselbe_regel():
    for err, sd, p in ((-0.0477, 0.168, 0.4975), (-0.00178, 0.0294, 0.498), (0.27, 0.05, 0.09)):
        m = E.noetige_laeufe(err, sd, p)
        assert not E.ist_sichtbar(err, sd, p, int(m * 0.99)) and E.ist_sichtbar(err, sd, p, int(m * 1.01) + 1)
    assert E.noetige_laeufe(0.0, 0.1, 0.5) == math.inf
    assert E.noetige_laeufe(0.1, 0.1, 0.0) == math.inf
    assert not E.ist_sichtbar(0.1, 0.1, 0.0, 100) and not E.ist_sichtbar(0.1, 0.1, 0.5, 0)


def test_noetige_laeufe_formel_von_hand():
    # (2·sd/|err|)² / p = (2·0,03/0,01)² / 0,5 = 36/0,5 = 72
    assert E.noetige_laeufe(-0.01, 0.03, 0.5) == pytest.approx(72.0)


# ------------------------------------------------------------------------------------------------------------------------ Fehler gegen N
def _zeilen(fehler, sds, ns=(100, 300, 1000)):
    return [dict(n=n, err=f, sd=s, p_out=0.5, noetig=1.0, quelle="live") for n, f, s in zip(ns, fehler, sds)]


def test_steigung_log_log():
    assert E.steigung(100, -0.1, 1000, -0.01) == pytest.approx(-1.0)
    assert E.steigung(100, 0.4, 400, 0.1) == pytest.approx(-1.0)
    assert E.steigung(100, 0.2, 400, 0.1) == pytest.approx(-0.5)
    assert E.steigung(100, -0.1, 1000, 0.01) is None and E.steigung(100, 0.0, 1000, 0.01) is None


def test_verdikt_fehler_gegen_n_wie_eins_durch_n():
    art, text = E.verdict_fehler_n(_zeilen((-0.1, -0.1 / 3, -0.01), (0.2, 0.2 / math.sqrt(3), 0.2 / math.sqrt(10))), 2.0, 1, 10)
    assert art == "success" and "Steigung -1,00" in text and "N = 300 auf N = 1000" in text and "R0 = 2,0, I0 = 1, θ = 10 %" in text and "-0,50" in text


def test_verdikt_fehler_gegen_n_steigung_nicht_minus_eins_ist_gegenfall():
    art, text = E.verdict_fehler_n(_zeilen((-0.1, -0.08, -0.06), (0.2, 0.15, 0.12)), 1.1, 1, 10)
    assert art == "info" and "nicht bei −1" in text and "R0 = 1,1" in text


def test_verdikt_fehler_gegen_n_vorzeichenwechsel_und_zu_wenige_zeilen():
    art, text = E.verdict_fehler_n(_zeilen((-0.1, -0.05, 0.01), (0.2, 0.1, 0.05)), 1.1, 1, 10)
    assert art == "info" and "das Vorzeichen" in text
    art, text = E.verdict_fehler_n(_zeilen((-0.1,), (0.2,), (100,)), 2.0, 100, 10)
    assert art == "info" and "weniger als zwei N" in text


# ------------------------------------------------------------------------------------------------------------------------ E2
def _e2(**kw):
    basis = dict(n=1000, r0=2.0, i0=1, kurven=40, uhr="fest", quelle="live", g_hoehe=0.1539, g_zeit=6.76, peak_lauf=0.1648, peak_lauf_se=0.003, peak_mk=0.1159, peak_mk_sd=0.0061,
                 peak_al=0.1521, peak_al_sd=0.0038, sd_tpk=1.79, sd_tpk_se=0.2, tpk_minus_g=0.52, tpk_se=0.28, anteil_unter=0.0)
    basis.update(kw)
    return E.E2(**basis)


def test_verdikt_kurven_flacher_und_nicht_zu_trennen():
    art, text = E.verdict_kurven(_e2())
    assert art == "success" and "merklich flacher" in text and "0,1159 ± 0,0061" in text and "Grenzwert für I0 = 1: 1,28" in text and "0,1521 ± 0,0038" in text
    assert "0,52 ± 0,28" in text and "gilt nur für diese N, R0, I0" in text
    art, text = E.verdict_kurven(_e2(i0=20, peak_lauf=0.1180, peak_mk=0.1159))
    assert art == "info" and "nicht zu trennen" in text and "Grenzwert" not in text   # kein Gumbel-Grenzwert außer bei I0 = 1


def test_gumbel_streuung_von_hand():
    assert E.gumbel_streuung(2.0) == pytest.approx(math.pi / math.sqrt(6) / 1.0)
    assert E.gumbel_streuung(3.0) == pytest.approx(0.6413, abs=1e-4) and E.gumbel_streuung(1.5) == pytest.approx(2.5651, abs=1e-4)


def test_gitter_ist_800_punkte_und_waechst_mit_n_und_kleinem_r0():
    g = E.gitter_fuer(2.0, 1000)
    assert len(g) == 800 and g[0] == 0.0 and g[-1] == pytest.approx((8 + 4.5 * math.log(1000)) * 799 / 800)
    assert E.gitter_fuer(1.1, 1000)[-1] > g[-1] and E.gitter_fuer(1.1, 10)[-1] <= 400.0


# ------------------------------------------------------------------------------------------------------------------------ E3
def _zeile(name, err, se, ext=0.5, runs=300):
    return dict(name=name, runs=runs, ext=ext, err=err, se=se, sd=0.03, kosten_gesamt=1e5, kosten_ausbruch=300.0, einheit="Schritte")


def _e3(**kw):
    basis = dict(n=1000, r0=2.0, i0=1, theta=10, tau=0.2, quelle="live",
                 zeilen=(_zeile("Ereignisliste (exakt)", 0.0001, 0.001), _zeile("Tau-Leaping, τ = 0,20", 0.011, 0.0022, 0.453), _zeile("Langevin, Δt = 0,20", 0.012, 0.0023, 0.45)),
                 euler_err=0.012, skellam=0.448, grenzwert=0.5, ex_ext=0.502)
    basis.update(kw)
    return E.E3(**basis)


def test_verdikt_leiter_fehler_trennbar_nennt_verhaeltnis_zum_euler():
    art, text = E.verdict_leiter(_e3())
    assert art == "info" and "Fehler 1,1·10⁻² ± 2,2·10⁻³ gegen den exakten Mittelwert" in text and "Verhältnis zum Euler-Fehler 0,92" in text and "1,2·10⁻²" in text
    assert "Tau-Leaping 0,453 gegen exakt 0,502" in text and "Skellam-Rechnung für die Frühphase 0,448 gegen den Grenzwert 0,500" in text


def test_verdikt_leiter_nicht_trennbar_und_zu_wenige_ausbrueche():
    z = (_zeile("Ereignisliste (exakt)", 0.0, 0.001), _zeile("Tau-Leaping, τ = 0,01", 0.0018, 0.0024), _zeile("Langevin, Δt = 0,01", 0.0019, 0.0026))
    art, text = E.verdict_leiter(_e3(zeilen=z, tau=0.01, euler_err=0.00056))
    assert art == "warning" and text.count("nicht von null zu trennen") == 2 and "Verhältnis" not in text
    z = (z[0], _zeile("Tau-Leaping, τ = 0,01", -0.052, 0.032, 0.865, 37), _zeile("Langevin, Δt = 0,01", float("nan"), float("nan"), 0.97, 37))
    art, text = E.verdict_leiter(_e3(zeilen=z))
    assert "zu wenige Ausbruchsläufe" in text and "nan" not in text


def test_aggregat_und_zeile_aus_aggregat_von_hand():
    f = [5, 50, 60, 70, 10]                    # N = 100: Ausbruch ab 10: 50, 60, 70, 10
    agg = E.aggregiere(f, [3, 20, 30, 40, 7], 100)
    n_out, s1, s2, steps = agg["theta"]["10"]
    assert n_out == 4 and s1 == pytest.approx(1.9) and s2 == pytest.approx(0.25 + 0.36 + 0.49 + 0.01) and steps == 97 and agg["schritte_gesamt"] == 100.0
    z = E.zeile_aus_aggregat("x", agg, 10, 0.4, "Schritte")
    assert z["ext"] == pytest.approx(0.2) and z["err"] == pytest.approx(1.9 / 4 - 0.4) and z["kosten_ausbruch"] == pytest.approx(97 / 4)
    sd = math.sqrt(((0.5 - 0.475) ** 2 + (0.6 - 0.475) ** 2 + (0.7 - 0.475) ** 2 + (0.1 - 0.475) ** 2) / 3)
    assert z["se"] == pytest.approx(sd / 2)
    kein = E.zeile_aus_aggregat("x", E.aggregiere([1, 2], [1, 1], 100), 10, 0.4, "Schritte")
    assert math.isnan(kein["err"]) and kein["ext"] == 1.0


# ------------------------------------------------------------------------------------------------------------------------ E4
def _e4(**kw):
    basis = dict(n=1000, r0=2.0, i0=1, theta=10, k=50, quelle="live", laeufe=400, ausbrueche=210, erreicht=1.0, paar_mittel=-0.012, paar_se=0.035, paar_n=210, sd_verhaeltnis=0.22,
                 ereignis_anteil=0.10, k_max=76)
    basis.update(kw)
    return E.E4(**basis)


def test_k_max_ist_die_haelfte_der_gipfelhoehe():
    assert E.k_max(2.0, 1000) == 76 and E.k_max(1.5, 1000) == 31 and E.k_max(2.0, 10000) == 767
    assert E.k_max(1.1, 1000) == 2 and E.k_max(3.0, 100) == int(0.5 * (1 - (1 + math.log(3)) / 3) * 100)


def test_verdikt_hybrid_nicht_zu_trennen_und_zu_trennen_und_ueber_der_regel():
    art, text = E.verdict_hybrid(_e4())
    assert art == "info" and "-0,012 ± 0,035" in text and "nicht von null zu trennen" in text and "22 %" in text and "10,0 %" in text and "Achtung" not in text
    art, text = E.verdict_hybrid(_e4(paar_mittel=-0.024, paar_se=0.008))
    assert art == "info" and "von null zu trennen" in text and "nicht von null" not in text
    art, text = E.verdict_hybrid(_e4(k=200, erreicht=0.048))
    assert art == "warning" and "Achtung" in text and "76 Infizierte" in text and "4,8 %" in text
    art, text = E.verdict_hybrid(_e4(k=76, erreicht=0.99))
    assert art == "info" and "Achtung" not in text     # K genau an der Regelgrenze ist erlaubt


def test_verdikt_hybrid_ohne_erreichte_schwelle():
    art, text = E.verdict_hybrid(_e4(paar_mittel=float("nan"), paar_se=float("nan"), paar_n=0, erreicht=0.0, k=200, ausbrueche=15))
    assert art == "warning" and "erreicht kein Ausbruchslauf" in text and "76" in text and "nan" not in text


# ------------------------------------------------------------------------------------------------------------------------ Zahlenformat, R0 = 1
def test_zahlenformat_dezimalkomma():
    assert E.de(1.5, 1) == "1,5" and E.de(0.12345, 3) == "0,123"
    assert E.pct(0.0596) == "5,96 %" and E.pct(-0.0022, 2) == "-0,22 %" and E.pct(0.5, 0) == "50 %"
    assert E.zahl(21669.3) == "21.669" and E.zahl(100) == "100"
    assert E.sci(0.00178) == "1,8·10⁻³" and E.sci(-5.874e-4, 2) == "-5,87·10⁻⁴" and E.sci(0.0) == "0,0"
    assert E.sci(9.96e-3, 1) == "1,0·10⁻²"        # Mantisse rundet auf 10: Exponent wächst


def test_katalan_von_hand():
    assert E.katalan_p(1) == 0.5 and E.katalan_p(2) == 0.125 and E.katalan_p(3) == 1 / 16
    assert sum(E.katalan_p(m) for m in range(1, 2000)) == pytest.approx(1.0, abs=0.02)   # der Rest ist etwa 1/sqrt(pi m)


def test_text_kritisch_nennt_nur_zahlen_der_tabelle():
    t = E.text_kritisch()
    assert "N^(2/3)" in t and "nicht gezeigt" in t and "30.000" in t
