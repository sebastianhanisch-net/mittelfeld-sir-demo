"""Orakel-Tests: jede Kernrechnung der Demo gegen einen ANDEREN Rechenweg (Hilfsfunktionen in oracle_ref.py).

Exakte Endgrößenverteilung (`mfs_kette`): Pfadaufzählung mit Brüchen, Zeilenrekursion mit Brüchen, lineares System der absorbierenden Kette, Dreieckssystem (Laplace-Transformierte der
Krankheitsdauer, Brüche und Dezimalzahlen), Agenten-Simulation mit eigenen Uhren (Chi-Quadrat); Handwerte für N = 2 und 3.
Ereignisliste (`mfs_lauf`): Chi-Quadrat gegen die exakte Verteilung, zwei Zufalls-Seeds.
Gleichung (`mfs_gleichung`): Bisektion, Runge-Kutta, Literaturwerte, Gipfelhöhe in geschlossener Form; Hybrid-Quadratur gegen Runge-Kutta.
Kritischer Fall: Katalan-Formel. Tau-Leaping: Aussterben gegen Skellam-Rechnung und Simulation der Frühphase."""

import math
from fractions import Fraction

import numpy as np
import pytest

import mfs_gleichung as G
import mfs_kette as K
import mfs_lauf as L
import mfs_leiter as LT
import oracle_ref as O

R0_BRUECHE = (Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2), Fraction(3))


# ------------------------------------------------------------------------------------------------------------------------ Handwerte
def test_handwerte_n2_und_n3(mini):
    """N = 2, R0 = 2: p = a/(a+1) mit a = R0·S/N = 1, also 1/2 für Endgröße 2 und 1/2 für Endgröße 1. N = 3: (S=2, I=1): a = 4/3, p = 4/7; (1,2): a = 2/3, p = 2/5; (1,1): p = 2/5."""
    p2 = K.endgroesse_verteilung(2, 2.0, 1)
    assert list(p2) == [0.0, 0.5, 0.5]
    p3 = K.endgroesse_verteilung(mini["N"], mini["R0"], mini["I0"])
    assert p3[0] == 0.0
    for m, soll in mini["verteilung"].items():
        assert p3[m] == pytest.approx(float(soll), abs=1e-15)
    assert float(Fraction(4, 7) * Fraction(3, 5) * Fraction(3, 5)) == pytest.approx(p3[2], abs=1e-15)  # Ansteckung, Genesung, Genesung
    assert float(Fraction(4, 7) * (Fraction(2, 5) + Fraction(3, 5) * Fraction(2, 5))) == pytest.approx(p3[3], abs=1e-15)
    assert O.pfade(3, 2, 1) == mini["verteilung"]


# ------------------------------------------------------------------------------------------------------------------------ exakte Verteilung
@pytest.mark.parametrize("R0", R0_BRUECHE)
@pytest.mark.parametrize("I0", (1, 2))
def test_zeilenrekursion_gleich_pfadaufzaehlung_und_bruechen(R0, I0):
    for N in (3, 5, 7, 9):
        p = K.endgroesse_verteilung(N, float(R0), I0)
        pf = O.pfade(N, R0, I0)
        zb = O.zeilen_bruch(N, R0, I0)
        assert sum(zb) == 1
        for m in range(N + 1):
            assert p[m] == pytest.approx(float(pf.get(m, Fraction(0))), abs=1e-14), (N, m)
            assert pf.get(m, Fraction(0)) == zb[m], (N, m)


@pytest.mark.parametrize("N,R0,I0", [(4, 2.0, 1), (6, 1.5, 2), (8, 1.0, 1), (10, 3.0, 1)])
def test_gleich_dem_linearen_system_der_absorbierenden_kette(N, R0, I0):
    assert np.abs(K.endgroesse_verteilung(N, R0, I0) - O.lineares_system(N, R0, I0)).max() < 1e-12


@pytest.mark.parametrize("R0", R0_BRUECHE)
@pytest.mark.parametrize("I0", (1, 2))
def test_dreieckssystem_mit_bruechen_gleich_der_kette(R0, I0):
    """Das Dreieckssystem rechnet ohne die eingebettete Kette; bis auf den letzten Bruch dieselbe Verteilung (Endgröße = I0 + k)."""
    N = 7
    pi = O.ball_system(N, R0, I0)
    zb = O.zeilen_bruch(N, R0, I0)
    assert sum(pi) == 1
    assert all(pi[k] == zb[I0 + k] for k in range(N - I0 + 1))
    p = K.endgroesse_verteilung(N, float(R0), I0)
    assert all(p[I0 + k] == pytest.approx(float(pi[k]), abs=1e-14) for k in range(N - I0 + 1))


def test_dreieckssystem_dezimal_bei_n100_gleich_der_kette():
    """N = 100, R0 = 2, I0 = 1 mit 400 Dezimalstellen: bis 1e-12 gleich der Gleitkomma-Rekursion; auch Ausbruchsanteil und Mittel stimmen."""
    from decimal import Decimal

    pi = O.ball_system(100, 2, 1, Decimal, 400)
    assert abs(sum(pi) - 1) < Decimal("1e-100")
    ball = np.array([0.0] + [float(x) for x in pi])
    p = K.endgroesse_verteilung(100, 2.0, 1)
    assert np.abs(ball - p).max() < 1e-12
    for a, b in zip(K.ausbruch_statistik(p, 100, 0.10), K.ausbruch_statistik(ball, 100, 0.10)):
        assert a == pytest.approx(b, abs=1e-10)


@pytest.mark.parametrize("N,R0,I0,seed", [(8, 2.0, 1, 11), (10, 1.5, 2, 12)])
def test_agenten_mit_eigenen_uhren_gegen_die_exakte_verteilung(N, R0, I0, seed):
    ex = K.endgroesse_verteilung(N, R0, I0)
    for sd in (seed, seed + 100):
        g = O.SM64(sd)
        R = 8000
        zaehler = np.zeros(N + 1)
        for _ in range(R):
            zaehler[O.agenten_uhren(g, N, R0, I0)] += 1
        ok, chi, df = O.chi_quadrat_ok(zaehler, ex, R)
        assert ok, f"Chi-Quadrat {chi:.1f} bei {df} Freiheitsgraden (Zufalls-Seed {sd})"


def test_zeilensumme_und_ausbruchsstatistik_gegen_direkte_summe():
    p = K.endgroesse_verteilung(60, 2.0, 1)
    assert p.sum() == pytest.approx(1.0, abs=1e-13)
    thr = K.schwelle(60, 0.10)
    assert thr == 6
    po, mean, sd = K.ausbruch_statistik(p, 60, 0.10)
    m = np.arange(60 + 1)
    assert po == pytest.approx(p[6:].sum(), abs=1e-15)
    assert mean == pytest.approx((p[6:] * m[6:]).sum() / p[6:].sum(), abs=1e-12)
    assert sd == pytest.approx(math.sqrt((p[6:] * (m[6:] - mean) ** 2).sum() / p[6:].sum()), abs=1e-12)
    assert 0.45 < 1 - po < 0.52  # nahe 1/R0 = 1/2: bei N = 60 knapp darunter (Schwelle 6 Infizierte)


def test_schwelle_rundet_auf_und_ist_bei_ganzen_vielfachen_exakt():
    assert [K.schwelle(1000, t) for t in (0.02, 0.05, 0.10, 0.20, 0.30)] == [20, 50, 100, 200, 300]
    assert K.schwelle(300, 0.05) == 15 and K.schwelle(100, 0.02) == 2 and K.schwelle(123, 0.10) == 13


def test_ausbruchsstatistik_ohne_ausbruch_ist_nan():
    p = np.zeros(11)
    p[1] = 1.0
    po, mean, sd = K.ausbruch_statistik(p, 10, 0.5)
    assert po == 0.0 and math.isnan(mean) and math.isnan(sd)


def test_i0_ausserhalb_des_bereichs_wird_abgelehnt():
    for i0 in (0, 11):
        with pytest.raises(ValueError):
            K.endgroesse_verteilung(10, 2.0, i0)


# ------------------------------------------------------------------------------------------------------------------------ Ereignisliste
@pytest.mark.parametrize("seed", (101, 202))
def test_ereignisliste_gegen_die_exakte_verteilung_chi_quadrat(seed):
    ex = K.endgroesse_verteilung(20, 2.0, 1)
    R = 20000
    final, nev = L.endgroessen(seed, 20, 2.0, 1, R)
    ok, chi, df = O.chi_quadrat_ok(np.bincount(final, minlength=21).astype(float), ex, R)
    assert ok, f"Chi-Quadrat {chi:.1f} bei {df} Freiheitsgraden"
    assert nev.min() >= 1 and (nev >= 2 * (final - 1) + 1).all()  # je Angesteckten (ohne die Anfangsinfizierten) eine Ansteckung und eine Genesung, dazu die der Anfangsinfizierten


def test_ereignislauf_mit_zeitachse_hat_dieselbe_verteilung_und_ordnet_die_schwellen():
    ex = K.endgroesse_verteilung(20, 2.0, 1)
    R = 20000
    ch = L.ereignislauf(303, 20, 2.0, 1, R, schwellen=(3, 6))
    ok, chi, df = O.chi_quadrat_ok(np.bincount(ch["final"], minlength=21).astype(float), ex, R)
    assert ok, f"Chi-Quadrat {chi:.1f} bei {df} Freiheitsgraden"
    erreicht = ch["sw_k"][0] >= 0
    assert ((ch["imax"] >= 3) == erreicht).all()  # die Schwelle wird erreicht genau dann, wenn der Gipfel sie erreicht
    beide = (ch["sw_k"][0] >= 0) & (ch["sw_k"][1] >= 0)
    assert (ch["swt"][0][beide] <= ch["swt"][1][beide]).all() and (ch["sw_k"][0][beide] < ch["sw_k"][1][beide]).all()
    assert (ch["tpk"] >= 0).all() and (ch["imax"] >= 1).all()


def test_anfangszustand_ueber_der_schwelle_schaltet_bei_null():
    ch = L.ereignislauf(5, 100, 2.0, 10, 8, schwellen=(5, 10, 11))
    assert (ch["sw_k"][0] == 0).all() and (ch["sw_k"][1] == 0).all() and (ch["swt"][0] == 0).all()
    assert (ch["sw_s"][0] == 90).all()
    assert (ch["sw_k"][2][ch["imax"] >= 11] > 0).all()


def test_laeufe_sind_unabhaengig_von_der_zahl_der_mitlaufenden():
    f1, _ = L.endgroessen(7, 200, 2.0, 1, 40)
    f2, _ = L.endgroessen(7, 200, 2.0, 1, 400)
    assert (f1 == f2[:40]).all()


def test_mittelkurve_gipfel_unter_dem_mittleren_gipfel_eines_laufs():
    """N = 1000, R0 = 2, I0 = 1, Ausbrüche, feste Uhr: die Mittelkurve ist flacher als ein typischer Lauf (Plan: B2, handbeispiele Teil C4)."""
    git = np.arange(0.0, 40.0, 0.05)
    ch = L.ereignislauf(11, 1000, 2.0, 1, 600, gitter=git)
    out = ch["final"] >= 100
    assert out.sum() > 200
    mk = (ch["kurven"][out] / 1000.0).mean(axis=0)
    assert mk.max() < (ch["imax"][out] / 1000.0).mean() - 0.012


# ------------------------------------------------------------------------------------------------------------------------ Gleichung
@pytest.mark.parametrize("R0,soll", [(1.1, 0.17613), (1.5, 0.58281), (2.0, 0.79681), (3.0, 0.94048), (5.0, 0.99302)])
def test_endanteil_gegen_literatur_bisektion_und_runge_kutta(R0, soll):
    z = G.endanteil(R0, 1e-12)
    assert z == pytest.approx(soll, abs=6e-6)
    assert z == pytest.approx(O.final_bisect(R0, 1e-12), abs=1e-9)


def test_endanteil_mit_endlichem_i0_gegen_runge_kutta():
    for R0, i0 in ((2.0, 1e-3), (1.5, 0.02), (3.0, 0.1)):
        t, s, i = O.rk4(R0, i0, 120.0, 0.02)
        assert G.endanteil(R0, i0) == pytest.approx(1.0 - s[-1], abs=1e-8)
        assert G.endanteil(R0, i0) == pytest.approx(O.final_bisect(R0, i0), abs=1e-8)
    # unter der Schwelle (R0 < 1) gibt es nur den kleinen Endanteil
    assert G.endanteil(0.5, 0.001) == pytest.approx(0.002, rel=0.01)  # unter R0 = 1: z ≈ i0/(1 − R0)


def test_gipfelhoehe_in_geschlossener_form():
    assert G.gipfelhoehe(2.0) == pytest.approx(0.153426, abs=1e-6)
    for R0 in (1.5, 2.0, 3.0):
        t, s, i = O.rk4(R0, 1e-9, 90.0, 0.01)
        assert i.max() == pytest.approx(G.gipfelhoehe(R0), abs=2e-6)
        zt, zh = G.gipfel_der_gleichung(R0, 1e-9)
        assert zh == pytest.approx(G.gipfelhoehe(R0), abs=2e-6) and zt == pytest.approx(float(t[int(np.argmax(i))]), abs=0.02)


def test_gleichung_rk4_modul_gegen_den_eigenen_rk4_des_orakels():
    t, s, i = G.gleichung_rk4(2.0, 1e-3, 60.0, 0.01)
    t2, s2, i2 = O.rk4(2.0, 1e-3, 60.0, 0.01)
    assert np.abs(i[: len(i2)] - i2[: len(i)]).max() < 1e-10


def test_euler_fehler_waechst_mit_dem_schritt_und_ist_proportional():
    i0 = 5.0 / 10000
    z = G.endanteil(2.0, i0)
    taus = (0.01, 0.05, 0.2, 0.5)
    err = [G.euler_endanteil(2.0, i0, tau) - z for tau in taus]
    assert err == pytest.approx([O.euler_final(2.0, i0, tau) - z for tau in taus], abs=1e-14)
    assert all(e > 0 for e in err) and all(a < b for a, b in zip(err, err[1:]))
    steigung = np.polyfit(np.log(taus), np.log(err), 1)[0]
    assert 0.95 < steigung < 1.15


def test_hybrid_quadratur_gegen_runge_kutta_ab_einem_schaltzustand():
    """Gipfelzeit und Endanteil der Gleichung ab (s, i) gegen die Integration mit Runge-Kutta ab demselben Zustand."""
    R0 = 2.0
    for s_sw, i_sw in ((0.97, 0.05), (0.90, 0.08), (0.99, 0.01)):
        t, s, i = _rk4_ab(R0, s_sw, i_sw, 80.0, 0.005)
        k = int(np.argmax(i))
        assert float(G.hybrid_gipfelzeit(R0, np.array([s_sw]), np.array([i_sw]))[0]) == pytest.approx(float(t[k]), abs=0.01)
        assert float(G.hybrid_endanteil(R0, np.array([s_sw]), np.array([i_sw]))[0]) == pytest.approx(1.0 - s[-1], abs=1e-9)
    # liegt der Gipfel schon hinter dem Zustand (s ≤ 1/R0), ist die Zeit bis zum Gipfel null
    assert float(G.hybrid_gipfelzeit(R0, np.array([0.4]), np.array([0.1]))[0]) == 0.0


def _rk4_ab(R0, s, i, t_end, dt):
    n = int(round(t_end / dt))
    ts, ss, ii = [0.0], [s], [i]

    def f(sv, iv):
        inf = R0 * sv * iv
        return -inf, inf - iv

    for k in range(n):
        s1, i1 = f(s, i)
        s2, i2 = f(s + 0.5 * dt * s1, i + 0.5 * dt * i1)
        s3, i3 = f(s + 0.5 * dt * s2, i + 0.5 * dt * i2)
        s4, i4 = f(s + dt * s3, i + dt * i3)
        s += dt * (s1 + 2 * s2 + 2 * s3 + s4) / 6
        i += dt * (i1 + 2 * i2 + 2 * i3 + i4) / 6
        ts.append((k + 1) * dt)
        ss.append(s)
        ii.append(i)
    return np.array(ts), np.array(ss), np.array(ii)


# ------------------------------------------------------------------------------------------------------------------------ kritischer Fall
def test_kritischer_fall_katalan_formel():
    """R0 = 1, I0 = 1: P(Endgröße = n) = C(2n−2, n−1)/(n·2^(2n−1)) im Grenzfall N → ∞; bei N = 1500 stimmt die exakte Verteilung bis auf 3n²/N relativ."""
    assert O.p_kat(1) == Fraction(1, 2) and O.p_kat(2) == Fraction(1, 8) and O.p_kat(3) == Fraction(1, 16)
    N = 1500
    p = K.endgroesse_verteilung(N, 1.0, 1)
    for n in range(1, 7):
        assert abs(p[n] / float(O.p_kat(n)) - 1) < 3.0 * n * n / N, n


# ------------------------------------------------------------------------------------------------------------------------ Tau-Leaping, Langevin
def _poisson(g, mu):
    """Poisson-Zufallszahl durch Multiplikation von Gleichverteilten (Knuth) für kleine mu, sonst Normalnäherung; unabhängig von der Inversion der Demo."""
    if mu < 30:
        L_ = math.exp(-mu)
        k, p = 0, 1.0
        while True:
            p *= g.random()
            if p <= L_:
                return k
            k += 1
    u1, u2 = g.random(), g.random()
    z = math.sqrt(-2 * math.log(1 - u1)) * math.cos(2 * math.pi * u2)
    return max(0, int(round(mu + math.sqrt(mu) * z)))


def test_aussterben_des_tau_leaping_gegen_skellam_und_simulation_der_fruehphase():
    """Frühphase (S = N, ein Anfangsinfizierter, R0 = 2, tau = 0,5): Skellam-Rechnung gegen Simulation mit eigenem Poisson-Zufall; Grenzwert tau → 0 ist 1/R0."""
    q = LT.skellam_aussterben(2.0, 0.5, 1)
    assert 0.3745 < q < 0.3762
    assert 0.24 < (0.5 - q) / 0.5 < 0.26  # Verschiebung etwa −0,25·tau
    assert 0.495 < LT.skellam_aussterben(2.0, 0.01, 1) < 0.5
    assert LT.skellam_aussterben(2.0, 0.5, 5) < 0.5 ** 5
    g = O.SM64(99)
    R, aus = 6000, 0
    for _ in range(R):
        I = 1
        while 0 < I < 200:
            I += _poisson(g, 2.0 * 0.5 * I) - _poisson(g, 0.5 * I)
        aus += I <= 0
    se = math.sqrt(q * (1 - q) / R)
    assert abs(aus / R - q) < 4 * se, (aus / R, q)


def test_langevin_regel_und_fehler_beim_kleinen_schritt():
    with pytest.raises(ValueError):
        LT.langevin(1, 100, 2.0, 1, 4, 0.1, regel="zwei")
    f, steps = LT.langevin(1, 200, 2.0, 1, 50, 0.1, regel="eins")
    assert (steps > 0).all() and (f >= 0).all() and (f <= 200).all()


def test_tau_leaping_mittel_im_ausbruch_gegen_exakt_und_euler():
    """N = 1000, R0 = 2, I0 = 1, tau = 0,2: der Fehler gegen den exakten Mittelwert liegt bei +1,2·10⁻² (Fehler des expliziten Euler der Gleichung), 1000 Läufe."""
    ex = K.endgroesse_verteilung(1000, 2.0, 1)
    _, mean, _ = K.ausbruch_statistik(ex, 1000, 0.10)
    f, steps, kapp = LT.tau_leaping(77, 1000, 2.0, 1, 1000, 0.2)
    out = f[f >= 100] / 1000.0
    fehler = out.mean() - mean / 1000.0
    euler = G.euler_endanteil(2.0, 1 / 1000, 0.2) - G.endanteil(2.0, 1 / 1000)
    assert 0.005 < fehler < 0.020 and abs(fehler - euler) < 4 * out.std(ddof=1) / math.sqrt(out.size) + 0.002
    assert (steps >= 1).all() and (f >= 1).all()


def test_poisson_inversion_gegen_summe_der_einzelwahrscheinlichkeiten():
    """Kleinstes k mit F(k) ≥ u, F aus der Summe der Einzelwahrscheinlichkeiten (reine Python-Rechnung)."""
    for mu in (0.3, 2.0, 11.5, 60.0):
        pmf = [math.exp(-mu + k * math.log(mu) - math.lgamma(k + 1.0)) for k in range(400)]
        cum = np.cumsum(pmf)
        us = np.array([0.001, 0.2, 0.5, 0.77, 0.999, 0.999999])
        soll = [int(np.searchsorted(cum, u)) for u in us]
        assert list(LT.poisson_inversion(us, np.full(us.shape, mu))) == soll
    assert list(LT.poisson_inversion(np.array([0.1, 0.9]), np.zeros(2))) == [0, 0]
