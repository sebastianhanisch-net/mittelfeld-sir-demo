"""Kennzahlen, Experimente und Verdikte.

Alles, was ein Experiment rechnet, steht hier als Funktion ihrer Eingaben (live bei N ≤ 1000, sonst aus `mfs_vorgerechnet.json`); jedes Verdikt ist eine reine Funktion
`verdict_*(Ergebnis) -> (Art, Text)`: die App ruft `getattr(st, Art)(Text)`, der Test prüft Schwellen und jede Zahl im Text an handgesetzten Zeilen.

Konvention: Fehler = Mittel der Endgröße im Ausbruch minus Gleichung, in Anteilen von N (negativ: Agenten unter der Gleichung). Ausbruch = Endgröße ≥ θ·N.
„Gleichung genügt“ hängt nur am EXAKTEN relativen Unterschied (nie an der Läufezahl); die Läufezahl entscheidet allein über das Wort „sichtbar“.
"""

import math
from dataclasses import dataclass, field

import numpy as np

import mfs_constants as C
import mfs_vorgerechnet as V
from mfs_gleichung import (
    endanteil,
    euler_endanteil,
    gipfel_der_gleichung,
    gipfelhoehe,
    hybrid_endanteil,
    hybrid_gipfelzeit,
)
from mfs_kette import ausbruch_statistik, endgroesse_verteilung, mittel_alle, schwelle
from mfs_lauf import endgroessen, ereignislauf
from mfs_leiter import langevin, skellam_aussterben, tau_leaping
from mfs_zufall import abgeleiteter_seed, gleichverteilt


# ---------------------------------------------------------------------------------------------------------------- Formatierung
def _nan(x):
    """JSON kennt kein nan: die eingefrorenen Dateien schreiben null, hier wird daraus wieder nan."""
    return float("nan") if x is None else x


def de(x: float, nd: int = 2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{nd}f}".replace(".", ",")


def pct(x: float, nd: int = 2) -> str:
    """Anteil als Prozentzahl mit Komma: pct(0.0596) = '5,96 %'."""
    return f"{100.0 * x:.{nd}f} %".replace(".", ",")


_HOCH = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def sci(x: float, nd: int = 1) -> str:
    """Zahl in der Form 1,8·10⁻³ (Mantisse mit Komma)."""
    if x == 0 or not math.isfinite(x):
        return de(x, nd)
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10.0 ** e
    if abs(round(m, nd)) >= 10:
        m, e = m / 10.0, e + 1
    return f"{de(m, nd)}·10{str(e).translate(_HOCH)}"


def zahl(x: float) -> str:
    """Ganze Zahl mit Tausenderpunkt: 21669 → '21.669'."""
    return f"{int(round(x)):,}".replace(",", ".")


# ---------------------------------------------------------------------------------------------------------------- exakte Wahrheit je Zelle
@dataclass(frozen=True)
class Exakt:
    n: int
    r0: float
    i0: int
    z: float                                   # Gleichung (Anteil)
    mean_alle: float                           # Mittel der Endgröße über alle Läufe / N
    stats: dict = field(default_factory=dict)  # θ in Prozent -> (P(Ausbruch), bedingtes Mittel/N, bedingte Streuung/N) oder None (I0 ≥ θ·N: nicht definiert)
    quelle: str = "live"


def exakt_zelle(n: int, r0: float, i0: int):
    """Exakte Statistik für alle θ der Auswahl: live bei N ≤ N_LIVE_MAX (Zeilenrekursion), sonst eingefroren; None, wenn die eingefrorene Zelle fehlt."""
    if n <= C.N_LIVE_MAX:
        p = endgroesse_verteilung(n, r0, i0)
        stats = {}
        for th in C.THETA_OPTIONEN:
            if i0 >= schwelle(n, th / 100.0):
                stats[th] = None
            else:
                po, mean, sd = ausbruch_statistik(p, n, th / 100.0)
                stats[th] = (po, mean / n, sd / n)
        return Exakt(n, r0, i0, endanteil(r0, i0 / n), mittel_alle(p) / n, stats, "live")
    z = V.exakt(n, r0, i0)
    if z is None:
        return None
    stats = {int(k): (tuple(v) if v is not None else None) for k, v in z["theta"].items()}
    return Exakt(n, r0, i0, z["z"], z["mean_alle"], stats, "eingefroren")


# ---------------------------------------------------------------------------------------------------------------- E1: Gleichung gegen Agenten
@dataclass(frozen=True)
class E1:
    n: int
    r0: float
    i0: int
    theta: int                       # Prozent
    laeufe: int
    toleranz: float                  # Prozent der Gleichung
    definiert: bool                  # False, wenn I0 ≥ θ·N
    z: float = float("nan")
    p_out: float = float("nan")
    ex_mean: float = float("nan")
    ex_sd: float = float("nan")
    err: float = float("nan")
    rel: float = float("nan")
    rel_theta: tuple = ()            # ((θ, rel), …) nur für definierte θ
    rel_alle: float = float("nan")   # größter Betrag über die definierten θ
    vorzeichenwechsel: bool = False
    sichtbar: bool = False
    noetig: float = float("nan")
    sim_n_out: int = 0
    sim_mean: float = float("nan")
    sim_se: float = float("nan")
    quelle_exakt: str = "live"
    quelle_sim: str = "live"
    ext_exakt: float = float("nan")


def noetige_laeufe(err: float, sd: float, p_out: float) -> float:
    """Läufe insgesamt (auch die ausgestorbenen), bei denen der Fehler gleich 2 Standardfehlern des Simulationsmittels im Ausbruch wird: (2·sd/|err|)²/P(Ausbruch)."""
    if err == 0 or p_out <= 0:
        return float("inf")
    return (2.0 * sd / abs(err)) ** 2 / p_out


def ist_sichtbar(err: float, sd: float, p_out: float, laeufe: int) -> bool:
    """„Sichtbar“: der Fehler ist größer als 2 Standardfehler des Simulationsmittels bei `laeufe` Läufen (davon Anteil p_out im Ausbruch)."""
    if p_out <= 0 or laeufe <= 0:
        return False
    return abs(err) > 2.0 * sd / math.sqrt(laeufe * p_out)


def simulation_e1(n: int, r0: float, i0: int, laeufe: int, seed: int):
    """(Endgrößen, Quelle): live bei N ≤ N_LIVE_MAX, sonst die ersten `laeufe` Läufe der eingefrorenen Simulation; None, wenn nicht vorgerechnet."""
    if n <= C.N_LIVE_MAX:
        final, _ = endgroessen(abgeleiteter_seed(seed, 1, n, round(r0 * 10), i0), n, r0, i0, laeufe)
        return final, "live"
    f = V.sim_endgroessen(n, r0, i0, laeufe)
    return (f, "eingefroren") if f is not None else (None, "nicht vorgerechnet")


def analysiere_e1(n: int, r0: float, i0: int, theta: int, laeufe: int, toleranz: float, seed: int):
    """E1 für eine Zelle; None, wenn die große Zelle nicht vorgerechnet wurde."""
    ex = exakt_zelle(n, r0, i0)
    if ex is None:
        return None
    st = ex.stats.get(theta)
    if st is None:
        return E1(n, r0, i0, theta, laeufe, toleranz, False, z=ex.z, quelle_exakt=ex.quelle)
    p_out, mean, sd = st
    err = mean - ex.z
    rel_theta = tuple((th, (s[1] - ex.z) / ex.z) for th, s in sorted(ex.stats.items()) if s is not None)
    vorz = any(r > 0 for _, r in rel_theta) and any(r < 0 for _, r in rel_theta)
    final, qs = simulation_e1(n, r0, i0, laeufe, seed)
    sim_n, sim_mean, sim_se = 0, float("nan"), float("nan")
    if final is not None:
        out = final[final >= schwelle(n, theta / 100.0)] / n
        sim_n = int(out.size)
        if sim_n >= 1:
            sim_mean = float(out.mean())
        if sim_n >= 2:
            sim_se = float(out.std(ddof=1) / math.sqrt(sim_n))
    return E1(n, r0, i0, theta, laeufe, toleranz, True, ex.z, p_out, mean, sd, err, err / ex.z, rel_theta, max(abs(r) for _, r in rel_theta), vorz,
              ist_sichtbar(err, sd, p_out, laeufe), noetige_laeufe(err, sd, p_out), sim_n, sim_mean, sim_se, ex.quelle, qs, 1.0 - p_out)


def klasse_gleichung(rel: float, rel_alle: float, toleranz: float) -> str:
    """Drei Klassen, nur am exakten Unterschied: 'jede' (genügt für jede Ausbruchsgrenze), 'diese' (nur bei der gewählten), 'nein'. toleranz in Prozent."""
    tol = toleranz / 100.0
    if rel_alle <= tol:
        return "jede"
    if abs(rel) <= tol:
        return "diese"
    return "nein"


def verdict_gleichung(e: E1):
    """Verdikt von E1 (Art, Text): hängt nur am exakten relativen Unterschied; die Läufezahl bestimmt nur „sichtbar“."""
    if not e.definiert:
        return "warning", (f"Nicht definiert: Mit I0 = {e.i0} Anfangsinfizierten liegt die Endgröße immer über θ = {e.theta} % von N = {e.n} (Ausbruchsgrenze "
                           f"{schwelle(e.n, e.theta / 100.0)} Agenten). Kleineres I0 oder größeres θ wählen.")
    kopf = (f"Bei N = {e.n}, R0 = {de(e.r0, 1)}, I0 = {e.i0}, θ = {e.theta} %: Gleichung {de(e.z, 4)}, exaktes Mittel im Ausbruch {de(e.ex_mean, 4)}, "
            f"Unterschied {pct(e.rel)} der Gleichung (exakt, unabhängig von der Läufezahl). ")
    klasse = klasse_gleichung(e.rel, e.rel_alle, e.toleranz)
    tol = f"Toleranz {de(e.toleranz, 1)} %: "
    if klasse == "jede":
        urteil = f"genügt für jede Ausbruchsgrenze θ = 2 bis 30 % (größter Unterschied dort {pct(e.rel_alle)})."
        art = "success"
    elif klasse == "diese" and e.vorzeichenwechsel:
        urteil = (f"genügt hier nur zufällig: der Unterschied wechselt mit θ das Vorzeichen (θ = 2 %: {pct(dict(e.rel_theta).get(2, float('nan')))}; "
                  f"größter Betrag über θ {pct(e.rel_alle)}).")
        art = "info"
    elif klasse == "diese":
        urteil = f"genügt nur bei θ = {e.theta} % (größter Unterschied über θ = 2 bis 30 %: {pct(e.rel_alle)})."
        art = "info"
    else:
        urteil = f"genügt nicht ({pct(e.rel)} gegen eine Toleranz von {de(e.toleranz, 1)} %)."
        if e.vorzeichenwechsel:
            rt = dict(e.rel_theta)
            urteil += f" Der Unterschied hängt an θ und wechselt das Vorzeichen (θ = 2 %: {pct(rt[2])}, θ = 30 %: {pct(rt[30])})."
        art = "warning"
    sicht = (f"Mit {e.laeufe} Läufen ist der Unterschied {'sichtbar' if e.sichtbar else 'nicht sichtbar'}; sichtbar ab etwa {zahl(e.noetig)} Läufen "
             f"(Fehler gleich 2 Standardfehler, alle Läufe gezählt).")
    return art, kopf + tol + urteil + " " + sicht


# ---------------------------------------------------------------------------------------------------------------- E1, Reiter: Fehler gegen N
def fehler_gegen_n(r0: float, i0: int, theta: int, ns=(100, 300, 1000, 3000, 10000)):
    """Zeilen {n, err, sd, noetig, quelle} (exakt) für die N der Liste, in denen die Zelle definiert und vorgerechnet ist."""
    zeilen = []
    for n in ns:
        ex = exakt_zelle(n, r0, i0)
        if ex is None or ex.stats.get(theta) is None:
            continue
        p_out, mean, sd = ex.stats[theta]
        err = mean - ex.z
        zeilen.append(dict(n=n, err=err, sd=sd, p_out=p_out, noetig=noetige_laeufe(err, sd, p_out), quelle=ex.quelle))
    return zeilen


def steigung(n_a: int, w_a: float, n_b: int, w_b: float):
    """Lokale Steigung im doppeltlogarithmischen Bild; None, wenn die Werte das Vorzeichen wechseln oder null sind."""
    if w_a == 0 or w_b == 0 or (w_a > 0) != (w_b > 0):
        return None
    return math.log(abs(w_b) / abs(w_a)) / math.log(n_b / n_a)


def verdict_fehler_n(zeilen, r0: float, i0: int, theta: int):
    """Verdikt des Reiters „Fehler gegen N“: Steigungen von Fehler und Streuung zwischen den größten beiden N mit Wert; benennt die Bedingung (R0, I0, θ)."""
    kopf = f"R0 = {de(r0, 1)}, I0 = {i0}, θ = {theta} %, exakt: "
    if len(zeilen) < 2:
        return "info", kopf + "für diese Einstellung gibt es weniger als zwei N mit Wert."
    a, b = zeilen[-2], zeilen[-1]
    s_err = steigung(a["n"], a["err"], b["n"], b["err"])
    s_sd = steigung(a["n"], a["sd"], b["n"], b["sd"])
    if s_err is None:
        return "info", kopf + f"der Fehler wechselt zwischen N = {a['n']} und N = {b['n']} das Vorzeichen; eine Steigung gibt es hier nicht."
    text = (f"von N = {a['n']} auf N = {b['n']} fällt der Fehler des Mittels im Ausbruch von {sci(a['err'])} auf {sci(b['err'])} (Steigung {de(s_err, 2)}), "
            f"die Streuung je Lauf von {de(a['sd'], 4)} auf {de(b['sd'], 4)} (Steigung {de(s_sd, 2)}). ")
    if abs(s_err + 1.0) <= 0.05:
        text += "Zwischen diesen beiden N fällt der Fehler wie 1/N, die Streuung wie N^(−1/2): bei großem N ist der Fehler viel kleiner als die Streuung eines Laufs (bei kleineren N kann die Steigung anders sein)."
        return "success", kopf + text
    text += "Die Steigung liegt bei diesem R0 und I0 nicht bei −1: die Regel „Fehler ∝ 1/N“ gilt hier (noch) nicht."
    return "info", kopf + text


# ---------------------------------------------------------------------------------------------------------------- E2: ein Lauf ist nicht der Mittelwert
def gitter_fuer(r0: float, n: int) -> np.ndarray:
    """Zeitgitter der Kurven: 800 Punkte bis 8 + 4,5·ln N/(R0 − 1) (R0 = 2, N = 1000: 39 Genesungsdauern)."""
    t_ende = min(400.0, 8.0 + 4.5 * math.log(n) / (r0 - 1.0))
    return np.arange(C.KURVEN_GITTER) * (t_ende / C.KURVEN_GITTER)


@dataclass(frozen=True)
class E2:
    n: int
    r0: float
    i0: int
    kurven: int
    uhr: str
    quelle: str
    g_hoehe: float                   # Gipfelhöhe der Gleichung (Anteil)
    g_zeit: float                    # Gipfelzeit der Gleichung
    peak_lauf: float                 # mittlerer Gipfel eines Laufs (Anteil)
    peak_lauf_se: float
    peak_mk: float                   # Gipfel der Mittelkurve bei fester Uhr
    peak_mk_sd: float                # Streuung (Bootstrap über die Kurven)
    peak_al: float                   # Gipfel der Mittelkurve, am Anstieg ausgerichtet
    peak_al_sd: float
    sd_tpk: float                    # Streuung der Gipfelzeit
    sd_tpk_se: float
    tpk_minus_g: float               # mittlere Gipfelzeit minus Gleichung
    tpk_se: float
    anteil_unter: float              # Anteil der Läufe, deren Gipfel unter dem Gipfel der Mittelkurve liegt
    gitter: tuple = ()
    mk: tuple = ()                   # Mittelkurve (fest), Anteile
    mk_al: tuple = ()                # Mittelkurve (ausgerichtet)
    kurven_proben: tuple = ()        # einige einzelne Kurven (nur live), Anteile
    gleichung: tuple = ()            # Kurve der Gleichung auf dem Gitter


def _bootstrap_gipfel(kurven: np.ndarray, seed: int) -> float:
    """Streuung des Gipfels der Mittelkurve, wenn man die Kurven neu zieht (mit Zurücklegen), BOOTSTRAP Wiederholungen mit SplitMix64-Indizes."""
    m = kurven.shape[0]
    if m < 2:
        return float("nan")
    u = gleichverteilt(seed, np.arange(1, C.BOOTSTRAP * m + 1)).reshape(C.BOOTSTRAP, m)
    idx = np.minimum((u * m).astype(np.int64), m - 1)
    gipfel = np.array([kurven[i].mean(axis=0).max() for i in idx])
    return float(gipfel.std(ddof=1))


def analysiere_e2(n: int, r0: float, i0: int, theta: int, kurven: int, uhr: str, seed: int):
    """E2: `kurven` Ausbruchsläufe als Kurven I(t) (live, N ≤ N_LIVE_MAX) oder eingefrorene Zahlen (N = 10 000, θ = 10 %); None, wenn nicht vorgerechnet."""
    if n > C.N_LIVE_MAX:
        z = V.kurven(n, r0, i0)
        if z is None:
            return None
        g_zeit, g_hoehe = gipfel_der_gleichung(r0, i0 / n)
        f = _nan
        return E2(n, r0, i0, z["kurven"], uhr, "eingefroren", g_hoehe, g_zeit, f(z["peak_lauf"]), f(z["peak_lauf_se"]), f(z["peak_mk"]), f(z["peak_mk_sd"]), f(z["peak_al"]), f(z["peak_al_sd"]),
                  f(z["sd_tpk"]), f(z["sd_tpk_se"]), f(z["tpk_minus_g"]), f(z["tpk_se"]), f(z["anteil_unter"]), tuple(z["gitter"]), tuple(map(f, z["mk"])), tuple(map(f, z["mk_al"])), (),
                  tuple(z["gleichung"]))
    return rechne_e2(n, r0, i0, theta, kurven, uhr, seed)


def rechne_e2(n: int, r0: float, i0: int, theta: int, kurven: int, uhr: str, seed: int):
    """Die Simulation hinter E2 (auch für die eingefrorenen Zahlen bei N = 10 000): Kurven aus `kurven` Ausbruchsläufen der Ereignisliste."""
    g_zeit, g_hoehe = gipfel_der_gleichung(r0, i0 / n)
    git = gitter_fuer(r0, n)
    thr = schwelle(n, theta / 100.0)
    k_al = max(int(math.ceil(C.AUSGERICHTET_ANTEIL * n)), i0 + 1)
    p_est = max(0.05, 1.0 - r0 ** (-i0))
    stapel = int(math.ceil(1.3 * kurven / p_est)) + 10
    gesammelt = []
    imax, tpk, tal = [], [], []
    for b in range(40):
        ch = ereignislauf(abgeleiteter_seed(seed, 2, n, round(r0 * 10), i0, b), n, r0, i0, stapel, schwellen=(k_al,), gitter=git)
        out = np.nonzero(ch["final"] >= thr)[0]
        for j in out:
            gesammelt.append(ch["kurven"][j])
            imax.append(ch["imax"][j])
            tpk.append(ch["tpk"][j])
            tal.append(ch["swt"][0][j])
        if len(gesammelt) >= kurven:
            break
    m = min(len(gesammelt), kurven)
    cur = np.array(gesammelt[:m], dtype=float) / n
    imax = np.array(imax[:m], dtype=float) / n
    tpk = np.array(tpk[:m])
    tal = np.array(tal[:m])
    mk = cur.mean(axis=0)
    ok = ~np.isnan(tal)
    al = np.array([np.interp(git + tal[i], git, cur[i], left=cur[i][0], right=0.0) for i in np.nonzero(ok)[0]])
    mk_al = al.mean(axis=0) if al.size else np.full_like(mk, np.nan)
    sd_t = float(tpk.std(ddof=1)) if m > 1 else float("nan")
    gl = np.interp(git, *gleichung_kurve(r0, i0 / n))
    return E2(n, r0, i0, m, uhr, "live", g_hoehe, g_zeit, float(imax.mean()), float(imax.std(ddof=1) / math.sqrt(m)) if m > 1 else float("nan"), float(mk.max()),
              _bootstrap_gipfel(cur, abgeleiteter_seed(seed, 3, n, i0)), float(mk_al.max()) if al.size else float("nan"),
              _bootstrap_gipfel(al, abgeleiteter_seed(seed, 4, n, i0)) if al.shape[0] > 1 else float("nan"), sd_t, sd_t / math.sqrt(2 * (m - 1)) if m > 1 else float("nan"),
              float(tpk.mean() - g_zeit), float(tpk.std(ddof=1) / math.sqrt(m)) if m > 1 else float("nan"), float((imax < mk.max()).mean()), tuple(git), tuple(mk), tuple(mk_al),
              tuple(tuple(c) for c in cur[: min(m, 12)]), tuple(gl))


def gleichung_kurve(r0: float, i0: float):
    """(t, i) der Gleichung (RK4) bis zum Ende des längsten Gitters; für Vergleichskurven."""
    from mfs_gleichung import gleichung_rk4

    t, _, i = gleichung_rk4(r0, i0, 440.0, 0.05)
    return t, i


def gumbel_streuung(r0: float) -> float:
    """Streuung der Zeit, bis K Infizierte erreicht sind, im Verzweigungsprozess bei I0 = 1: π/√6/(R0 − 1)."""
    return math.pi / math.sqrt(6.0) / (r0 - 1.0)


def verdict_kurven(e: E2):
    """Verdikt von E2: Gipfel der Mittelkurve gegen Gleichung und gegen den mittleren Gipfel eines Laufs; keine Richtung ohne N, R0, I0."""
    d = e.peak_lauf - e.peak_mk
    se_d = math.sqrt(e.peak_lauf_se ** 2 + e.peak_mk_sd ** 2)
    flacher = d > 2.0 * se_d
    text = (f"Aus {e.kurven} Kurven (N = {e.n}, R0 = {de(e.r0, 1)}, I0 = {e.i0}): Gipfel der Mittelkurve bei fester Uhr {de(e.peak_mk, 4)} ± {de(e.peak_mk_sd, 4)} gegen Gleichung {de(e.g_hoehe, 4)}; "
            f"ein einzelner Lauf erreicht im Mittel {de(e.peak_lauf, 4)} (Streuung der Gipfelzeit {de(e.sd_tpk, 2)} ± {de(e.sd_tpk_se, 2)}"
            + (f", Grenzwert für I0 = 1: {de(gumbel_streuung(e.r0), 2)}" if e.i0 == 1 else "") + "). "
            f"Am Anstieg ausgerichtet (Uhr bei 5 % von N auf null): {de(e.peak_al, 4)} ± {de(e.peak_al_sd, 4)}. "
            f"Gipfelzeit der Läufe minus Gleichung: {de(e.tpk_minus_g, 2)} ± {de(e.tpk_se, 2)} (Vorzeichen gilt nur für diese N, R0, I0 und ist bei wenigen Kurven oft nicht vom Zufall zu trennen). ")
    if flacher:
        return "success", text + (f"Die Mittelkurve ist merklich flacher als der Gipfel eines typischen Laufs (Unterschied {de(d, 4)} ± {de(se_d, 4)}); "
                                  f"{pct(e.anteil_unter, 1)} der Läufe liegen unter dem Gipfel der Mittelkurve.")
    return "info", text + (f"Hier ist die Mittelkurve von einem typischen Lauf nicht zu trennen (Unterschied {de(d, 4)} ± {de(se_d, 4)}): die Zufallsverschiebung des Gipfels ist "
                           f"mit diesem I0 klein.")


# ---------------------------------------------------------------------------------------------------------------- E3: die Leiter
def e3_laeufe_gekuerzt(seed: int, n: int, r0: float, i0: int, tau: float, gewuenscht: int) -> int:
    """Läufe für Tau-Leaping und Langevin so gekürzt, dass die erwarteten Schritte E3_SCHRITTE_MAX nicht übersteigen: die mittleren Schritte je Lauf kommen aus E3_PILOT Pilotläufen
    (mindestens so viele Läufe bleiben). Das Ergebnis hängt nur von den Einstellungen ab."""
    pilot = min(C.E3_PILOT, gewuenscht)
    _, schritte, _ = tau_leaping(seed, n, r0, i0, pilot, tau)
    je_lauf = max(float(np.mean(schritte)), 1.0)
    return max(pilot, min(gewuenscht, int(C.E3_SCHRITTE_MAX / je_lauf)))


def aggregiere(finals, schritte, n: int) -> dict:
    """Je θ (Prozent) [Zahl Ausbrüche, Summe Endgröße/N, Summe (Endgröße/N)², Summe der Schritte der Ausbrüche]; dazu die Schritte insgesamt. Für die eingefrorenen Zahlen und die Live-Zeilen."""
    f = np.asarray(finals, dtype=float) / n
    st = np.asarray(schritte, dtype=float)
    out = {}
    for th in C.THETA_OPTIONEN:
        m = np.asarray(finals) >= schwelle(n, th / 100.0)
        out[str(th)] = [int(m.sum()), float(f[m].sum()), float((f[m] ** 2).sum()), float(st[m].sum())]
    return {"theta": out, "laeufe": int(f.size), "schritte_gesamt": float(st.sum())}


def zeile_aus_aggregat(name: str, agg: dict, theta: int, ex_mean: float, einheit: str) -> dict:
    """Tabellenzeile eines Verfahrens aus den Aggregaten bei θ: Aussterbeanteil, Fehler des Mittels im Ausbruch gegen den exakten Mittelwert ± Standardfehler, Kosten."""
    n_out, s1, s2, steps_out = agg["theta"][str(theta)]
    runs = agg["laeufe"]
    ext = 1.0 - n_out / runs
    if n_out >= 2:
        mean = s1 / n_out
        sd = math.sqrt(max(s2 / n_out - mean ** 2, 0.0) * n_out / (n_out - 1))
        se = sd / math.sqrt(n_out)
        err = mean - ex_mean
    else:
        mean = sd = se = err = float("nan")
    return dict(name=name, runs=runs, ext=ext, err=err, se=se, sd=sd, kosten_gesamt=agg["schritte_gesamt"], kosten_ausbruch=(steps_out / n_out if n_out else float("nan")), einheit=einheit)


@dataclass(frozen=True)
class E3:
    n: int
    r0: float
    i0: int
    theta: int
    tau: float
    quelle: str
    zeilen: tuple                   # Zeilen (Wörterbücher) für Ereignisliste, Tau-Leaping, Langevin
    euler_err: float                # expliziter Euler der Gleichung gegen den Fixpunkt (Anteil), Schritt tau
    skellam: float                  # Aussterben von Tau-Leaping in der Frühphase (Skellam-Rechnung)
    grenzwert: float                # (1/R0)^I0
    ex_ext: float                   # exakt: Aussterbeanteil bei θ
    laeufe_gekuerzt: bool = False
    laeufe_tau: int = 0


def analysiere_e3(n: int, r0: float, i0: int, theta: int, tau: float, laeufe: int, seed: int):
    """E3: Ereignisliste, Tau-Leaping und Langevin gegen den exakten Mittelwert, dazu Euler der Gleichung; None, wenn die große Zelle nicht vorgerechnet wurde."""
    ex = exakt_zelle(n, r0, i0)
    if ex is None or ex.stats.get(theta) is None:
        return None
    p_out, ex_mean, _ = ex.stats[theta]
    euler = euler_endanteil(r0, i0 / n, tau) - ex.z
    skel = skellam_aussterben(r0, tau, i0)
    if n > C.N_LIVE_MAX:
        z = V.leiter(n, r0, i0)
        if z is None or str(tau) not in z["tau"]:
            return None
        zeilen = (zeile_aus_aggregat("Ereignisliste (exakt)", z["ereignis"], theta, ex_mean, "Ereignisse"),
                  zeile_aus_aggregat(f"Tau-Leaping, τ = {de(tau, 2)}", z["tau"][str(tau)], theta, ex_mean, "Schritte"),
                  zeile_aus_aggregat(f"Langevin, Δt = {de(tau, 2)}", z["langevin"][str(tau)], theta, ex_mean, "Schritte"))
        return E3(n, r0, i0, theta, tau, "eingefroren", zeilen, euler, skel, r0 ** (-i0), 1.0 - p_out)
    s_tl = abgeleiteter_seed(seed, 6, n, round(r0 * 10), i0, round(tau * 1000))
    s_lv = abgeleiteter_seed(seed, 7, n, round(r0 * 10), i0, round(tau * 1000))
    kuerz = e3_laeufe_gekuerzt(s_tl, n, r0, i0, tau, laeufe)
    f_ev, nev = endgroessen(abgeleiteter_seed(seed, 5, n, round(r0 * 10), i0), n, r0, i0, laeufe)
    f_tl, st_tl, _ = tau_leaping(s_tl, n, r0, i0, kuerz, tau)
    f_lv, st_lv = langevin(s_lv, n, r0, i0, kuerz, tau)
    zeilen = (zeile_aus_aggregat("Ereignisliste (exakt)", aggregiere(f_ev, nev, n), theta, ex_mean, "Ereignisse"),
              zeile_aus_aggregat(f"Tau-Leaping, τ = {de(tau, 2)}", aggregiere(f_tl, st_tl, n), theta, ex_mean, "Schritte"),
              zeile_aus_aggregat(f"Langevin, Δt = {de(tau, 2)}", aggregiere(f_lv, st_lv, n), theta, ex_mean, "Schritte"))
    return E3(n, r0, i0, theta, tau, "live", zeilen, euler, skel, r0 ** (-i0), 1.0 - p_out, kuerz < laeufe, kuerz)


def _trennbar(err: float, se: float) -> bool:
    return math.isfinite(err) and math.isfinite(se) and se > 0 and abs(err) > 2.0 * se


def verdict_leiter(e: E3):
    """Verdikt von E3: Fehler des Verfahrens gegen seinen exakten Mittelwert, Euler-Fehler gegen den Fixpunkt, Aussterben (Skellam gegen Simulation)."""
    tl, lv = e.zeilen[1], e.zeilen[2]
    teile = []
    for z in (tl, lv):
        if not (math.isfinite(z["err"]) and math.isfinite(z["se"])):
            teile.append(f"{z['name']}: zu wenige Ausbruchsläufe für einen Fehler ({z['runs']} Läufe, Ausbruch in {pct(1.0 - z['ext'], 0)})")
        elif _trennbar(z["err"], z["se"]):
            teile.append(f"{z['name']}: Fehler {sci(z['err'])} ± {sci(z['se'])} gegen den exakten Mittelwert ({z['runs']} Läufe)")
        else:
            teile.append(f"{z['name']}: Fehler {sci(z['err'])} ± {sci(z['se'])}, nicht von null zu trennen ({z['runs']} Läufe)")
    if e.euler_err != 0 and _trennbar(tl["err"], tl["se"]):
        verh = f" (Verhältnis zum Euler-Fehler {de(tl['err'] / e.euler_err, 2)})"
    else:
        verh = ""
    text = (f"Bei N = {e.n}, R0 = {de(e.r0, 1)}, I0 = {e.i0}, θ = {e.theta} %, Schritt {de(e.tau, 2)}: " + "; ".join(teile) + ". "
            f"Euler der Gleichung gegen den Fixpunkt (Schritt {de(e.tau, 2)}): {sci(e.euler_err)}{verh}. "
            f"Aussterben (Anteil der Läufe unter der Ausbruchsgrenze): Tau-Leaping {de(tl['ext'], 3)} gegen exakt {de(e.ex_ext, 3)}; "
            f"Skellam-Rechnung für die Frühphase {de(e.skellam, 3)} gegen den Grenzwert {de(e.grenzwert, 3)}.")
    art = "info" if (_trennbar(tl["err"], tl["se"]) or _trennbar(lv["err"], lv["se"])) else "warning"
    return art, text


# ---------------------------------------------------------------------------------------------------------------- E4: Hybrid mit absoluter Schwelle
def k_max(r0: float, n: int) -> int:
    """Regel für die absolute Schwelle K: höchstens die Hälfte der Gipfelhöhe der Gleichung (i0 → 0), in Infizierten; N = 1000: 76 bei R0 = 2, 31 bei R0 = 1,5."""
    return int(math.floor(0.5 * gipfelhoehe(r0) * n))


@dataclass(frozen=True)
class E4:
    n: int
    r0: float
    i0: int
    theta: int
    k: int
    quelle: str
    laeufe: int
    ausbrueche: int
    erreicht: float                  # Anteil der Ausbruchsläufe, die K Infizierte erreichen
    paar_mittel: float               # Gipfelzeit Hybrid minus Ereignisliste, gepaart
    paar_se: float
    paar_n: int
    sd_verhaeltnis: float            # Streuung der Endgröße Hybrid / Ereignisliste
    ereignis_anteil: float           # Ereignisse bis zur Schwelle / Ereignisse eines Ausbruchslaufs
    k_max: int


def analysiere_e4(n: int, r0: float, i0: int, theta: int, k: int, seed: int):
    """E4: Hybrid ab K Infizierten (absolut) gepaart zur Ereignisliste. N ≤ N_LIVE_MAX live (400 Läufe), N = 10 000 eingefroren (θ = 10 %); sonst None."""
    km = k_max(r0, n)
    if n > C.N_LIVE_MAX:
        z = V.hybrid(n, r0, i0)
        if theta != 10 or z is None or str(k) not in z["k"]:
            return None
        h = z["k"][str(k)]
        return E4(n, r0, i0, theta, k, "eingefroren", z["laeufe"], z["ausbrueche"], _nan(h["erreicht"]), _nan(h["paar_mittel"]), _nan(h["paar_se"]), h["paar_n"],
                  _nan(h["sd_verhaeltnis"]), _nan(h["ereignis_anteil"]), km)
    thr = schwelle(n, theta / 100.0)
    ch = ereignislauf(abgeleiteter_seed(seed, 8, n, round(r0 * 10), i0), n, r0, i0, C.E4_LAEUFE, schwellen=(k,))
    return hybrid_auswertung(n, r0, i0, theta, k, ch, thr, "live")


def hybrid_auswertung(n: int, r0: float, i0: int, theta: int, k: int, ch: dict, thr: int, quelle: str, j: int = 0):
    """Hybrid-Kennzahlen aus einem Lauf `ch` (Ergebnis von `ereignislauf` mit der Schwelle k an Stelle j)."""
    final, nev, tpk = ch["final"], ch["nev"], ch["tpk"]
    out = final >= thr
    erreicht_m = ch["sw_k"][j] >= 0
    idx = np.nonzero(erreicht_m)[0]
    aus = int(out.sum())
    erreicht = float((erreicht_m & out).sum() / aus) if aus else float("nan")
    leer = E4(n, r0, i0, theta, k, quelle, int(final.size), aus, erreicht, float("nan"), float("nan"), 0, float("nan"), float("nan"), k_max(r0, n))
    if idx.size == 0 or aus == 0:
        return leer
    s_sw = ch["sw_s"][j][idx] / n
    i_sw = np.full(idx.size, max(k, i0) / n)
    tp_h = ch["swt"][j][idx] + hybrid_gipfelzeit(r0, s_sw, i_sw)
    fin_h = hybrid_endanteil(r0, s_sw, i_sw) * n
    out_h = fin_h >= thr
    beide = out[idx][out_h]
    paar = (tp_h[out_h] - tpk[idx][out_h])[beide]
    sd_h = float(fin_h[out_h].std(ddof=1)) if out_h.sum() > 1 else float("nan")
    sd_a = float(final[out].std(ddof=1)) if aus > 1 else float("nan")
    ev = float(ch["sw_k"][j][idx].mean())
    kosten = float(nev[out].mean())
    return E4(n, r0, i0, theta, k, quelle, int(final.size), aus, erreicht, float(paar.mean()) if paar.size else float("nan"),
              float(paar.std(ddof=1) / math.sqrt(paar.size)) if paar.size > 1 else float("nan"), int(paar.size), sd_h / sd_a if sd_a else float("nan"), ev / kosten, k_max(r0, n))


def verdict_hybrid(e: E4):
    """Verdikt von E4: Gipfelzeit-Abweichung ± Standardfehler, Streuung der Endgröße, Ereignisanteil; Hinweis, wenn K über der halben Gipfelhöhe liegt."""
    if not math.isfinite(e.paar_mittel):
        return "warning", (f"Bei N = {e.n}, R0 = {de(e.r0, 1)}, I0 = {e.i0}, θ = {e.theta} % erreicht kein Ausbruchslauf die Schwelle K = {e.k} "
                           f"({e.ausbrueche} Ausbruchsläufe von {e.laeufe}): die halbe Gipfelhöhe der Gleichung ist {e.k_max} Infizierte.")
    zeit = (f"{de(e.paar_mittel, 3)} ± {de(e.paar_se, 3)} (n = {e.paar_n}, gepaart zur Ereignisliste)")
    if _trennbar(e.paar_mittel, e.paar_se):
        zeit_urteil = "von null zu trennen"
    else:
        zeit_urteil = "nicht von null zu trennen"
    text = (f"Bei N = {e.n}, R0 = {de(e.r0, 1)}, I0 = {e.i0}, θ = {e.theta} %, Schwelle K = {e.k}: Gipfelzeit Hybrid minus Ereignisliste {zeit}, {zeit_urteil}. "
            f"Streuung der Endgröße im Hybrid {pct(e.sd_verhaeltnis, 0)} der Streuung der Ereignisliste; bis zur Schwelle laufen {pct(e.ereignis_anteil, 1)} der Ereignisse eines Ausbruchslaufs.")
    if e.k > e.k_max:
        text += (f" Achtung: K liegt über der halben Gipfelhöhe der Gleichung ({e.k_max} Infizierte bei N = {e.n}, R0 = {de(e.r0, 1)}); "
                 f"die Schwelle erreichen {pct(e.erreicht, 1)} der Ausbruchsläufe.")
        return "warning", text
    return "info", text


# ---------------------------------------------------------------------------------------------------------------- R0 = 1
def katalan_p(m: int) -> float:
    """P(Gesamtzahl der Nachkommen = m) im kritischen Verzweigungsprozess mit geometrischer Nachkommenzahl (Mittel 1), I0 = 1: C(2m − 2, m − 1)/(m·2^(2m − 1))."""
    return math.comb(2 * m - 2, m - 1) / (m * 2 ** (2 * m - 1))


def text_kritisch() -> str:
    """Absatz zu R0 = 1 aus der eingefrorenen exakten Tabelle (N = 100 bis 30 000); jede Zahl steht in der Tabelle."""
    k = V.kritisch()
    zeilen = k["i0_eins"]
    s_mean = k["steigung_mittel_i0_eins"]
    q = k["i0_wurzel"]
    a, b = q[0], q[-1]
    return (f"Bei R0 = 1 und I0 = 1 wächst das Mittel der Endgröße im Bereich N = {zeilen[0]['n']} bis {zeilen[-1]['n']} mit lokaler Steigung {de(min(s_mean), 2)} bis {de(max(s_mean), 2)}, "
            f"der Median ist {zeilen[0]['q50']}. Bei I0 ≈ N^(1/3) liegt das Mittel bei {de(min(r['mean'] / r['n'] ** (2.0 / 3.0) for r in q), 2)} bis {de(max(r['mean'] / r['n'] ** (2.0 / 3.0) for r in q), 2)} mal N^(2/3), "
            f"der Median bei {de(min(r['q50_n23'] for r in q), 2)} bis {de(max(r['q50_n23'] for r in q), 2)} mal N^(2/3), die Ränder laufen auseinander: q10/N^(2/3) {de(a['q10_n23'], 2)} → {de(b['q10_n23'], 2)}, q90/N^(2/3) {de(a['q90_n23'], 2)} → "
            f"{de(b['q90_n23'], 2)} (N = {a['n']} → {b['n']}). Ein Gesetz N^(2/3) ist damit nicht gezeigt; N > {zahl(b['n'])} ist nicht gerechnet.")
