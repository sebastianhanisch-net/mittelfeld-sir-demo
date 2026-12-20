"""Erzeugt `mfs_vorgerechnet.json`: die eingefrorenen Zahlen für große N (3000 und 10 000), die live zu lange dauern.

Aufruf (aus dem Demo-Ordner, mit dem Python des Test-venv; scipy wird nur hier und in den Tests gebraucht):
    python tools/vorrechnen.py                 alles neu rechnen und schreiben (einige Minuten)
    python tools/vorrechnen.py --nur exakt     nur einen Abschnitt (exakt, sim, leiter, hybrid, kurven, kritisch) neu rechnen, die anderen bleiben
    python tools/vorrechnen.py --check         wenige Zellen jedes Abschnitts neu rechnen und mit der Datei vergleichen (schnell, läuft auch im Test)
    python tools/vorrechnen.py --check --voll  alle Zellen neu rechnen und vergleichen
Der feste Zufalls-Seed der eingefrorenen Läufe ist FROZEN_SEED; die Zufallszahlen sind SplitMix64 (`mfs_zufall.py`), der Ereignistyp ohne Logarithmus.
Die exakte Verteilung für große N rechnet hier scipy.signal.lfilter (anderer Rechenweg als die Python-Schleife der App; die Tests vergleichen beide bei N = 200 und 1000).
"""

import argparse
import base64
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))

import mfs_constants as C  # noqa: E402
import mfs_evaluation as E  # noqa: E402
from mfs_gleichung import endanteil  # noqa: E402
from mfs_kette import ausbruch_statistik, mittel_alle, schwelle  # noqa: E402
from mfs_lauf import endgroessen, ereignislauf  # noqa: E402
from mfs_leiter import langevin, tau_leaping  # noqa: E402
from mfs_vorgerechnet import PFAD, schluessel  # noqa: E402
from mfs_zufall import abgeleiteter_seed  # noqa: E402

FROZEN_SEED = 20261220
LAEUFE_SIM = 4000          # Läufe je Zelle der eingefrorenen Simulation (E1)
LAEUFE_LEITER = {1: 4000, 5: 3000}
LAEUFE_HYBRID = 4000
KURVEN_EINGEFROREN = 400
N_EINGEFROREN = C.N_EINGEFROREN
R0_SIM = (1.5, 2.0, 3.0)   # Simulation nur ab R0 = 1,5
RUNDEN = 12


def dp_lfilter(N: int, R0: float, I0: int) -> np.ndarray:
    """Exakte Endgrößenverteilung, Zeilenrekursion mit scipy.signal.lfilter für den Rückwärtsfilter (gleiche Rechnung wie `mfs_kette`, schneller für große N)."""
    from scipy.signal import lfilter

    final = np.zeros(N + 1)
    inflow = np.zeros(N + 2)
    inflow[I0] = 1.0
    for S in range(N - I0, -1, -1):
        a = R0 * S / N
        p = a / (a + 1.0)
        c = 1.0 - p
        imax = N - S
        x = inflow[1:imax + 1][::-1]
        y = lfilter([1.0], [1.0, -c], x)
        P = y[::-1]
        final[N - S] = c * P[0]
        newin = np.zeros(N + 2)
        newin[2:imax + 2] = p * P
        inflow = newin
    return final


def runden(x):
    """Gleitkommazahlen auf RUNDEN Stellen, rekursiv (macht die Datei kürzer und stabil); nan wird None."""
    if isinstance(x, float):
        return None if not math.isfinite(x) else float(f"{x:.{RUNDEN}g}")
    if isinstance(x, dict):
        return {k: runden(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [runden(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return runden(float(x))
    return x


# ------------------------------------------------------------------------------------------------ Abschnitte: je Zelle ein Wert
def zellen_exakt():
    return [(n, r0, i0) for n in N_EINGEFROREN for r0 in C.R0_OPTIONEN for i0 in C.I0_OPTIONEN]


def rechne_exakt(n, r0, i0):
    p = dp_lfilter(n, r0, i0)
    stats = {}
    for th in C.THETA_OPTIONEN:
        if i0 >= schwelle(n, th / 100.0):
            stats[str(th)] = None
        else:
            po, mean, sd = ausbruch_statistik(p, n, th / 100.0)
            stats[str(th)] = [po, mean / n, sd / n]
    return dict(z=endanteil(r0, i0 / n), mean_alle=mittel_alle(p) / n, theta=stats)


def zellen_sim():
    return [(n, r0, i0) for n in N_EINGEFROREN for r0 in R0_SIM for i0 in C.I0_OPTIONEN]


def rechne_sim(n, r0, i0):
    final, _ = endgroessen(abgeleiteter_seed(FROZEN_SEED, 1, n, round(r0 * 10), i0), n, r0, i0, LAEUFE_SIM)
    return base64.b64encode(np.asarray(final, dtype="<u2").tobytes()).decode("ascii")


def zellen_leiter():
    return [(10000, 2.0, 1), (10000, 2.0, 5)]


def rechne_leiter(n, r0, i0):
    R = LAEUFE_LEITER[i0]
    f, nev = endgroessen(abgeleiteter_seed(FROZEN_SEED, 5, n, round(r0 * 10), i0), n, r0, i0, R)
    out = dict(laeufe=R, ereignis=E.aggregiere(f, nev, n), tau={}, langevin={})
    for tau in C.TAU_OPTIONEN:
        ft, st, _ = tau_leaping(abgeleiteter_seed(FROZEN_SEED, 6, n, round(r0 * 10), i0, round(tau * 1000)), n, r0, i0, R, tau)
        out["tau"][str(tau)] = E.aggregiere(ft, st, n)
        fl, sl = langevin(abgeleiteter_seed(FROZEN_SEED, 7, n, round(r0 * 10), i0, round(tau * 1000)), n, r0, i0, R, tau)
        out["langevin"][str(tau)] = E.aggregiere(fl, sl, n)
    return out


def zellen_hybrid():
    return [(10000, r0, 1) for r0 in (1.5, 2.0, 3.0)]


def rechne_hybrid(n, r0, i0):
    ch = ereignislauf(abgeleiteter_seed(FROZEN_SEED, 8, n, round(r0 * 10), i0), n, r0, i0, LAEUFE_HYBRID, schwellen=C.K_OPTIONEN)
    thr = schwelle(n, 0.10)
    out = dict(laeufe=LAEUFE_HYBRID, ausbrueche=int((ch["final"] >= thr).sum()), k={})
    for j, k in enumerate(C.K_OPTIONEN):
        e = E.hybrid_auswertung(n, r0, i0, 10, k, ch, thr, "eingefroren", j)
        out["k"][str(k)] = dict(erreicht=e.erreicht, paar_mittel=e.paar_mittel, paar_se=e.paar_se, paar_n=e.paar_n, sd_verhaeltnis=e.sd_verhaeltnis, ereignis_anteil=e.ereignis_anteil)
    return out


def zellen_kurven():
    return [(10000, 2.0, 1), (10000, 2.0, 100)]


def rechne_kurven(n, r0, i0):
    e = E.rechne_e2(n, r0, i0, 10, KURVEN_EINGEFROREN, "fest", abgeleiteter_seed(FROZEN_SEED, 2, n, round(r0 * 10), i0))
    return dict(kurven=e.kurven, peak_lauf=e.peak_lauf, peak_lauf_se=e.peak_lauf_se, peak_mk=e.peak_mk, peak_mk_sd=e.peak_mk_sd, peak_al=e.peak_al, peak_al_sd=e.peak_al_sd,
                sd_tpk=e.sd_tpk, sd_tpk_se=e.sd_tpk_se, tpk_minus_g=e.tpk_minus_g, tpk_se=e.tpk_se, anteil_unter=e.anteil_unter, gitter=list(e.gitter), mk=list(e.mk),
                mk_al=list(e.mk_al), gleichung=list(e.gleichung))


def _quantile(p, N):
    c = np.cumsum(p)
    return {f"q{int(100 * x)}": int(np.searchsorted(c, x)) for x in (0.10, 0.50, 0.90, 0.99)}


def _kritisch_zeile(N, R0, I0):
    p = dp_lfilter(N, R0, I0)
    q = _quantile(p, N)
    s23 = N ** (2.0 / 3.0)
    return dict(n=N, i0=I0, r0=R0, mean=mittel_alle(p), p_ausbruch=float(p[schwelle(N, 0.10):].sum()),
                **q, q10_n23=q["q10"] / s23, q50_n23=q["q50"] / s23, q90_n23=q["q90"] / s23, q99_n23=q["q99"] / s23)


KRITISCH_N = (100, 300, 1000, 3000, 10000, 30000)
KRITISCH_N_NEBEN = (100, 300, 1000, 3000, 10000)


def rechne_kritisch(teil=None):
    """Der ganze Abschnitt „kritisch“ (R0 = 1 und R0 = 1 ± N^(−1/3)); mit `teil` (Liste von N) nur die kleinen N für die schnelle Prüfung."""
    ns = KRITISCH_N if teil is None else tuple(teil)
    ns_neben = tuple(n for n in KRITISCH_N_NEBEN if teil is None or n in ns)
    eins = [_kritisch_zeile(n, 1.0, 1) for n in ns]
    wurzel = [_kritisch_zeile(n, 1.0, int(round(n ** (1.0 / 3.0)))) for n in ns]
    minus = [_kritisch_zeile(n, round(1.0 - n ** (-1.0 / 3.0), 6), int(round(n ** (1.0 / 3.0)))) for n in ns_neben]
    plus = [_kritisch_zeile(n, round(1.0 + n ** (-1.0 / 3.0), 6), int(round(n ** (1.0 / 3.0)))) for n in ns_neben]
    st = [math.log(b["mean"] / a["mean"]) / math.log(b["n"] / a["n"]) for a, b in zip(eins[:-1], eins[1:])]
    return dict(i0_eins=eins, i0_wurzel=wurzel, r0_minus=minus, r0_plus=plus, steigung_mittel_i0_eins=st)


ABSCHNITTE = {
    "exakt": (zellen_exakt, rechne_exakt),
    "sim": (zellen_sim, rechne_sim),
    "leiter": (zellen_leiter, rechne_leiter),
    "hybrid": (zellen_hybrid, rechne_hybrid),
    "kurven": (zellen_kurven, rechne_kurven),
}
# Zellen der schnellen Prüfung (`--check`): wenige, aber aus jedem Abschnitt
CHECK_ZELLEN = {
    "exakt": [(3000, 2.0, 1), (3000, 1.1, 5)],
    "sim": [(3000, 2.0, 1), (3000, 3.0, 20)],
    "hybrid": [],
    "leiter": [],
    "kurven": [],
}


def lade() -> dict:
    if PFAD.exists():
        with open(PFAD, encoding="utf-8") as f:
            return json.load(f)
    return {"meta": {}, "exakt": {}, "sim": {}, "leiter": {}, "hybrid": {}, "kurven": {}, "kritisch": {}}


def schreibe(d: dict) -> None:
    with open(PFAD, "w", encoding="utf-8") as f:
        json.dump(runden(d), f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


def erzeuge(nur=None) -> None:
    d = lade()
    d["meta"] = dict(frozen_seed=FROZEN_SEED, laeufe_sim=LAEUFE_SIM, laeufe_leiter=LAEUFE_LEITER, laeufe_hybrid=LAEUFE_HYBRID, kurven=KURVEN_EINGEFROREN,
                     erzeuger="tools/vorrechnen.py", hinweis="Zufallszahlen: SplitMix64 (mfs_zufall.py); Ereignistyp ohne Logarithmus; nan als null")
    t0 = time.time()
    for name, (zellen, rechne) in ABSCHNITTE.items():
        if nur and name != nur:
            continue
        d[name] = {}
        for z in zellen():
            t1 = time.time()
            d[name][schluessel(*z)] = rechne(*z)
            print(f"{name} {schluessel(*z)}  {time.time() - t1:.1f} s", flush=True)
    if not nur or nur == "kritisch":
        t1 = time.time()
        d["kritisch"] = rechne_kritisch()
        print(f"kritisch  {time.time() - t1:.1f} s", flush=True)
    schreibe(d)
    print(f"geschrieben: {PFAD} ({PFAD.stat().st_size / 1024:.0f} KB), gesamt {time.time() - t0:.0f} s")


def gleich(a, b, pfad="", tol=1e-9):
    """Vergleich verschachtelter Werte: Zahlen mit relativer Toleranz, sonst exakt. Gibt eine Liste der Abweichungen zurück."""
    fehler = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{pfad}: Schlüssel {sorted(set(a) ^ set(b))}"]
        for k in a:
            fehler += gleich(a[k], b[k], f"{pfad}/{k}", tol)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{pfad}: Länge {len(a)} gegen {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b)):
            fehler += gleich(x, y, f"{pfad}[{i}]", tol)
    elif isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        if a != b:
            fehler.append(f"{pfad}: {a} gegen {b}")
    elif isinstance(a, int) and isinstance(b, int):
        if a != b:
            fehler.append(f"{pfad}: {a} gegen {b}")
    else:
        if not math.isclose(float(a), float(b), rel_tol=tol, abs_tol=1e-11):
            fehler.append(f"{pfad}: {a} gegen {b}")
    return fehler


def pruefe(voll: bool) -> list:
    d = lade()
    fehler = []
    for name, (zellen, rechne) in ABSCHNITTE.items():
        for z in (zellen() if voll else CHECK_ZELLEN[name]):
            neu = runden(rechne(*z))
            alt = d[name].get(schluessel(*z))
            if alt is None:
                fehler.append(f"{name} {schluessel(*z)}: Zelle fehlt in der Datei")
            else:
                fehler += gleich(neu, alt, f"{name}/{schluessel(*z)}")
    kn = None if voll else (100, 300, 1000)
    neu = runden(rechne_kritisch(kn))
    alt = d["kritisch"]
    if kn is None:
        fehler += gleich(neu, alt, "kritisch")
    else:
        for abschnitt in ("i0_eins", "i0_wurzel", "r0_minus", "r0_plus"):
            fehler += gleich(neu[abschnitt], [z for z in alt[abschnitt] if z["n"] in kn], f"kritisch/{abschnitt}")
    return fehler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nur", choices=list(ABSCHNITTE) + ["kritisch"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--voll", action="store_true")
    a = ap.parse_args()
    if a.check:
        fehler = pruefe(a.voll)
        for f in fehler:
            print("ABWEICHUNG", f)
        print(f"GESAMT: {'alle' if a.voll else 'ausgewählte'} Zellen geprüft, {len(fehler)} Abweichungen")
        sys.exit(1 if fehler else 0)
    erzeuge(a.nur)


if __name__ == "__main__":
    main()
