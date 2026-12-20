"""Gibt die Zahlen aus, die in der README stehen (Messung der README, Zufalls-Seed 2026, alle Einstellungen wie in der App-Voreinstellung, falls nicht anders genannt).

Aufruf (aus dem Demo-Ordner): python tools/messen_readme.py
Die Tests in tests/test_claims.py rechnen dieselben Größen und prüfen, dass jede README-Zahl hier und dort gleich ist."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mfs_evaluation as E  # noqa: E402

SEED = 2026


def main():
    print("== E1: exakter Unterschied (θ = 10 %, R0 = 2, I0 = 1)")
    for z in E.fehler_gegen_n(2.0, 1, 10):
        e = E.analysiere_e1(z["n"], 2.0, 1, 10, 1000, 1.0, SEED)
        print(f"N={z['n']:6d} Fehler {E.sci(z['err'], 2)} sd {E.de(z['sd'], 4)} nötig {E.zahl(z['noetig'])} rel {E.pct(e.rel)} rel_alle {E.pct(e.rel_alle)} P(Ausbruch) {E.pct(z['p_out'], 1)} [{z['quelle']}]")
    print(E.verdict_fehler_n(E.fehler_gegen_n(2.0, 1, 10), 2.0, 1, 10)[1])
    print("== E1: R0 (N = 1000, I0 = 1, θ = 10 %)")
    for r0 in (1.1, 1.2, 1.5, 2.0, 3.0):
        e = E.analysiere_e1(1000, r0, 1, 10, 1000, 1.0, SEED)
        print(f"R0={r0} rel {E.pct(e.rel)} rel_alle {E.pct(e.rel_alle)} nötig {E.zahl(e.noetig)} wechsel {e.vorzeichenwechsel} rel_theta {[(t, E.pct(r)) for t, r in e.rel_theta]} :: {E.verdict_gleichung(e)[1][:0]}")
    print("== E1: Simulation (1000 Läufe, N = 1000)")
    e = E.analysiere_e1(1000, 2.0, 1, 10, 1000, 1.0, SEED)
    print(f"Simulation Mittel {E.de(e.sim_mean, 4)} ± {E.de(e.sim_se, 4)} ({e.sim_n_out} Ausbrüche); exakt {E.de(e.ex_mean, 4)}")
    print("== E2")
    for args in ((1000, 2.0, 1), (1000, 2.0, 20), (10000, 2.0, 1), (10000, 2.0, 100)):
        e2 = E.analysiere_e2(args[0], args[1], args[2], 10, 40, "fest", SEED)
        print(args, E.verdict_kurven(e2)[1])
    print("== E3 (N = 1000, R0 = 2, I0 = 1)")
    for tau, lae in ((0.2, 300), (0.05, 1000), (0.01, 1000)):
        e3 = E.analysiere_e3(1000, 2.0, 1, 10, tau, lae, SEED)
        print(tau, e3.laeufe_tau, E.verdict_leiter(e3)[1])
    print("== E3 vorgerechnet (N = 10000)")
    for i0 in (1, 5):
        for tau in (0.01, 0.05, 0.2, 0.5):
            e3 = E.analysiere_e3(10000, 2.0, i0, 10, tau, 300, SEED)
            print(i0, tau, E.verdict_leiter(e3)[1][:400])
    print("== E4 live (N = 1000, R0 = 2, I0 = 1)")
    for k in (10, 20, 50, 76, 100, 200):
        print(k, E.verdict_hybrid(E.analysiere_e4(1000, 2.0, 1, 10, k, SEED))[1])
    print("== E4 vorgerechnet (N = 10000)")
    for r0 in (1.5, 2.0, 3.0):
        for k in (10, 50, 200):
            print(r0, k, E.verdict_hybrid(E.analysiere_e4(10000, r0, 1, 10, k, SEED))[1])
    print("== R0 = 1")
    print(E.text_kritisch())


if __name__ == "__main__":
    main()
