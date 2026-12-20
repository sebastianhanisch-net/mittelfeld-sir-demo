"""Die exakte Wahrheit: Verteilung der Endgröße im zeitstetigen SIR auf N gut durchmischten Agenten.

Modell: Infektion je Paar mit Rate R0/N, Genesung mit Rate 1 (Dauer Exp(1)), I0 Anfangsinfizierte. Die Endgröße zählt alle, die je infiziert waren, einschließlich I0.
Eingebettete Kette der Zustände (S, I): nächstes Ereignis ist eine Infektion mit Wahrscheinlichkeit p = a/(a + 1), a = R0·S/N, sonst eine Genesung (jede
Genesung gleich wahrscheinlich, die Rate je Infiziertem ist 1). Die Endgröße ist N − S bei I = 0. Zeilenrekursion über S, innerhalb der Zeile rückwärts über I:
nur Grundrechenarten, Aufwand ∝ N² (N = 1000: etwa 5·10^5 Schritte je Schleife).
"""

import math

import numpy as np


def endgroesse_verteilung(N: int, R0: float, I0: int) -> np.ndarray:
    """P(Endgröße = m) für m = 0 … N (Länge N + 1); reines Python, Gleitkomma. Für I0 < 1 oder I0 > N gibt es keine Verteilung."""
    if not (1 <= I0 <= N):
        raise ValueError("I0 muss zwischen 1 und N liegen")
    final = [0.0] * (N + 1)
    inflow = [0.0] * (N + 2)
    inflow[I0] = 1.0
    for S in range(N - I0, -1, -1):
        a = R0 * S / N
        p = a / (a + 1.0)
        c = 1.0 - p
        imax = N - S
        P = [0.0] * (imax + 2)
        for i in range(imax, 0, -1):
            P[i] = inflow[i] + c * P[i + 1]
        final[N - S] = c * P[1]
        newin = [0.0] * (N + 2)
        for i in range(1, imax + 1):
            newin[i + 1] = p * P[i]
        inflow = newin
    return np.array(final)


def schwelle(N: int, theta: float) -> int:
    """Kleinste Endgröße, die als Ausbruch zählt: ⌈θ·N⌉ (inklusive Grenze: Endgröße ≥ θ·N)."""
    return int(math.ceil(theta * N - 1e-9))


def ausbruch_statistik(p, N: int, theta: float):
    """(P(Ausbruch), bedingtes Mittel, bedingte Streuung) der Endgröße in Agenten, bedingt auf Endgröße ≥ θ·N.

    Ist P(Ausbruch) = 0 (nur bei I0 ≥ N …), sind Mittel und Streuung nan."""
    thr = schwelle(N, theta)
    m = np.arange(thr, N + 1)
    pc = np.asarray(p[thr:], dtype=float)
    p_out = float(pc.sum())
    if p_out <= 0:
        return 0.0, float("nan"), float("nan")
    mean = float((pc * m).sum() / p_out)
    sd = math.sqrt(max(float((pc * (m - mean) ** 2).sum() / p_out), 0.0))
    return p_out, mean, sd


def mittel_alle(p) -> float:
    """Mittel der Endgröße über alle Läufe (auch die ausgestorbenen), in Agenten."""
    return float((np.asarray(p) * np.arange(len(p))).sum())
