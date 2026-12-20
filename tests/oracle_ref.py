"""Unabhängige Rechenwege für die Orakel-Tests (nur Standardbibliothek und numpy; kein Import aus den Demo-Modulen).

Jede Funktion rechnet dieselbe Größe wie ein Baustein der Demo, aber auf einem anderen Weg:
* `pfade`            Pfadaufzählung über (Gesunde, Infizierte) mit Gedächtnis und Brüchen (Weg ohne Zeilenrekursion);
* `zeilen_bruch`     die Zeilenrekursion mit Brüchen (gleiche Formel wie die Demo, aber exakte Arithmetik);
* `lineares_system`  absorbierende Kette als lineares Gleichungssystem (numpy.linalg.solve);
* `ball_system`      Dreieckssystem aus der Laplace-Transformierten der Krankheitsdauer, Brüche oder Dezimalzahlen (ohne die eingebettete Kette);
* `agenten_uhren`    Agenten-Simulation mit einer Uhr je Agentenpaar (Ansteckung) und je Agent (Genesung) und einer Ereignishalde, ohne Ereignislisten-Formel;
* `final_bisect`, `rk4`, `euler_final`  Gleichung auf anderen Wegen (Bisektion, Runge-Kutta, explizites Euler);
* `p_kat`            Katalan-Formel für den kritischen Verzweigungsprozess;
* `SM64`             eine eigene Kopie von SplitMix64 (Zufalls-Seed 0: 0xE220A8397B1DCDAF …) für die Simulationen der Orakel."""

import heapq
import math
from decimal import Decimal, getcontext
from fractions import Fraction
from functools import lru_cache

import numpy as np


class SM64:
    M = (1 << 64) - 1

    def __init__(self, seed):
        self.state = seed & self.M

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.M
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.M
        return z ^ (z >> 31)

    def random(self):
        return (self.next_u64() >> 11) / float(1 << 53)


def pfade(N, R0, I0):
    """{Endgröße: Wahrscheinlichkeit} als Brüche; Aufzählung aller Pfade mit Gedächtnis über (S, I)."""
    R0 = Fraction(R0)

    @lru_cache(maxsize=None)
    def f(S, I):
        if I == 0:
            return {N - S: Fraction(1)}
        a = R0 * S / N
        p = a / (a + 1)
        out = {}
        if S > 0:
            for k, v in f(S - 1, I + 1).items():
                out[k] = out.get(k, 0) + p * v
        for k, v in f(S, I - 1).items():
            out[k] = out.get(k, 0) + (1 - p) * v
        return out

    return f(N - I0, I0)


def zeilen_bruch(N, R0, I0):
    R0 = Fraction(R0)
    final = [Fraction(0)] * (N + 1)
    inflow = [Fraction(0)] * (N + 2)
    inflow[I0] = Fraction(1)
    for S in range(N - I0, -1, -1):
        a = R0 * S / N
        p = a / (a + 1)
        c = 1 - p
        Imax = N - S
        P = [Fraction(0)] * (Imax + 2)
        for I in range(Imax, 0, -1):
            P[I] = inflow[I] + c * P[I + 1]
        final[N - S] = c * P[1]
        newin = [Fraction(0)] * (N + 2)
        for I in range(1, Imax + 1):
            newin[I + 1] = p * P[I]
        inflow = newin
    return final


def lineares_system(N, R0, I0):
    idx = {}
    for S in range(N + 1):
        for I in range(1, N - S + 1):
            idx[(S, I)] = len(idx)
    n = len(idx)
    Q = np.zeros((n, n))
    r = np.zeros((n, N + 1))
    for (S, I), k in idx.items():
        a = R0 * S / N
        p = a / (a + 1.0)
        if S > 0 and (S - 1, I + 1) in idx:
            Q[k, idx[(S - 1, I + 1)]] += p
        if I >= 2:
            Q[k, idx[(S, I - 1)]] += 1.0 - p
        else:
            r[k, N - S] += 1.0 - p
    x = np.linalg.solve(np.eye(n) - Q, r)
    return x[idx[(N - I0, I0)]]


def ball_system(N, R0, I0, zahl=Fraction, prec=None):
    """Dreieckssystem: sum_{k=0..j} C(n-k, j-k) pi_k a_j^(m+k) = C(n, j), a_j = 1 + R0 (n - j) / N, n = N - I0 Anfällige, m = I0; pi_k = P(genau k Anfällige werden angesteckt)."""
    if prec is not None:
        getcontext().prec = prec
    n, m = N - I0, I0
    R = zahl(R0) if zahl is Fraction else Decimal(R0)
    pi = []
    for j in range(n + 1):
        a = 1 + R * (n - j) / N
        pw = a ** m
        s = zahl(0)
        for k in range(j):
            s += math.comb(n - k, j - k) * pi[k] * pw
            pw *= a
        pi.append((math.comb(n, j) - s) / pw)
    return pi


def agenten_uhren(g, N, R0, I0):
    """Jeder Agent hat eine Genesungsdauer D ~ Exp(1), jedes geordnete Paar (i, j) eine Ansteckungsuhr C ~ Exp(R0/N), die mit der Ansteckung von i läuft; j wird zur Zeit t_i + C_ij
    angesteckt, wenn C_ij < D_i. Gibt die Endgröße."""
    T = [math.inf] * N
    heap = []
    for i in range(I0):
        T[i] = 0.0
        heapq.heappush(heap, (0.0, i))
    done = [False] * N
    while heap:
        t, i = heapq.heappop(heap)
        if done[i] or T[i] < t:
            continue
        done[i] = True
        D = -math.log(1.0 - g.random())
        for j in range(N):
            if j == i or T[j] <= t:
                continue
            C = -math.log(1.0 - g.random()) * N / R0
            if C < D and t + C < T[j]:
                T[j] = t + C
                heapq.heappush(heap, (T[j], j))
    return sum(1 for x in T if x < math.inf)


def final_bisect(R0, i0):
    lo, hi = 1e-4, 1.0
    g = lambda z: z - 1.0 + (1.0 - i0) * math.exp(-R0 * z)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def rk4(R0, i0, t_end, dt):
    n = int(round(t_end / dt))
    s, i = 1.0 - i0, i0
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


def euler_final(R0, i0, tau, tend=200.0):
    s, i = 1.0 - i0, i0
    for _ in range(int(round(tend / tau))):
        inf = R0 * s * i * tau
        s, i = s - inf, i + inf - i * tau
    return 1.0 - s


def p_kat(n):
    """P(Gesamtzahl der Nachkommen = n) im kritischen Verzweigungsprozess mit geometrischer Nachkommenzahl, ein Vorfahr."""
    return Fraction(math.comb(2 * n - 2, n - 1), n * 2 ** (2 * n - 1))


def chi_quadrat_ok(zaehler, erwartet, R):
    """Chi-Quadrat der Zählung gegen die erwartete Verteilung (Zellen mit erwarteter Zahl über 10); wahr, wenn die Summe unter df + 5·sqrt(2 df) + 5 liegt. Gibt (ok, chi, df)."""
    mask = erwartet * R > 10
    chi = float((((zaehler[mask] - erwartet[mask] * R) ** 2) / (erwartet[mask] * R)).sum())
    df = int(mask.sum()) - 1
    return chi < df + 5 * math.sqrt(2 * df) + 5, chi, df
