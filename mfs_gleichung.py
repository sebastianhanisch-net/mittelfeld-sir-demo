"""Die Gleichung für den Mittelwert („Mittelfeld“) und ihre einfachen Folgerungen.

Gleichung (Anteile, Zeit in Genesungsdauern, R0 = Kontaktrate / Genesungsrate): ds/dt = −R0·s·i, di/dt = R0·s·i − i, Anfang i0 = I0/N, s0 = 1 − i0.
Endanteil z = 1 − (1 − i0)·exp(−R0·z) (größte Lösung). Gipfelhöhe bei i0 → 0: 1 − (1 + ln R0)/R0.
Hybrid-Fortsetzung: ab einem Zustand (s, i) läuft die Gleichung weiter; Erhaltungsgröße i + s − ln(s)/R0.
`math.exp`, `math.log`, `numpy.log` und `numpy.exp` kommen hier aus der C-Bibliothek des Systems: Ergebnisse der Gleichung gelten auf 1e-12 genau, nicht bitgleich
(die Läufe selbst, ihre Endgrößen, hängen nicht davon ab).
"""

import math

import numpy as np


def endanteil(R0: float, i0: float) -> float:
    """Größte Lösung z von z = 1 − (1 − i0)·exp(−R0·z), Fixpunktiteration von z = 1 aus (für R0 > 1 und i0 klein; für R0 ≤ 1 ist die Lösung klein, i0 = 0 gibt 0)."""
    z = 1.0
    for _ in range(200000):
        zn = 1.0 - (1.0 - i0) * math.exp(-R0 * z)
        if abs(zn - z) < 1e-15:
            return zn
        z = zn
    return z


def gipfelhoehe(R0: float) -> float:
    """Gipfelhöhe der Gleichung bei i0 → 0: 1 − (1 + ln R0)/R0 (für R0 ≤ 1 gibt es keinen Anstieg: 0)."""
    if R0 <= 1.0:
        return 0.0
    return 1.0 - (1.0 + math.log(R0)) / R0


def gleichung_rk4(R0: float, i0: float, t_end: float, dt: float = 0.01):
    """RK4 der Gleichung auf Anteilen; gibt (t, s, i) zurück."""
    n = int(round(t_end / dt))
    t = np.arange(n + 1) * dt
    s = np.zeros(n + 1)
    i = np.zeros(n + 1)
    s[0], i[0] = 1.0 - i0, i0

    def f(sv, iv):
        inf = R0 * sv * iv
        return -inf, inf - iv

    for k in range(n):
        s1, i1 = f(s[k], i[k])
        s2, i2 = f(s[k] + 0.5 * dt * s1, i[k] + 0.5 * dt * i1)
        s3, i3 = f(s[k] + 0.5 * dt * s2, i[k] + 0.5 * dt * i2)
        s4, i4 = f(s[k] + dt * s3, i[k] + dt * i3)
        s[k + 1] = s[k] + dt * (s1 + 2 * s2 + 2 * s3 + s4) / 6
        i[k + 1] = i[k] + dt * (i1 + 2 * i2 + 2 * i3 + i4) / 6
    return t, s, i


def gipfel_der_gleichung(R0: float, i0: float, t_end: float = 120.0, dt: float = 0.01):
    """(Gipfelzeit, Gipfelhöhe) der Gleichung: RK4, Parabel um das größte Gitter-Maximum."""
    t, _, i = gleichung_rk4(R0, i0, t_end, dt)
    k = int(np.argmax(i))
    if k == 0 or k == len(i) - 1:
        return float(t[k]), float(i[k])
    y0, y1, y2 = i[k - 1], i[k], i[k + 1]
    d = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / d
    return float(t[k] + dt * off), float(y1 - 0.25 * (y0 - y2) * off)


# ------------------------------------------------------------------ Hybrid: Gleichung ab einem Schaltzustand
_GLX, _GLW = np.polynomial.legendre.leggauss(96)


def hybrid_gipfelzeit(R0: float, s_sw, i_sw):
    """Zeit vom Schaltzustand (s_sw, i_sw) bis zum Gipfel der Gleichung (di/dt = 0 bei s = 1/R0); Quadratur in x = ln s. Liegt der Gipfel schon hinter dem Zustand (s ≤ 1/R0): 0."""
    s_sw = np.asarray(s_sw, dtype=float)
    i_sw = np.asarray(i_sw, dtype=float)
    sstar = 1.0 / R0
    xb = np.log(s_sw)
    D = xb - np.log(np.minimum(sstar, s_sw))
    m = np.maximum(s_sw - sstar, 1e-12)
    c = i_sw / m
    V = np.log1p(D / c)
    v = 0.5 * V[..., None] * (_GLX + 1.0)
    d = c[..., None] * np.expm1(v)
    s = np.exp(xb[..., None] - d)
    i = i_sw[..., None] - (s - s_sw[..., None]) + np.log(s / s_sw[..., None]) / R0
    integ = ((_GLW * 0.5 * V[..., None]) * c[..., None] * np.exp(v) / (R0 * i)).sum(axis=-1)
    return np.where(s_sw > sstar, integ, 0.0)


def hybrid_endanteil(R0: float, s_sw, i_sw):
    """Endanteil 1 − s_∞ der Gleichung ab (s_sw, i_sw): s_∞ = s_sw·exp(−R0·(s_sw + i_sw − s_∞)), Fixpunktiteration von 0 aus."""
    s_sw = np.asarray(s_sw, dtype=float)
    i_sw = np.asarray(i_sw, dtype=float)
    x = np.zeros_like(s_sw)
    for _ in range(5000):
        xn = s_sw * np.exp(-R0 * (s_sw + i_sw - x))
        if np.max(np.abs(xn - x)) < 1e-15:
            x = xn
            break
        x = xn
    return 1.0 - x


def euler_endanteil(R0: float, i0: float, tau: float, t_ende: float = 200.0) -> float:
    """Endanteil des expliziten Euler der Gleichung mit Schritt tau (der Fehler gegen `endanteil` wächst ∝ tau)."""
    s, i = 1.0 - i0, i0
    for _ in range(int(round(t_ende / tau))):
        inf = R0 * s * i * tau
        s, i = s - inf, i + inf - i * tau
    return 1.0 - s
