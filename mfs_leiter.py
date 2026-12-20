"""Die Leiter der Verfahren: Tau-Leaping und chemische Langevin-Gleichung, dazu die Aussterbe-Rechnung für Tau-Leaping (Skellam).

* Tau-Leaping: in jedem Schritt der Länge tau werden Infektionen ~ Poisson(R0·S·I/N·tau) und Genesungen ~ Poisson(I·tau) gezogen. Kappung: Infektionen höchstens S,
  I nicht unter 0 (`kappungen` zählt, wie oft I ≥ 5 unter 0 fiel). Die Poisson-Zahlen kommen durch Inversion aus gleichverteilten Zahlen (scipy.special, lazy importiert).
* Langevin: S und I als Zahlen mit Rauschen, Euler-Maruyama mit Schritt dt; Absorptionsregel „I ≤ 0“ (`regel = "null"`) oder „I < 1“ (`"eins"`).
Zähleinheit: Schritte (nicht Ereignisse, nicht Wanduhr); ein Tau-Leap-Schritt zieht zwei Poisson-Zahlen.
"""

import math

import numpy as np

from mfs_zufall import STRIDE_SCHRITT, gleichverteilt, normalpaar


def poisson_inversion(u, mu):
    """Poisson(mu) durch Inversion: kleinstes k mit F(k) ≥ u (scipy.special.pdtr, Startwert aus der Cornish-Fisher-Näherung). mu = 0 gibt 0."""
    from scipy import special

    u = np.asarray(u, dtype=float)
    mu = np.asarray(mu, dtype=float)
    out = np.zeros(u.shape, dtype=np.int64)
    pos = mu > 0
    if not pos.any():
        return out
    uu = np.clip(u[pos], 1e-300, 1.0 - 1.1e-16)
    m = mu[pos]
    z = special.ndtri(uu)
    k = np.maximum(np.floor(m + np.sqrt(m) * z + (z * z - 1.0) / 6.0 + 0.5), 0.0)
    for _ in range(1000):
        zu = special.pdtr(k, m) < uu
        if not zu.any():
            break
        k = k + zu
    for _ in range(1000):
        zd = (k > 0) & (special.pdtr(np.maximum(k - 1.0, 0.0), m) >= uu)
        if not zd.any():
            break
        k = k - zd
    out[pos] = k.astype(np.int64)
    return out


def tau_leaping(seed: int, N: int, R0: float, I0: int, R: int, tau: float, tmax: float = 400.0):
    """R Läufe zugleich. Gibt (Endgröße, Schritte je Lauf, Kappungen bei I ≥ 5 je Lauf) zurück; ein Lauf endet bei I = 0 oder nach tmax."""
    final = np.zeros(R, dtype=np.int64)
    schritte = np.zeros(R, dtype=np.int64)
    kapp_o = np.zeros(R, dtype=np.int64)
    a = np.arange(R, dtype=np.int64)
    S = np.full(R, N - I0, dtype=np.int64)
    I = np.full(R, I0, dtype=np.int64)
    kapp = np.zeros(R, dtype=np.int64)
    kmax = int(round(tmax / tau))
    k = 0
    while a.size:
        k += 1
        c1 = a.astype(np.uint64) * np.uint64(STRIDE_SCHRITT) + np.uint64(2 * k - 1)
        ni = poisson_inversion(gleichverteilt(seed, c1), R0 * S * I / N * tau)
        nr = poisson_inversion(gleichverteilt(seed, c1 + np.uint64(1)), I * tau)
        ni = np.where(ni > S, S, ni)
        neu = I + ni - nr
        unter = neu < 0
        kapp = kapp + (unter & (I >= 5))
        S = S - ni
        I = np.where(unter, 0, neu)
        fertig = (I == 0) | (k >= kmax)
        if fertig.any():
            ad = a[fertig]
            final[ad] = (N - S)[fertig]
            schritte[ad] = k
            kapp_o[ad] = kapp[fertig]
            keep = ~fertig
            a, S, I, kapp = a[keep], S[keep], I[keep], kapp[keep]
    return final, schritte, kapp_o


def langevin(seed: int, N: int, R0: float, I0: int, R: int, dt: float, tmax: float = 400.0, regel: str = "null"):
    """R Läufe zugleich (chemische Langevin-Gleichung, Euler-Maruyama). Gibt (Endgröße als Zahl, Schritte je Lauf) zurück."""
    if regel not in ("null", "eins"):
        raise ValueError("regel muss 'null' oder 'eins' sein")
    final = np.zeros(R)
    schritte = np.zeros(R, dtype=np.int64)
    a = np.arange(R, dtype=np.int64)
    S = np.full(R, float(N - I0))
    I = np.full(R, float(I0))
    kmax = int(round(tmax / dt))
    wd = math.sqrt(dt)
    k = 0
    while a.size:
        k += 1
        c1 = a.astype(np.uint64) * np.uint64(STRIDE_SCHRITT) + np.uint64(2 * k - 1)
        z1, z2 = normalpaar(gleichverteilt(seed, c1), gleichverteilt(seed, c1 + np.uint64(1)))
        ra = R0 * S * I / N
        dinf = ra * dt + np.sqrt(ra) * wd * z1
        drec = I * dt + np.sqrt(I) * wd * z2
        S = np.maximum(S - dinf, 0.0)
        I = np.maximum(I + dinf - drec, 0.0)
        if regel == "eins":
            I = np.where(I < 1.0, 0.0, I)
        fertig = (I <= 0.0) | (k >= kmax)
        if fertig.any():
            ad = a[fertig]
            final[ad] = (N - S)[fertig]
            schritte[ad] = k
            keep = ~fertig
            a, S, I = a[keep], S[keep], I[keep]
    return final, schritte


def _poisson_pmf(mu: float, K: int) -> np.ndarray:
    k = np.arange(K + 1)
    return np.exp(-mu + k * math.log(mu) - np.array([math.lgamma(x + 1.0) for x in k]))


def skellam_aussterben(R0: float, tau: float, I0: int, M: int = 250) -> float:
    """Aussterbewahrscheinlichkeit der Tau-Leap-Kette in der linearen Frühphase (S = N): Schritt X = Poisson(R0·tau·I) − Poisson(tau·I) bei I = 1 … M (darüber gilt
    als überlebt); lineares System (1 − P)·h = r. Zweiter Rechenweg zur Simulation. Grenzwert tau → 0: (1/R0)^I0."""
    P = np.zeros((M, M))
    pab = np.zeros(M)
    for I in range(1, M + 1):
        m1, m2 = R0 * tau * I, tau * I
        K1 = int(m1 + 12 * math.sqrt(m1) + 40)
        K2 = int(m2 + 12 * math.sqrt(m2) + 40)
        cc = np.correlate(_poisson_pmf(m1, K1), _poisson_pmf(m2, K2), "full")
        for d in range(-K2, K1 + 1):
            j = I + d
            if j <= 0:
                pab[I - 1] += cc[d + K2]
            elif j <= M:
                P[I - 1, j - 1] += cc[d + K2]
    h = np.linalg.solve(np.eye(M) - P, pab)
    return float(h[I0 - 1])
