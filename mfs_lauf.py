"""Die Agenten: Ereignisliste (exakte Simulation des Modells aus `mfs_kette.py`), viele Läufe zugleich mit numpy.

* `endgroessen`: nur Endgröße und Ereigniszahl; der Ereignistyp wird ohne Logarithmus entschieden (u·(x + 1) < x), die Endgrößen sind auf jeder Plattform bitgleich.
* `ereignislauf`: dazu die Zeitachse (Logarithmus `vln`), Gipfelhöhe und Gipfelzeit, Schaltzustände bei absoluten Schwellen (für den Hybrid) und auf Wunsch die Kurven I(t)
  auf einem festen Zeitgitter. Zähleinheit: ein Ereignis (Infektion oder Genesung) je Schleifenschritt und Lauf.
Der Lauf a bekommt die Zähler a·STRIDE + 1, a·STRIDE + 2 …; die Läufe sind damit unabhängig davon, wie viele andere mitrechnen.
"""

import numpy as np

from mfs_zufall import STRIDE_EREIGNIS, gleichverteilt, vln


def endgroessen(seed: int, N: int, R0: float, I0: int, R: int):
    """R Läufe zugleich; gibt (Endgröße je Lauf, Zahl der Ereignisse je Lauf) als ganzzahlige Felder."""
    final = np.zeros(R, dtype=np.int64)
    nev = np.zeros(R, dtype=np.int64)
    a = np.arange(R, dtype=np.int64)
    S = np.full(R, N - I0, dtype=np.int64)
    I = np.full(R, I0, dtype=np.int64)
    k = 0
    while a.size:
        k += 1
        u = gleichverteilt(seed, a.astype(np.uint64) * np.uint64(STRIDE_EREIGNIS) + np.uint64(k))
        x = R0 * S / N
        inf = (u * (x + 1.0) < x).astype(np.int64)
        S = S - inf
        I = I + 2 * inf - 1
        fertig = I == 0
        if fertig.any():
            ad = a[fertig]
            final[ad] = (N - S)[fertig]
            nev[ad] = k
            keep = ~fertig
            a, S, I = a[keep], S[keep], I[keep]
    return final, nev


def ereignislauf(seed: int, N: int, R0: float, I0: int, R: int, schwellen=(), gitter=None):
    """R Läufe zugleich mit Zeitachse. Rückgabe (Wörterbuch):
    final, nev (Ereignisse je Lauf), tpk (Zeit des ersten Maximums von I), imax (Gipfelhöhe in Infizierten);
    je Schwelle j (absolut, in Infizierten) beim ersten Erreichen von I ≥ Schwelle: swt (Zeit; nan, wenn nie), sw_s (S), sw_k (Zahl der Ereignisse bis dahin; −1, wenn nie);
    ist I0 ≥ Schwelle, gilt der Anfangszustand (Zeit 0, k = 0);
    kurven (R × Gitter, Infizierte; nur wenn `gitter` gegeben): I zur Zeit gitter[g], Läufe, die vorher enden, haben 0."""
    schwellen = [int(t) for t in schwellen]
    T = len(schwellen)
    final = np.zeros(R, dtype=np.int64)
    nev = np.zeros(R, dtype=np.int64)
    tpk_o = np.zeros(R)
    imax_o = np.zeros(R, dtype=np.int64)
    swt = np.full((T, R), np.nan)
    sw_s = np.full((T, R), -1, dtype=np.int64)
    sw_k = np.full((T, R), -1, dtype=np.int64)
    for j, s in enumerate(schwellen):
        if I0 >= s:
            swt[j, :] = 0.0
            sw_s[j, :] = N - I0
            sw_k[j, :] = 0
    if gitter is not None:
        gitter = np.asarray(gitter, dtype=float)
        G = len(gitter)
        kurven = np.zeros((R, G), dtype=np.int32)
    a = np.arange(R, dtype=np.int64)
    S = np.full(R, N - I0, dtype=np.int64)
    I = np.full(R, I0, dtype=np.int64)
    t = np.zeros(R)
    imax = I.copy()
    tpk = np.zeros(R)
    gi = np.zeros(R, dtype=np.int64)
    k = 0
    while a.size:
        k += 1
        c1 = a.astype(np.uint64) * np.uint64(STRIDE_EREIGNIS) + np.uint64(2 * k - 1)
        u = gleichverteilt(seed, c1)
        u2 = gleichverteilt(seed, c1 + np.uint64(1))
        x = R0 * S / N
        t_neu = t + (-vln(1.0 - u2)) / (I * (x + 1.0))
        if gitter is not None:
            while True:
                ok = gi < G
                cond = ok & (gitter[np.minimum(gi, G - 1)] < t_neu)
                if not cond.any():
                    break
                idx = np.nonzero(cond)[0]
                kurven[a[idx], gi[idx]] = I[idx]
                gi[idx] += 1
        t = t_neu
        inf = (u * (x + 1.0) < x).astype(np.int64)
        S = S - inf
        I = I + 2 * inf - 1
        hoch = I > imax
        imax = np.where(hoch, I, imax)
        tpk = np.where(hoch, t, tpk)
        for j in range(T):
            neu = (I >= schwellen[j]) & np.isnan(swt[j, a])
            if neu.any():
                aj = a[neu]
                swt[j, aj] = t[neu]
                sw_s[j, aj] = S[neu]
                sw_k[j, aj] = k
        fertig = I == 0
        if fertig.any():
            ad = a[fertig]
            final[ad] = (N - S)[fertig]
            nev[ad] = k
            tpk_o[ad] = tpk[fertig]
            imax_o[ad] = imax[fertig]
            keep = ~fertig
            a, S, I, t, imax, tpk, gi = a[keep], S[keep], I[keep], t[keep], imax[keep], tpk[keep], gi[keep]
    out = dict(final=final, nev=nev, tpk=tpk_o, imax=imax_o, swt=swt, sw_s=sw_s, sw_k=sw_k)
    if gitter is not None:
        out["kurven"] = kurven
    return out
