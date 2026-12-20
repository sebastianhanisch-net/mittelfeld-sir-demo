"""Vektorisierte Zufallszahlen für viele Läufe zugleich: SplitMix64 zählerbasiert, dazu Logarithmus und Kosinus aus Grundrechenarten.

`mfs_rng.py` ist die unveränderte skalare Vorlage (SplitMix64, `exact_log`, `exact_cos` mit `decimal`). Für tausende Läufe zugleich ist sie zu langsam,
deshalb stehen hier dieselben Zahlen vektorisiert:
* `gleichverteilt(seed, zaehler)`: der k-te Aufruf von `SplitMix64(seed).random()` (k ab 1) ist `gleichverteilt(seed, k)`, bitgleich auf jeder Plattform.
  Lauf a bekommt die Zähler a·STRIDE + 1, a·STRIDE + 2, …: die Zufallszahlen eines Laufs hängen nicht davon ab, wie viele andere Läufe mitrechnen.
* `vln` (Logarithmus) und `vcos` (Kosinus) nach den Verfahren der Bibliothek fdlibm, nur Grundrechenarten, `frexp`, `ldexp`: nach IEEE 754 auf jeder
  Plattform gleich gerundet, höchstens 1 bis 2 ulp neben `exact_log` bzw. `exact_cos` (tests/test_zufall.py). `numpy.log` und `numpy.cos` stehen im Kern nicht.
"""

import numpy as np

MASK = (1 << 64) - 1
STRIDE_EREIGNIS = 1 << 22   # Zähler je Lauf in der Ereignisliste (höchstens 2·N Ereignisse, zwei Zahlen je Ereignis)
STRIDE_SCHRITT = 1 << 17    # Zähler je Lauf bei Tau-Leaping und Langevin (höchstens tmax/tau = 40 000 Schritte, zwei Zahlen je Schritt)

_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_GOLD_INT = 0x9E3779B97F4A7C15


def mix64(z):
    """SplitMix64-Mischfunktion auf einem uint64-Array (Überläufe sind gewollt)."""
    z = np.asarray(z, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
        return z ^ (z >> np.uint64(31))


def gleichverteilt(seed: int, zaehler):
    """Gleichverteilt in [0, 1) mit 53 Bit; `zaehler` ganzzahlig ab 1."""
    c = np.asarray(zaehler, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = np.uint64(int(seed) & MASK) + c * _GOLD
    return (mix64(z) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def abgeleiteter_seed(basis: int, *marken: int) -> int:
    """Ein unabhängiger Zufalls-Seed je Zelle aus einem Basis-Zufalls-Seed und ganzzahligen Marken (N, R0·10, I0, …)."""
    z = int(basis) & MASK
    for m in marken:
        z = int(mix64(np.uint64((z + (int(m) + 1) * _GOLD_INT) & MASK)))
    return z


# ---------------------------------------------------------------------- Funktionen aus Grundrechenarten (Verfahren nach fdlibm)

_LN2_HI = 6.93147180369123816490e-01
_LN2_LO = 1.90821492927058770002e-10
_LG = (6.666666666666735130e-01, 3.999999999940941908e-01, 2.857142874366239149e-01, 2.222219843214978396e-01,
       1.818357216161805012e-01, 1.531383769920937332e-01, 1.479819860511658591e-01)
_WURZEL_HALB = 0.7071067811865476


def vln(x):
    """Natürlicher Logarithmus für x > 0 (Feld)."""
    m, e = np.frexp(np.asarray(x, dtype=np.float64))
    klein = m < _WURZEL_HALB
    m = np.where(klein, 2.0 * m, m)
    k = (e - klein).astype(np.float64)
    f = m - 1.0
    s = f / (2.0 + f)
    z = s * s
    w = z * z
    t1 = w * (_LG[1] + w * (_LG[3] + w * _LG[5]))
    t2 = z * (_LG[0] + w * (_LG[2] + w * (_LG[4] + w * _LG[6])))
    r = t2 + t1
    hfsq = 0.5 * f * f
    return k * _LN2_HI - ((hfsq - (s * (hfsq + r) + k * _LN2_LO)) - f)


_PIO2_1 = 1.57079632673412561417e+00
_PIO2_2 = 6.07710050630396597660e-11
_PIO2_2T = 2.02226624879595063154e-21
_INV_PIO2 = 6.36619772367581382433e-01
_C = (4.16666666666666019037e-02, -1.38888888888741095749e-03, 2.48015872894767294178e-05, -2.75573143513906633035e-07,
      2.08757232129817482790e-09, -1.13596475577881948265e-11)
_S = (-1.66666666666666324348e-01, 8.33333333332248946124e-03, -1.98412698298579493134e-04, 2.75573137070700676789e-06,
      -2.50507602534068634195e-08, 1.58969099521155010221e-10)


def vcos(x):
    """Kosinus für 0 <= x < 7 (Feld; Argument in Viertelkreise zerlegt, dann Polynome auf [-pi/4, pi/4])."""
    x = np.asarray(x, dtype=np.float64)
    n = np.floor(x * _INV_PIO2 + 0.5)
    t = x - n * _PIO2_1
    w = n * _PIO2_2
    r = t - w
    w = n * _PIO2_2T - ((t - r) - w)
    y0 = r - w
    y1 = (r - y0) - w
    z = y0 * y0
    rc = z * (_C[0] + z * (_C[1] + z * (_C[2] + z * (_C[3] + z * (_C[4] + z * _C[5])))))
    hz = 0.5 * z
    eins = 1.0 - hz
    kos = eins + (((1.0 - eins) - hz) + (z * rc - y0 * y1))
    v = z * y0
    rs = _S[1] + z * (_S[2] + z * (_S[3] + z * (_S[4] + z * _S[5])))
    sin = y0 - ((z * (0.5 * y1 - v * rs) - y1) - v * _S[0])
    q = n.astype(np.int64) % 4
    return np.where(q == 0, kos, np.where(q == 1, -sin, np.where(q == 2, -kos, sin)))


def vsin(x):
    """Sinus für 0 <= x < 2π + π/2 über sin x = cos(|x - π/2|) (der Kosinus ist gerade; |x - π/2| < 7)."""
    return vcos(np.abs(np.asarray(x, dtype=np.float64) - 0.5 * np.pi))


def normalpaar(u1, u2):
    """Zwei unabhängige Standardnormalzahlen je Paar (u1, u2) (Box-Muller, plattformfest)."""
    r = np.sqrt(-2.0 * vln(np.maximum(1.0 - np.asarray(u1, dtype=np.float64), 1e-300)))
    w = 2.0 * np.pi * np.asarray(u2, dtype=np.float64)
    return r * vcos(w), r * vsin(w)
