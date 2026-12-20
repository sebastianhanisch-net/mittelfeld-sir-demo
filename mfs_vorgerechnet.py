"""Eingefrorene Zahlen für große N (3000 und 10 000), die live zu lange dauern: `mfs_vorgerechnet.json`, erzeugt von `tools/vorrechnen.py` (mit `--check` nachgeprüft).

Schlüssel einer Zelle: "<N>|<R0>|<I0>" mit R0 auf eine Stelle (Beispiel "10000|2.0|1"). Fehlt eine Zelle, wurde sie nicht vorgerechnet: die App sagt das, statt zu raten.
Inhalt:
* exakt: je Zelle Gleichung z, Mittel über alle Läufe und je Ausbruchsgrenze θ (in Prozent) [P(Ausbruch), bedingtes Mittel/N, bedingte Streuung/N] aus der exakten Verteilung;
* sim: je Zelle die Endgrößen von 4000 Läufen der Ereignisliste (uint16, base64), Zufalls-Seed fest; wer weniger Läufe wählt, bekommt die ersten;
* leiter: N = 10 000, R0 = 2, I0 = 1 und 5: Ereignisliste, Tau-Leaping und Langevin je Schritt, je θ [Zahl Ausbrüche, Summe Endgröße/N, Summe Endgröße²/N², Summe Schritte der Ausbrüche];
* hybrid: N = 10 000, θ = 10 %, je Schwelle K Gipfelzeit-Abweichung, Streuungsverhältnis, Ereignis- und Lauf-Anteile;
* kurven: Streuung der Gipfelzeit und Gipfel der Mittelkurve (E2) für N = 10 000;
* kritisch: R0 = 1 und R0 = 1 ± N^(−1/3) (exakt, N = 100 bis 30 000).
"""

import base64
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

PFAD = Path(__file__).resolve().parent / "mfs_vorgerechnet.json"


def schluessel(n: int, r0: float, i0: int) -> str:
    return f"{int(n)}|{float(r0):.1f}|{int(i0)}"


@lru_cache(maxsize=1)
def daten() -> dict:
    with open(PFAD, encoding="utf-8") as f:
        return json.load(f)


def exakt(n: int, r0: float, i0: int):
    """Wörterbuch {z, mean_alle, theta: {"2": [p_out, mean/N, sd/N] oder None, …}} oder None, wenn die Zelle fehlt."""
    return daten()["exakt"].get(schluessel(n, r0, i0))


def sim_endgroessen(n: int, r0: float, i0: int, laeufe: int):
    """Die ersten `laeufe` Endgrößen (ganze Zahlen) der eingefrorenen Simulation oder None."""
    z = daten()["sim"].get(schluessel(n, r0, i0))
    if z is None:
        return None
    arr = np.frombuffer(base64.b64decode(z), dtype="<u2").astype(np.int64)
    return arr[: int(laeufe)]


def kurven(n: int, r0: float, i0: int):
    return daten()["kurven"].get(schluessel(n, r0, i0))


def leiter(n: int, r0: float, i0: int):
    return daten()["leiter"].get(schluessel(n, r0, i0))


def hybrid(n: int, r0: float, i0: int):
    return daten()["hybrid"].get(schluessel(n, r0, i0))


def kritisch():
    return daten()["kritisch"]


def meta() -> dict:
    return daten()["meta"]
