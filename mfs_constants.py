"""Konstanten: Regler-Optionen (feste Auswahlfelder), Grenzen der Live-Rechnung, Farben, Presets.

Alle Regler sind Auswahlregler mit festen Werten, weil große N nur vorgerechnet (eingefroren, `mfs_vorgerechnet.json`) vorliegen: N, R0, I0 sind dieselben
Werte wie in den eingefrorenen Zellen. Live gerechnet wird bis N = N_LIVE_MAX.
"""

# ---------------------------------------------------------------- Regler-Optionen
N_OPTIONEN = (100, 200, 300, 500, 1000, 3000, 10000)
N_LIVE_MAX = 1000                       # darüber nur eingefroren; exakte Verteilung ∝ N² (N = 1000: etwa 0,12 s lokal, Annahme Cloud: 3- bis 5-mal so lang)
N_EINGEFROREN = (3000, 10000)
R0_OPTIONEN = (1.1, 1.2, 1.5, 2.0, 3.0)
I0_OPTIONEN = (1, 2, 5, 10, 20, 100)
THETA_OPTIONEN = (2, 5, 10, 20, 30)     # Ausbruchsgrenze in Prozent von N
LAEUFE_OPTIONEN = (30, 100, 300, 1000, 2000)   # E1: Simulationsläufe (live Ereignisliste: höchstens 2000 Läufe bei N ≤ 1000, etwa 1,6·10^6 Ereignisse je 1000 Läufe)
TOLERANZ_OPTIONEN = (0.5, 1.0, 2.0, 5.0)       # in Prozent der Gleichung
KURVEN_OPTIONEN = (10, 20, 40, 60)
UHR_OPTIONEN = ("fest", "ausgerichtet")   # „ausgerichtet“ = am Anstieg ausgerichtet (Uhr bei 5 % N auf null)
TAU_OPTIONEN = (0.01, 0.05, 0.2, 0.5)
E3_LAEUFE_OPTIONEN = (100, 300, 1000)
K_OPTIONEN = (5, 10, 20, 30, 50, 80, 100, 150, 200)
SEED_MAX, DEFAULT_SEED = 999999, 2026

DEFAULTS = dict(n=1000, r0=2.0, i0=1, theta=10, seed=DEFAULT_SEED, laeufe=1000, toleranz=1.0, kurven=40, uhr="fest", tau=0.2, e3_laeufe=300, k=50)

# ---------------------------------------------------------------- Rechenbudgets (live, Ziel höchstens 10 s je Klick auf Streamlit Cloud; lokale Wanduhr mal 3 bis 5 ist die Annahme; eine Prüfung maß lokal im schlimmsten Fall etwa 5 bis 6 s, also kann der Server darüber liegen)
E3_SCHRITTE_MAX = 100_000               # Tau-Leaping-Schritte (und ebenso Langevin-Schritte) je Verfahren und Klick (Läufe aller Verfahren zusammen etwa 2·10^5 Schritte; gemessen etwa 8 µs je Schritt lokal)
E3_PILOT = 30                           # Pilotläufe, aus deren mittleren Schritten die Läufezahl gekürzt wird (die Läufe sind je Lauf-Nummer unabhängig: der Pilot ist der Anfang des echten Laufs)
E4_LAEUFE = 400                         # Hybrid live: Läufe bei N ≤ 1000
KURVEN_GITTER = 800                     # Zeitpunkte je Kurve (E2)
BOOTSTRAP = 200                         # Wiederholungen für die Streuung des Gipfels der Mittelkurve (E2)
AUSGERICHTET_ANTEIL = 0.05              # E2: „am Anstieg ausgerichtet“ = Uhr bei 5 % N auf null

# ---------------------------------------------------------------- Farben
COLOR_GLEICHUNG = "#2F6B65"
COLOR_AGENTEN = "#c0504d"
COLOR_EXAKT = "#4c78a8"
COLOR_GRAU = "rgba(150,150,150,0.55)"
COLOR_BAND = "rgba(76,120,168,0.18)"

# ---------------------------------------------------------------- Presets (Schlüssel gleich den Reglern in mfs_presets.PRESET_KEYS; fehlt einer, gilt der Standard)
PRESETS = {
    "Ausgangslage: R0 = 2, N = 1000": {},
    "Zu klein: N = 100, 30 Läufe": {"n": 100, "laeufe": 30},
    "Unterschied nicht sichtbar: N = 10 000": {"n": 10000, "laeufe": 2000},
    "Kaum Ansteckung: R0 = 1,1": {"r0": 1.1},
    "Starke Ansteckung: R0 = 3": {"r0": 3.0},
    "Viele Anfangsinfizierte: I0 = 20": {"i0": 20},
    "Feiner Schritt: τ = 0,01": {"tau": 0.01},
}
PRESET_HELP = {
    "Ausgangslage: R0 = 2, N = 1000": "N = 1000, R0 = 2, ein Anfangsinfizierter, Ausbruchsgrenze 10 % von N, 1000 Läufe, Toleranz 1 %: Die Gleichung genügt für jede Ausbruchsgrenze (größter exakter Unterschied 0,55 %); der Unterschied ist mit 1000 Läufen nicht sichtbar (sichtbar ab etwa 2200).",
    "Zu klein: N = 100, 30 Läufe": "N = 100, R0 = 2, 30 Läufe: Der Unterschied zur Gleichung ist groß (5,96 % der Gleichung): sie genügt nicht, aber mit 30 Läufen ist er nicht zu sehen (sichtbar ab etwa 100 Läufen).",
    "Unterschied nicht sichtbar: N = 10 000": "N = 10 000 (vorgerechnet), R0 = 2, 2000 Läufe: Der Unterschied ist winzig (0,02 % der Gleichung) und mit 2000 Läufen nicht zu sehen (sichtbar ab etwa 21.700); die Gleichung genügt.",
    "Kaum Ansteckung: R0 = 1,1": "R0 = 1,1 bei N = 1000: Die Gleichung genügt nicht (27,6 % bei θ = 10 %), und der Unterschied wechselt mit der Ausbruchsgrenze das Vorzeichen (θ = 2 %: −18,6 %).",
    "Starke Ansteckung: R0 = 3": "R0 = 3 bei N = 1000: Die Gleichung genügt für jede Ausbruchsgrenze, der exakte Unterschied ist höchstens 0,07 % der Gleichung.",
    "Viele Anfangsinfizierte: I0 = 20": "I0 = 20 bei N = 1000: Die Streuung der Gipfelzeit der Läufe ist deutlich kleiner als bei einem Anfangsinfizierten (Experiment 2).",
    "Feiner Schritt: τ = 0,01": "Schritt τ = 0,01 bei N = 1000: Der Fehler von Tau-Leaping und Langevin ist mit den erlaubten Läufen nicht von null zu trennen (Experiment 3; das sagt etwas über die Läufezahl, nicht über das Verfahren); Euler der Gleichung hat noch 5,6·10⁻⁴.",
}
