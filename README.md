# Gut durchmischt: Gleichung gegen Agenten – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-mittelfeld-sir-demo.streamlit.app/)**

Erste Demo der Linie **„Mittelfeld gegen Agenten“** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“ (die Linie wird erst vollständig veröffentlicht). **Mittelfeld** heißt hier: Statt jeden der N Agenten einzeln zu verfolgen, rechnet man **eine einzige Gleichung für den Mittelwert**. Hier ist es der Anteil z, der sich in einer gut durchmischten Gruppe am Ende einer Epidemie angesteckt hat: z = 1 − (1 − I0/N)·exp(−R0·z), mit der Reproduktionszahl R0 und I0 Anfangsinfizierten. (Das Wort hat nichts mit dem Stellplatzfeld der Demo `hof-disposition-erklaert` zu tun.) Die Demo stellt der Gleichung die **exakte Wahrheit** gegenüber, die ganze Verteilung der Endgröße bei N Agenten ohne Zufall gerechnet, und die Agenten-Simulation, die man sonst dafür nähme.

## Warum dieses Problem

Eine Gleichung für den Mittelwert ist billig, eine Agenten-Simulation teuer; ob die Gleichung genügt, entscheidet man oft an einer Simulation mit wenigen Läufen. Dann hängt das Urteil am Zufall: Mit wenigen Läufen sieht man auch große Unterschiede nicht, mit sehr vielen sieht man winzige. Die Kernfrage der Demo: **Wann genügt die Gleichung für das Mittel der Agenten, und wie viele Läufe braucht man, um einen Unterschied überhaupt zu sehen?** Das Urteil „genügt“ hängt hier nur am **exakten** Unterschied (nie an der Läufezahl); die Läufezahl entscheidet nur über das Wort „sichtbar“.

## Modell

Zeitstetiges SIR auf N gut durchmischten Agenten: Jedes Paar „angesteckt – gesund“ steckt mit der Rate R0/N an, jeder Angesteckte genest mit der Rate 1 (Zeit in Genesungsdauern, Ansteckungs- und Genesungszeiten exponentialverteilt), I0 Agenten sind anfangs angesteckt. **Endgröße** = Zahl aller, die sich je angesteckt haben (die Anfangsinfizierten zählen mit). **Ausbruch** = Lauf mit Endgröße ≥ θ·N (θ ∈ {2, 5, 10, 20, 30} %, Voreinstellung 10 %). Gemessen wird das **Mittel der Endgröße im Ausbruch**, geteilt durch N, gegen die Gleichung. Die Formeln stehen im Expander „📐 Mathematische Formulierung“ der App (mit Lesehilfe und Symboltabelle); Verzweigung, Aussterben und Netze behandeln andere Demos.

## Methodik

* **Exakt:** Zeilenrekursion über die eingebettete Kette der Zustände (Gesunde, Angesteckte), Aufwand ∝ N²; die ganze Verteilung der Endgröße. Live bis N = 1.000 (reines Python), N = 3.000 und 10.000 vorgerechnet (`mfs_vorgerechnet.json`, erzeugt von `tools/vorrechnen.py` mit `--check`).
* **Simulation:** Ereignisliste (jede Ansteckung und jede Genesung einzeln), viele Läufe zugleich mit numpy, eigene Zufallsquelle SplitMix64 mit dem Zufalls-Seed der Seitenleiste (auf jeder Plattform dieselben Zahlen).
* **Vier Experimente** (App): 1. Gleichung gegen Agenten, mit „Fehler gegen N“; 2. ein Lauf gegen die Mittelkurve; 3. die Leiter Ereignisliste – Tau-Leaping – Langevin, mit dem Euler-Verfahren der Gleichung als Maßstab; 4. Hybrid mit absoluter Schwelle K (Ereignis für Ereignis bis K gleichzeitig Angesteckte, danach die Gleichung); dazu ein Absatz zu R0 = 1.
* **Sichtbar:** Der exakte Fehler ist größer als 2 Standardfehler des Simulationsmittels bei der gewählten Läufezahl. **Nötige Läufe:** (2·Streuung/|Fehler|)² / P(Ausbruch), alle Läufe gezählt.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stehen mit ihrer Voraussetzung im selben Satz; `tests/test_claims.py` rechnet jede nach (Spalte „Quelle“). „Exakt“ heißt: aus der exakten Verteilung, ohne Zufall.

| Frage | Befund |
|---|---|
| Wie groß ist der Unterschied der Gleichung zum Mittel im Ausbruch? (exakt; R0 = 2, I0 = 1, θ = 10 %) | N = 100: -5,96 %, N = 300: -0,95 %, N = 1.000: -0,22 %, N = 3.000: -0,07 %, N = 10.000: -0,02 % der Gleichung. Der Agenten-Mittelwert liegt bei diesen fünf N unter der Gleichung. |
| Hängt das an der Ausbruchsgrenze θ? (exakt; R0 = 2, I0 = 1) | Größter Unterschied über θ = 2 bis 30 %: N = 100: 28,51 %, N = 300: 7,05 %, N = 1.000: 0,55 % der Gleichung. Bei N = 1.000 genügt die Gleichung mit 1 % Toleranz für jede dieser Grenzen. |
| Wie fällt der Fehler mit N? (exakt; R0 = 2, I0 = 1, θ = 10 %, N = 3.000 auf N = 10.000) | Fehler des Mittels: Steigung -1,00 (doppeltlogarithmisch), Streuung je Lauf: Steigung -0,50; zwischen diesen beiden N fällt der Fehler wie 1/N, die Streuung wie N^(−1/2). Bei kleineren N ist die Steigung des Fehlers steiler (N = 100 auf 300: -1,67, N = 300 auf 1.000: -1,20, N = 1.000 auf 3.000: -1,01); „wie 1/N“ gilt erst für große N. |
| Ab wie vielen Läufen ist der Unterschied sichtbar? (exakt; R0 = 2, I0 = 1, θ = 10 %, Fehler = 2 Standardfehler) | N = 100: 100 Läufe, N = 300: 579, N = 1.000: 2.189, N = 3.000: 6.518, N = 10.000: 21.669 Läufe (alle Läufe gezählt, auch die ausgestorbenen). Mit 2.000 Läufen ist der Unterschied bei N = 10.000 nicht sichtbar, die Gleichung genügt trotzdem. |
| Kann die Gleichung genügen und nicht sichtbar sein, und umgekehrt? (R0 = 2, I0 = 1, θ = 10 %) | N = 100 mit 30 Läufen: nicht sichtbar, genügt aber nicht (-5,96 %). N = 1.000 mit 1.000 Läufen: nicht sichtbar, genügt. Das Urteil „genügt“ ändert sich mit der Läufezahl nicht. |
| Wie hängt der Unterschied an R0? (exakt; N = 1.000, I0 = 1, θ = 10 %) | R0 = 1,1: 27,62 % (θ = 2 %: -18,59 %, θ = 30 %: 90,13 %), R0 = 1,2: 0,10 % (θ = 2 %: -23,66 %), R0 = 1,5: -0,99 % (größter Betrag über θ: 5,59 %), R0 = 3: -0,06 % (größter Betrag 0,07 %). Nahe 1 hängt der Unterschied an der Grenze θ und wechselt das Vorzeichen. |
| Stimmt die Simulation mit der exakten Wahrheit? (Messung dieser README; N = 1.000, R0 = 2, I0 = 1, θ = 10 %, 1.000 Läufe, Zufalls-Seed 2026) | Simulationsmittel 0,7942 ± 0,0014 (491 Ausbruchsläufe, Standardfehler) gegen exakt 0,7954 und Gleichung 0,7972. |
| Ist die Mittelkurve so hoch wie ein einzelner Lauf? (Messung dieser README; N = 1.000, R0 = 2, I0 = 1, 40 Ausbruchsläufe, Zufalls-Seed 2026) | Gipfel der Mittelkurve bei fester Uhr 0,1159 ± 0,0061, ein einzelner Lauf im Mittel 0,1648, Gleichung 0,1539; am Anstieg ausgerichtet (Uhr bei 5 % von N auf null) 0,1521 ± 0,0038. Die Zufallsverschiebung des Gipfels macht die Mittelkurve flacher. Der Wert streut mit dem Zufalls-Seed: bei 40 Kurven liegt der Gipfel der Mittelkurve für die Zufalls-Seeds 1 bis 6 zwischen 0,1203 und 0,1411, bei 400 Kurven (Zufalls-Seeds 1 bis 3) zwischen 0,1257 und 0,1287. Die scharfe Zahl 0,1159 ist ein Wert am unteren Rand der Streuung (kleiner als alle sechs Werte der Zufalls-Seeds 1 bis 6); belastbar ist die Richtung (Mittelkurve flacher als ein einzelner Lauf), nicht die vierte Stelle. |
| Wie groß ist der Effekt bei N = 10.000? (vorgerechnet; R0 = 2, I0 = 1, 400 Ausbruchsläufe) | Mittelkurve 0,1263 ± 0,0017, ausgerichtet 0,1534 ± 0,0004, Streuung der Gipfelzeit 1,36 ± 0,05 (Grenzwert für ein Anfangsinfiziertes: 1,28). |
| Streut die Gipfelzeit mit mehr Anfangsinfizierten weniger? (Messung dieser README; N = 1.000, R0 = 2, 40 Ausbruchsläufe, Zufalls-Seed 2026) | I0 = 1: 1,79 ± 0,20, I0 = 20: 0,56 ± 0,06 Genesungsdauern. Das sind Einzelziehungen mit 40 Läufen; mit anderen Zufalls-Seeds (1 bis 6) liegen sie bei I0 = 1 zwischen 1,04 und 2,27, bei I0 = 20 zwischen 0,54 und 0,79. Belastbar ist die Richtung (mit mehr Anfangsinfizierten streut die Gipfelzeit weniger), nicht die zweite Stelle. |
| Wie genau sind Tau-Leaping und Langevin? (vorgerechnet; N = 10.000, R0 = 2, I0 = 1, 4.000 Läufe, Fehler gegen den exakten Mittelwert) | Tau-Leaping: Schritt 0,5: Fehler 3,1·10⁻² (Euler der Gleichung 3,1·10⁻²), Schritt 0,2: 1,2·10⁻² ± 1,9·10⁻⁴ (Euler 1,2·10⁻²), Schritt 0,05: 2,8·10⁻³ ± 2,0·10⁻⁴ (Euler 2,8·10⁻³); bei 0,01 ist der Fehler mit diesen 4.000 Läufen nicht von null zu trennen (Tau-Leaping 3,8·10⁻⁴ ± 2,0·10⁻⁴, Euler 5,6·10⁻⁴); das sagt etwas über die Läufezahl, nicht über das Verfahren: Ein Fehler von der Größe des Euler-Fehlers liegt bei diesem Standardfehler nur knapp über der Schwelle von 2 Standardfehlern. Langevin: 3,1·10⁻² bei Schritt 0,5, 1,2·10⁻² ± 1,9·10⁻⁴ bei 0,2, 3,1·10⁻³ ± 2,1·10⁻⁴ bei 0,05 und 2,8·10⁻⁴ ± 2,0·10⁻⁴ bei 0,01 (nicht von null zu trennen). Bei den Schritten 0,5 bis 0,05 ist der Verfahrensfehler beider von der Größe des Fehlers des Euler-Verfahrens der Gleichung bei demselben Schritt. |
| Was geschieht mit dem Aussterben? (Messung dieser README; N = 1.000, R0 = 2, I0 = 1, Schritt 0,2, 300 Läufe, Zufalls-Seed 2026) | Tau-Leaping: 0,453 der Läufe unter der Ausbruchsgrenze, exakt 0,502; Skellam-Rechnung für die Frühphase 0,448 (Grenzwert 1/R0 = 0,5). |
| Was kostet und verliert der Hybrid? (vorgerechnet; N = 10.000, R0 = 2, I0 = 1, θ = 10 %, 4.000 Läufe, gepaart zur Ereignisliste) | K = 50: Gipfelzeit -0,024 ± 0,008, Streuung der Endgröße 6 % der Ereignisliste, 0,9 % der Ereignisse; K = 200: -0,001 ± 0,006, 13 %, 3,8 %. |
| Gilt das bei N = 1.000 auch? (Messung dieser README; R0 = 2, I0 = 1, θ = 10 %, 400 Läufe, Zufalls-Seed 2026) | K = 50: Gipfelzeit -0,012 ± 0,035, Streuung 22 %, 10,0 % der Ereignisse; die Regel für K ist höchstens die halbe Gipfelhöhe der Gleichung (76 Infizierte bei R0 = 2, 31 bei R0 = 1,5, N = 1.000). |
| Was passiert bei R0 = 1? (exakt; I0 = 1, N = 100 bis 30.000) | Mittel der Endgröße wächst mit lokaler Steigung 0,34 bis 0,36; bei I0 ≈ N^(1/3) liegt das Mittel bei 1,04 bis 1,09 mal N^(2/3), der Median bei 0,78 bis 0,88 mal N^(2/3), die Ränder laufen auseinander (q10/N^(2/3) 0,32 → 0,19, q90/N^(2/3) 2,09 → 2,38). Ein Gesetz N^(2/3) ist damit nicht gezeigt. |

Die Nummern „Messung dieser README“ rechnet `tools/messen_readme.py` neu; `tests/test_claims.py` prüft sie mit demselben Zufalls-Seed (die Zufallsquelle ist plattformfest).

## Ehrliche Grenzen

* **Nur der gut durchmischte Fall mit gedächtnislosen Zeiten.** Netze, Orte, feste Krankheitsdauern und unterschiedliche Kontaktzahlen gehören nicht dazu.
* **Unterschied nur in diesem Raster.** N ∈ {100, 200, 300, 500, 1.000, 3.000, 10.000}, R0 ∈ {1,1; 1,2; 1,5; 2; 3}, I0 ∈ {1; 2; 5; 10; 20; 100}, θ ∈ {2; 5; 10; 20; 30} %. Was zwischen den Werten liegt, ist nicht gerechnet.
* **Große N sind vorgerechnet** (3.000 und 10.000), mit festen Läufen: Der Zufalls-Seed wirkt dort nicht; die Simulation für N ≥ 3.000 gibt es nur ab R0 = 1,5; die Kurven nur für R0 = 2 mit I0 = 1 oder 100; die Leiter nur für R0 = 2 mit I0 = 1 oder 5; der Hybrid nur für θ = 10 %, I0 = 1 und R0 ∈ {1,5; 2; 3}. Fehlt eine Zelle, sagt die App das.
* **Das Urteil gilt für die gewählte Ausbruchsgrenze** und, wo es heißt „für jede Ausbruchsgrenze“, für die fünf Grenzen von 2 bis 30 %.
* **Vorzeichen sind Befunde für diese Einstellung.** Die Mittelkurve liegt hier unter dem mittleren Gipfel eines Laufs, die Gipfelzeit der Läufe über oder unter der Gleichung je nach N, R0, I0; die App nennt keine Richtung ohne ihre Bedingung. Bei 40 Kurven ist das Vorzeichen der Gipfelzeit-Abweichung oft nicht vom Zufall zu trennen (N = 1.000, R0 = 2, I0 = 1, Zufalls-Seed 2026: 0,52 ± 0,28, also weniger als 2 Standardfehler).
* **Laufzeit.** Die Live-Rechnung ist durch Rechenbudgets begrenzt, mit dem Ziel von höchstens 10 Sekunden je Klick auf dem Cloud-Server (Annahme: lokale Wanduhr mal 3 bis 5). Auf dem Cloud-Server ist die Zeit nicht gemessen. Eine unabhängige Prüfung maß lokal für den schwersten Klick (N = 1.000, Experiment 3 mit τ = 0,01 und 1.000 Läufen, dazu die übrigen Experimente) etwa 5 bis 6 Sekunden auf einem belasteten Windows-Rechner; mit dem Faktor 3 bis 5 läge das über 10 Sekunden. Kosten werden in Ereignissen und Schritten gezählt, nie in Sekunden.

## Verifikation

- **Orakel:** `tests/test_oracle_mittelfeld_sir.py` rechnet die exakte Verteilung auf fünf anderen Wegen: Pfadaufzählung und Zeilenrekursion mit Brüchen, lineares System der absorbierenden Kette, Dreieckssystem aus der Laplace-Transformierten der Krankheitsdauer (Brüche und 400 Dezimalstellen bei N = 100; ohne die Kettenreduktion), Agenten-Simulation mit einer Uhr je Paar (Chi-Quadrat, zwei Zufalls-Seeds); Handwerte N = 2 und 3 (3/7, 36/175, 64/175). Die Ereignisliste wird gegen die exakte Verteilung geprüft (Chi-Quadrat), die Gleichung gegen Bisektion, Runge-Kutta und fest eingetragene Referenzwerte, der kritische Fall gegen die Katalan-Formel, Tau-Leaping gegen die Skellam-Rechnung und eine Simulation mit eigenem Poisson-Zufall.
- **Verdikte:** reine Funktionen (`mfs_evaluation.py`), jede Klasse und jeder Zweig an handgesetzten Zeilen, Schwellen inklusive, Gegenfälle (`tests/test_verdicts.py`); jedes Preset zeigt das Verdikt seiner Hilfe (`tests/test_presets.py`).
- **Zufallsquelle:** `mfs_rng.py` ist die Kopie der Vorlage (Testvektoren), die Feldversion ist bitgleich der Einzelversion, Logarithmus und Kosinus kommen aus fdlibm (`tests/test_zufall.py`).
- **Vorgerechnete Zahlen:** Aufbau und eine Stichprobe, neu gerechnet mit `tools/vorrechnen.py --check` (`tests/test_vorgerechnet.py`); die Zahlen sind kein Orakel, sondern die Rechnung, die live zu lange dauert.
- **Zahlen der README:** `tests/test_claims.py`. **Randfälle:** `tests/test_edge_cases.py`.
- **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler an seinen beiden Enden, PDF-Export), Layout (Schnellstart oben, fester Kopf, aktives Preset hervorgehoben; jede Änderung eines Reglers hebt die Markierung auf) und Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `mfs_constants.py` | Regler-Optionen, Grenzen der Live-Rechnung, Farben, Presets |
| `mfs_zufall.py` | SplitMix64 als Feld, plattformfester Logarithmus und Kosinus, Normalpaare |
| `mfs_rng.py` | Kopie der Zufallsvorlage (Testvektoren) |
| `mfs_kette.py` | exakte Verteilung der Endgröße (Zeilenrekursion), Ausbruchsstatistik |
| `mfs_gleichung.py` | Gleichung: Endanteil, Gipfel, Runge-Kutta, Euler, Hybrid-Quadratur |
| `mfs_lauf.py` | Ereignisliste (Endgrößen, Zeitachse, Kurven, Schaltzustände des Hybrids) |
| `mfs_leiter.py` | Tau-Leaping, Langevin, Skellam-Rechnung |
| `mfs_evaluation.py` | Experimente 1 bis 4, Verdikte, Zahlenformat |
| `mfs_vorgerechnet.py`, `mfs_vorgerechnet.json` | eingefrorene Zahlen für N = 3.000 und 10.000 (Leser und Daten) |
| `mfs_presets.py` | Permalink, Presets, Zufalls-Seed-Button |
| `mfs_layout.py` | Fester Kopf (Stylesheet) |
| `mfs_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `mfs_pdf_export.py` | PDF des Ergebnisses (fpdf2) |
| `tools/vorrechnen.py` | erzeugt und prüft `mfs_vorgerechnet.json` |
| `tools/messen_readme.py` | druckt die Messzahlen der README |
| `requirements-dev.txt`, `requirements.txt` | Laufzeit (streamlit, numpy, plotly, scipy, fpdf2) plus pytest |
| `tests/` | Orakel, Zufallsquelle, Verdikte, Presets, Randfälle, vorgerechnete Zahlen, Zahlen der README, Layout, AppTest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Verzweigung und Aussterben** (der Lauf stirbt aus, bevor er zählt) als eigene Frage; hier nur der Satz „Ausbruch oder nicht“.
* **Netze, Orte, Paarnäherung, Stabilität, SIS:** die Gleichung für den Mittelwert hängt dort an anderen Annahmen; sie sind eigene Demos der Linie.
* **Eine Korrektur der Gleichung für endliches N:** Der Fehler ∝ 1/N wird gemessen, nicht erklärt oder korrigiert.
* **Heterogene Anfangsbedingungen, feste Krankheitsdauern, Impfung.**
* **Laufzeitmessung auf dem Server** und Beschleunigung der exakten Rechnung über N = 1.000 live hinaus.

## Abgrenzung

* **`kuramoto-demo`** (Mittelfeld von Phasen): anderes Modell, keine Endgröße; hier dieselbe Aussage (Streuung ∝ N^(−1/2), Fehler des Mittels ∝ 1/N) mit exakter Wahrheit und mit Aussterben.
* **`markov-queue-demo`** (exakte Kette, Gillespie, Runge-Kutta für Warteschlangen): hier dieselbe Dreiheit für die Ansteckung, mit der Frage „wann genügt die Gleichung“.
* **`ereignisuhr-demo`** (Ereignisliste gegen Zeitschritt): hier ist die Ereignisliste der Prüfstein für Tau-Leaping und Langevin.
* **`galton-watson-demo`:** Aussterben ist dort das Thema; hier nur der Satz „Ausbruch oder nicht“ und der kritische Fall R0 = 1 als Absatz.
* **`output-analysis-demo`, `monte-carlo-schaetzer-demo`, `abbruchregeln-demo`:** Läufezahl und Standardfehler; hier der Zusammenhang „sichtbar ab“ und „genügt“.

## Literatur

- T. Britton, *Stochastic epidemic models: a survey*, [arXiv:0910.4443](https://arxiv.org/abs/0910.4443): deterministisches Modell (Abschnitt 2.1), Schwellensatz und Aussterbewahrscheinlichkeit 1/R0 bei exponentieller Krankheitsdauer (Abschnitte 3.2 und 3.3), exakte Rekursion für die Endgröße (Abschnitt 3.1).
- J. Ma, D. J. D. Earn, Generality of the final size formula for an epidemic of a newly invading infectious disease, *Bulletin of Mathematical Biology* 68 (2006), 679–702: Endgrößenformel (Abschnitt 2), dort Kermack und McKendrick 1927 zugeschrieben (hier zitiert nach Ma und Earn).
- D. J. Higham, Modeling and simulating chemical reactions, *SIAM Review* 50 (2008), 347–368: Gillespie-Verfahren, Tau-Leaping und chemische Langevin-Gleichung (Abschnitte 4 bis 6); Gillespie (2000, 2001) hier zitiert nach Higham.

Die Zeilenrekursion der exakten Endgrößenverteilung und das Dreieckssystem sind in dieser Demo selbst umgesetzt, geprüft an Pfadaufzählung und Agenten-Simulation.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Die Suite hat 183 Tests (`pytest --collect-only -q tests`).

Neu rechnen der vorgerechneten Zahlen (einige Minuten): `python tools/vorrechnen.py`; Prüfen einer Stichprobe: `python tools/vorrechnen.py --check`.

Gebaut mit Streamlit, Plotly, NumPy, SciPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
