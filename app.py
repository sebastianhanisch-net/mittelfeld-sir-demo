"""Gut durchmischt: Gleichung gegen Agenten - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Eine Epidemie in einer gut durchmischten Gruppe von N Agenten, einmal als Gleichung für den Mittelwert („Mittelfeld“), einmal als Agenten-Simulation und einmal exakt gerechnet.
Wann genügt die Gleichung? Vier Experimente (Gleichung gegen Agenten, Mittelkurve gegen einen Lauf, die Leiter Ereignisliste - Tau-Leaping - Langevin, Hybrid mit absoluter Schwelle).

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import mfs_constants as C
import mfs_evaluation as E
import mfs_vorgerechnet as V
from mfs_kette import endgroesse_verteilung
from mfs_layout import dunkles_design, kopf_css
from mfs_pdf_export import build_pdf
from mfs_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    options,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from mfs_visualization import build_fehler_n, build_kurven, build_leiter, build_lupe, build_verteilung

st.set_page_config(page_title="Gut durchmischt – Sebastian Hanisch", layout="wide")


# ---- Rechnungen (zwischengespeichert; die Argumente sind die Einstellungen) ---------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _e1(n, r0, i0, theta, laeufe, toleranz, seed):
    return E.analysiere_e1(n, r0, i0, theta, laeufe, toleranz, seed)


@st.cache_data(show_spinner=False)
def _verteilung(n, r0, i0):
    return endgroesse_verteilung(n, r0, i0)


@st.cache_data(show_spinner=False)
def _fehler_n(r0, i0, theta):
    return E.fehler_gegen_n(r0, i0, theta)


@st.cache_data(show_spinner=False)
def _e2(n, r0, i0, theta, kurven, uhr, seed):
    return E.analysiere_e2(n, r0, i0, theta, kurven, uhr, seed)


@st.cache_data(show_spinner=False)
def _e3(n, r0, i0, theta, tau, laeufe, seed):
    return E.analysiere_e3(n, r0, i0, theta, tau, laeufe, seed)


@st.cache_data(show_spinner=False)
def _e4(n, r0, i0, theta, k, seed):
    return E.analysiere_e4(n, r0, i0, theta, k, seed)


def _fmt_n(n):
    return E.zahl(n) + (" (vorgerechnet)" if n > C.N_LIVE_MAX else "")


def _nicht_vorgerechnet(was):
    st.info(f"Für diese Einstellung gibt es {was} nicht vorgerechnet: Die großen N (3.000 und 10.000) liegen nur für die in der Beschreibung genannten Fälle vor, "
            "weil sie live zu lange dauern. Mit N ≤ 1.000 wird alles live gerechnet.")


# ---- Kopf, Einleitung -----------------------------------------------------------------------------------------------------------------------
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Gut durchmischt: Gleichung gegen Agenten")
st.markdown(
    """
**Mittelfeld** heißt hier: Statt jeden der **N Agenten** einzeln zu verfolgen, rechnet man **eine einzige Gleichung für den Mittelwert** – hier für den Anteil $z$, der sich am Ende einer Epidemie
angesteckt hat: $z = 1 - (1 - I_0/N)\\,e^{-R_0 z}$ (mit der Reproduktionszahl $R_0$ und $I_0$ Anfangsinfizierten). Das Wort hat nichts mit einem Stellplatzfeld zu tun. Die Gleichung
beschreibt das Mittel einer **gut durchmischten** Gruppe (jeder steckt jeden gleich wahrscheinlich an) im Grenzfall großer N. Die Demo fragt: **Wann genügt diese Gleichung für das Mittel einer Agenten-Simulation, und wann nicht?** Der Maßstab ist
der **exakte** Unterschied (ohne Zufall gerechnet), nicht der einer Simulation mit endlich vielen Läufen.

Wer zuerst ohne Fachbegriffe lesen will, öffnet **💬 In einfachen Worten**. Weiter unten: die vier Experimente **🔬**, der Abschnitt **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/gleichung-gegen-agenten-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Die Demo stellt eine einzige **Gleichung für den Mittelwert** neben eine **Simulation**, die jeden Einzelnen verfolgt. Das Beispiel ist ein Befall in einer gut durchmischten Gruppe: Wer angesteckt ist, steckt andere an und wird später gesund. Die Gleichung nennt einen Durchschnitt. Der Rechner würfelt dagegen viele einzelne Verläufe aus, und jeder endet anders.

Die Demo rechnet den Unterschied zwischen beiden **exakt**, ohne Zufall, und fragt zweitens, ob eine Simulation mit einer bestimmten Zahl von Läufen ihn **sehen** könnte. Beides ist verschieden: Mit wenigen Läufen übersieht man auch große Unterschiede, und mit genug Läufen sieht man winzige, die praktisch keine Rolle spielen. Je größer die Gruppe, desto kleiner der Unterschied, aber desto mehr Läufe braucht man, um ihn zu sehen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/gleichung-gegen-agenten-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Gut durchmischt", expanded=True):
    st.markdown(
        """
1. **Die Agenten.** $N$ Agenten, anfangs $I_0$ angesteckt. Jedes angesteckte Agentenpaar „angesteckt – gesund“ steckt mit der Rate $R_0/N$ an, jeder Angesteckte genest mit der Rate 1 (zeitstetig, Zeit in Genesungsdauern).
   Die **Endgröße** ist die Zahl aller, die sich je angesteckt haben (die Anfangsinfizierten zählen mit); ein **Ausbruch** ist ein Lauf mit Endgröße ≥ θ·N (Ausbruchsgrenze θ, in der Seitenleiste).
2. **Drei Wege zur selben Größe.** Die **Gleichung** (ein Wert), die **Simulation** (Ereignis für Ereignis, mit Zufall) und die **exakte Rechnung** (die ganze Verteilung der Endgröße ohne Zufall, Zeilenrekursion; bis $N$ = 1.000 live).
3. **Warum man die exakte Rechnung braucht:** Eine Simulation kann einen kleinen Unterschied nur sehen, wenn man genug Läufe macht. „Der Unterschied ist nicht zu sehen“ und „die Gleichung genügt“ sind zwei verschiedene Aussagen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Epidemie**")
    n = st.select_slider("Agenten N", options("n_slider"), key="n_slider", format_func=_fmt_n,
                         help="Zahl der Agenten. Bis 1.000 wird live gerechnet; 3.000 und 10.000 liegen vorgerechnet vor (feste Läufe, der Zufalls-Seed wirkt dort nicht).")
    r0 = st.select_slider("Reproduktionszahl R0", options("r0_slider"), key="r0_slider", format_func=lambda x: E.de(x, 1),
                          help="Ansteckungen je Angesteckten am Anfang. Unter 1 sterben Ausbrüche aus, darüber können sie wachsen.")
    i0 = st.select_slider("Anfangsinfizierte I0", options("i0_slider"), key="i0_slider", help="Wie viele Agenten am Anfang angesteckt sind. Bei einem einzigen stirbt der Ausbruch oft sofort aus.")
    theta = st.select_slider("Ausbruchsgrenze θ (% von N)", options("theta_slider"), key="theta_slider",
                             help="Ein Lauf zählt als Ausbruch, wenn die Endgröße mindestens θ % von N erreicht. Mit I0 ≥ θ·N ist jeder Lauf ein Ausbruch: dann ist die Frage nicht definiert.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, help="Startwert der Zufallszahlen aller Live-Läufe (nicht der vorgerechneten).")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)
    st.markdown("**Experiment 1: Gleichung gegen Agenten**")
    laeufe = st.select_slider("Simulationsläufe", options("laeufe_slider"), key="laeufe_slider", format_func=E.zahl,
                              help="Läufe der Ereignisliste. Von ihnen hängt nur ab, ob der Unterschied „sichtbar“ ist, nicht, ob die Gleichung genügt.")
    toleranz = st.select_slider("Toleranz (% der Gleichung)", options("toleranz_slider"), key="toleranz_slider", format_func=lambda x: E.de(x, 1),
                                help="Die Gleichung genügt, wenn der exakte Unterschied im Mittel der Endgröße im Ausbruch höchstens so viele Prozent der Gleichung beträgt.")
    st.markdown("**Experiment 2: ein Lauf gegen die Mittelkurve**")
    kurven = st.select_slider("Zahl der Kurven", options("kurven_slider"), key="kurven_slider", help="Ausbruchsläufe, über die die Mittelkurve gebildet wird (bei N = 10.000 fest 400).")
    uhr = st.radio("Uhr der Mittelkurve", options("uhr_radio"), key="uhr_radio", help="„fest“: alle Läufe starten bei Zeit 0. „ausgerichtet“: die Uhr jedes Laufs wird auf null gesetzt, wenn 5 % von N angesteckt sind.")
    st.markdown("**Experiment 3: die Leiter**")
    tau = st.select_slider("Schritt τ", options("tau_slider"), key="tau_slider", format_func=lambda x: E.de(x, 2),
                           help="Zeitschritt von Tau-Leaping und Langevin (und des Euler-Verfahrens der Gleichung), in Genesungsdauern.")
    e3_laeufe = st.select_slider("Läufe je Verfahren", options("e3_laeufe_slider"), key="e3_laeufe_slider",
                                 help="Wird gekürzt, wenn die Schritte sonst 300.000 überstiegen (bei kleinem τ); die App sagt es. Bei N = 10.000 fest vorgerechnet.")
    st.markdown("**Experiment 4: Hybrid**")
    k = st.select_slider("Schwelle K (Infizierte)", options("k_slider"), key="k_slider",
                         help="Ab K gleichzeitig Angesteckten rechnet der Hybrid mit der Gleichung weiter (absolute Schwelle). Sinnvoll höchstens die halbe Gipfelhöhe der Gleichung.")

sync_query_params({"n_slider": int(n), "r0_slider": float(r0), "i0_slider": int(i0), "theta_slider": int(theta), "seed_input": int(seed), "laeufe_slider": int(laeufe),
                   "toleranz_slider": float(toleranz), "kurven_slider": int(kurven), "uhr_radio": str(uhr), "tau_slider": float(tau), "e3_laeufe_slider": int(e3_laeufe), "k_slider": int(k)})

n, i0, theta, seed, laeufe, kurven, e3_laeufe, k = int(n), int(i0), int(theta), int(seed), int(laeufe), int(kurven), int(e3_laeufe), int(k)
r0, toleranz, tau = float(r0), float(toleranz), float(tau)

e1 = _e1(n, r0, i0, theta, laeufe, toleranz, seed)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
if e1 is None:
    _nicht_vorgerechnet("die exakte Rechnung")
    st.stop()
if not e1.definiert:
    getattr(st, E.verdict_gleichung(e1)[0])(E.verdict_gleichung(e1)[1])
    st.stop()
m1, m2, m3, m4 = st.columns(4)
m1.metric("Gleichung (Anteil z)", E.de(e1.z, 4), delta="ein Wert", delta_color="off")
m2.metric("Exaktes Mittel im Ausbruch", E.de(e1.ex_mean, 4), delta=f"{E.de(100 * e1.err, 3)} Prozentpunkte gegen die Gleichung", delta_color="off")
m3.metric("Unterschied zur Gleichung", E.pct(e1.rel), delta=f"Toleranz {E.de(e1.toleranz, 1)} %", delta_color="off")
m4.metric("Ausbruch (exakt)", E.pct(e1.p_out, 1), delta=f"ausgestorben: {E.pct(e1.ext_exakt, 1)}", delta_color="off")

if n <= C.N_LIVE_MAX:
    verteilung = _verteilung(n, r0, i0)
    verteilung_text = "Exakte Verteilung der Endgröße (Balken; der hohe Balken der ausgestorbenen Läufe ist abgeschnitten)."
else:
    sim = V.sim_endgroessen(n, r0, i0, 4000)
    verteilung = None
    verteilung_text = ""
    if sim is not None:
        verteilung = np.bincount(sim, minlength=n + 1) / sim.size
        verteilung_text = "Verteilung der Endgröße aus 4.000 vorgerechneten Läufen (Balken; der hohe Balken der ausgestorbenen Läufe ist abgeschnitten)."
if verteilung is not None:
    st.plotly_chart(build_verteilung(verteilung, n, theta, e1.z, e1.ex_mean), width="stretch", key="main_chart")
    st.caption(verteilung_text + " Blau: Ausbruch (Endgröße ≥ θ·N), grau: darunter. Gestrichelt grün: die Gleichung, blau: exaktes Mittel im Ausbruch.")
else:
    st.caption("Für diese Einstellung liegt keine Simulation vor (bei N ≥ 3.000 nur für R0 ab 1,5 vorgerechnet): es gibt nur die exakte Rechnung.")
st.plotly_chart(build_lupe(e1.z, e1.ex_mean, e1.sim_mean, e1.sim_se), width="stretch", key="lupe_chart")
quelle = "live gerechnet" if e1.quelle_sim == "live" else ("vorgerechnet: die ersten Läufe einer festen Simulation" if e1.quelle_sim == "eingefroren" else "nicht vorgerechnet")
st.caption(f"Lupe: Gleichung (gestrichelt), exaktes Mittel (Raute), Simulationsmittel mit ± 2 Standardfehlern ({e1.sim_n_out} Ausbruchsläufe, {quelle}). Die Achse ist nur so breit wie der Unterschied.")

if st.button("📄 PDF des Ergebnisses erstellen", key="pdf_make"):
    st.session_state["pdf_made"] = ((n, r0, i0, theta, laeufe, toleranz, seed), build_pdf(e1))
made = st.session_state.get("pdf_made")
if made is not None and made[0] == (n, r0, i0, theta, laeufe, toleranz, seed):
    st.download_button("⬇️ PDF herunterladen", data=made[1], file_name="gut-durchmischt.pdf", mime="application/pdf", key="pdf_download")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Genügt die Gleichung für das Mittel der Agenten?")
kind, text = E.verdict_gleichung(e1)
getattr(st, kind)(text)

st.markdown("---")

# --- Experimente ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Wie hängt der Unterschied von N ab?")
st.caption("Exakter Fehler des Mittels der Endgröße im Ausbruch (Mittel minus Gleichung) und Streuung eines Laufs gegen N; N = 100, 300, 1.000 live, 3.000 und 10.000 vorgerechnet. Es gelten R0, I0 und θ der Seitenleiste.")
zeilen = _fehler_n(r0, i0, theta)
if len(zeilen) >= 2:
    st.plotly_chart(build_fehler_n(zeilen), width="stretch", key="fehler_chart")
    st.dataframe(
        [{"N": z["n"], "Fehler des Mittels (Anteil von N)": E.sci(z["err"], 2), "Streuung je Lauf (Anteil von N)": E.de(z["sd"], 4), "Ausbruch, exakt": E.pct(z["p_out"], 1),
          "Läufe, ab denen der Fehler sichtbar wird": E.zahl(z["noetig"]), "Quelle": z["quelle"]} for z in zeilen],
        hide_index=True,
        width="stretch",
    )
kind, text = E.verdict_fehler_n(zeilen, r0, i0, theta)
getattr(st, kind)(text)

with st.expander("Gegenfälle: wann das Muster nicht gilt"):
    st.markdown(
        "Die Presets in der Seitenleiste zeigen drei Fälle: **R0 = 3** (die Gleichung genügt bei θ = 10 % schon bei N = 100), **R0 = 1,1** (sie genügt nicht, und der Unterschied wechselt mit θ das Vorzeichen) "
        "und **N = 100 mit 30 Läufen** (der Unterschied ist groß, aber mit 30 Läufen nicht zu sehen). „Nicht sichtbar“ heißt nie „genügt“."
    )

st.markdown("---")
if e1.definiert:
    st.subheader("🔬 Experiment 2: Ein Lauf ist nicht der Mittelwert")
    e2 = _e2(n, r0, i0, theta, kurven, uhr, seed)
    if e2 is None:
        _nicht_vorgerechnet("die Kurven (nur N = 10.000 mit R0 = 2 und I0 = 1 oder 100)")
    else:
        st.caption(f"{e2.kurven} Ausbruchsläufe ({'live' if e2.quelle == 'live' else 'vorgerechnet'}); grau einzelne Läufe, grün die Gleichung, rot die Mittelkurve. Die Zeit läuft in Genesungsdauern.")
        st.plotly_chart(build_kurven(e2, uhr), width="stretch", key="kurven_chart")
        kind, text = E.verdict_kurven(e2)
        getattr(st, kind)(text)

    st.markdown("---")
    st.subheader("🔬 Experiment 3: Die Leiter – Ereignisliste, Tau-Leaping, Langevin")
    e3 = _e3(n, r0, i0, theta, tau, e3_laeufe, seed)
    if e3 is None:
        _nicht_vorgerechnet("die Verfahren der Leiter (nur N = 10.000 mit R0 = 2 und I0 = 1 oder 5)")
    else:
        st.dataframe(
            [{"Verfahren": z["name"], "Läufe": E.zahl(z["runs"]), "Fehler des Mittels im Ausbruch": f"{E.sci(z['err'], 2)} ± {E.sci(z['se'], 1)}", "Anteil ausgestorben": E.de(z["ext"], 3),
              f"Kosten je Ausbruchslauf ({z['einheit']})": E.zahl(z["kosten_ausbruch"]) if z["kosten_ausbruch"] == z["kosten_ausbruch"] else "-"} for z in e3.zeilen],
            hide_index=True,
            width="stretch",
        )
        st.plotly_chart(build_leiter(e3), width="stretch", key="leiter_chart")
        if e3.laeufe_gekuerzt:
            st.caption(f"Tau-Leaping und Langevin: gekürzt auf {e3.laeufe_tau} Läufe, damit die Schritte unter {E.zahl(C.E3_SCHRITTE_MAX)} bleiben. Kosten werden in Schritten bzw. Ereignissen gezählt, nie in Sekunden.")
        kind, text = E.verdict_leiter(e3)
        getattr(st, kind)(text)

    st.markdown("---")
    st.subheader("🔬 Experiment 4: Hybrid mit absoluter Schwelle")
    e4 = _e4(n, r0, i0, theta, k, seed)
    if e4 is None:
        _nicht_vorgerechnet("den Hybrid (nur N = 10.000, θ = 10 %, R0 = 1,5, 2 oder 3, I0 = 1)")
    else:
        st.caption(f"Bis K = {k} gleichzeitig Angesteckten Ereignis für Ereignis, danach die Gleichung; gepaart zu denselben Läufen der Ereignisliste. {e4.ausbrueche} Ausbruchsläufe von {e4.laeufe} ({'live' if e4.quelle == 'live' else 'vorgerechnet'}).")
        kind, text = E.verdict_hybrid(e4)
        getattr(st, kind)(text)
        st.caption(f"Faustregel: K höchstens die halbe Gipfelhöhe der Gleichung, hier {e4.k_max} Infizierte bei N = {n}, R0 = {E.de(r0, 1)}.")

    st.markdown("---")

with st.expander("🔬 R0 = 1: das kritische Dreieck"):
    st.markdown(E.text_kritisch())
    zk = [(m, E.katalan_p(m)) for m in range(1, 6)]
    pk = _verteilung(300, 1.0, 1)
    st.dataframe(
        [{"Endgröße m": m, "exakt bei N = 300": E.de(float(pk[m]), 5), "Grenzfall N → ∞ (Katalan-Zahlen)": E.de(p, 5)} for m, p in zk],
        hide_index=True,
        width="stretch",
    )
    st.caption("Wahrscheinlichkeit, dass sich genau m Agenten anstecken, bei R0 = 1 und einem Anfangsinfizierten: Die exakte Verteilung nähert sich bei kleinem m der Katalan-Folge.")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Jeder steckt jeden gleich wahrscheinlich an** (gut durchmischt) | Bei Netzen, Gruppen oder Orten gilt die Gleichung nicht mehr; hier wird nur der gut durchmischte Fall gerechnet. | Netz-Demos der Reihe |
| **Genesung und Ansteckung ohne Gedächtnis** (Exponentialverteilung) | Feste Krankheitsdauern ändern die Verteilung der Endgröße. Hier nicht gerechnet. | – |
| **N groß genug** | Bei N = 100 ist der Unterschied zur Gleichung groß (Experiment 1); bei R0 nahe 1 braucht es sehr viel größere N. | Experiment 1 |
| **R0 deutlich über 1** | Bei R0 = 1 wächst die Endgröße nicht proportional zu N (bei I0 = 1 mit lokaler Steigung 0,34 bis 0,36, bei I0 ≈ N^(1/3) etwa wie N^(2/3); ein Gesetz ist nicht gezeigt, Absatz „R0 = 1“); der Endanteil der Gleichung geht dort mit wachsendem N gegen null. | Absatz „R0 = 1“ |
| **Alle Agenten gleich** | Unterschiedliche Kontaktzahlen verschieben Schwelle und Endgröße. Hier nicht gerechnet. | – |
"""
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        """
* **Eingefrorene Zahlen.** Für N = 3.000 und 10.000 liegen die exakte Rechnung für alle Kombinationen von R0 und I0, 4.000 Läufe der Ereignisliste (R0 ab 1,5) und die Zahlen der Experimente 2 bis 4
  nur für die genannten Fälle vor (`mfs_vorgerechnet.json`, erzeugt von `tools/vorrechnen.py`). Dort wirkt der Zufalls-Seed nicht.
* **Zufall.** Alle Live-Läufe benutzen die eigene Zufallsquelle (SplitMix64) mit dem Zufalls-Seed der Seitenleiste; sie ist auf allen Plattformen dieselbe, die Zahlen sind reproduzierbar.
* **„Sichtbar“** heißt: der exakte Fehler ist größer als 2 Standardfehler des Simulationsmittels bei der gewählten Läufezahl (Läufe im Ausbruch gezählt). Es ist keine Aussage darüber, ob die Gleichung genügt.
* **Ausbruchsgrenze.** Das Urteil gilt für die gewählte Ausbruchsgrenze θ und, wo angegeben, für alle fünf Grenzen von 2 bis 30 %; für andere Grenzen nicht.
* **Tau-Leaping und Langevin** sind hier mit festem Schritt und Kappung der Zahlen auf null gerechnet; andere Schrittweitenregeln werden nicht verglichen.
* **Laufzeit.** Die Live-Rechnung ist so begrenzt, dass ein Klick lokal in Sekunden endet; auf einem langsamen Server kann es länger dauern.
        """
    )

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/gleichung-gegen-agenten-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind die Zahl $N$ der Agenten, die Reproduktionszahl $R_0$, die Zahl $I_0$ der Anfangsinfizierten und die Ausbruchsgrenze $\theta$. Gesucht ist, ob die Gleichung für den Endanteil $z$ das Mittel der Endgröße im Ausbruch genügend genau trifft und ab wie vielen Läufen eine Simulation den Unterschied sieht.

| Symbol | Bedeutung |
|---|---|
| $N$ | Zahl der Agenten |
| $R_0$ | Reproduktionszahl (Ansteckungsrate je Paar $R_0/N$, Genesungsrate 1) |
| $I_0$ | Zahl der Anfangsinfizierten |
| $z$ | Endanteil der Gleichung: Lösung von $z = 1 - (1 - I_0/N)\,e^{-R_0 z}$ |
| $\theta$ | Ausbruchsgrenze: Ausbruch, wenn Endgröße $\ge \theta N$ |
| $p_m$ | exakte Wahrscheinlichkeit, dass die Endgröße $m$ ist |
| $\tau$ | Zeitschritt von Tau-Leaping, Langevin und Euler |
| $K$ | absolute Schwelle des Hybrids (Zahl gleichzeitig Angesteckter) |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/gleichung-gegen-agenten-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Modell.** Zeitstetige Markov-Kette auf $(S, I)$: Ansteckung mit Rate $R_0 S I / N$, Genesung mit Rate $I$. Die eingebettete Kette hat bei $S$ Gesunden und $I$ Angesteckten die Ansteckungswahrscheinlichkeit
$p = a/(a+1)$ mit $a = R_0 S/N$ (die Rate $I$ kürzt sich), die Endgröße kommt aus einer Zeilenrekursion über $S$ (Aufwand $\propto N^2$).

**Gleichung.** Für die Anteile $s, i, r$ gilt $\dot s = -R_0 s i$, $\dot i = R_0 s i - i$, $\dot r = i$. Aus $\dot s / s = -R_0 \dot r$ folgt $s_\infty = (1 - i_0)\,e^{-R_0 r_\infty}$ mit $r_\infty = 1 - s_\infty = z$, also $z = 1 - (1 - i_0)e^{-R_0 z}$.
Die Gipfelhöhe ist $1 - (1 + \ln R_0)/R_0$ (für $i_0 \to 0$).

**Verdikt.** Genügt: $\max_\theta |m_\theta - z|/z \le$ Toleranz, mit $m_\theta$ dem exakten bedingten Mittel der Endgröße$/N$. Sichtbar: $|m_\theta - z| > 2\,\sigma_\theta/\sqrt{R\,P_\theta}$ ($R$ Läufe, $P_\theta$ Ausbruchswahrscheinlichkeit).

**Literatur.** T. Britton, *Stochastic epidemic models: a survey* ([arXiv:0910.4443](https://arxiv.org/abs/0910.4443)): deterministisches Modell (Abschnitt 2.1), Schwellensatz und Aussterbewahrscheinlichkeit $1/R_0$ bei exponentieller Krankheitsdauer (Abschnitte 3.2 und 3.3).
J. Ma, D. J. D. Earn, *Bulletin of Mathematical Biology* 68 (2006), 679–702: Endgrößenformel (Abschnitt 2), dort Kermack und McKendrick 1927 zugeschrieben. D. J. Higham, *SIAM Review* 50 (2008), 347–368: Gillespie-Verfahren, Tau-Leaping und
chemische Langevin-Gleichung (Abschnitte 4 bis 6; Gillespie 2000 und 2001 hier zitiert nach Higham). Die Zeilenrekursion der exakten Endgrößenverteilung ist in dieser Demo selbst umgesetzt, geprüft an Pfadaufzählung, Dreieckssystem und Agenten-Simulation (siehe README).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
