"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import math

import numpy as np
import plotly.graph_objects as go

import mfs_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_verteilung(p, n: int, theta: int, z: float, ex_mean: float):
    """Exakte Verteilung der Endgröße als Balken (40 Streifen von 0 bis N). Der Streifen der ausgestorbenen Läufe ist so hoch, dass er die Skala sprengt: die Achse endet
    unter ihm, sein Wert steht im Text daneben. Senkrecht: Gleichung und exaktes Mittel im Ausbruch (beide dicht beieinander, siehe die Lupe darunter)."""
    p = np.asarray(p, dtype=float)
    k = 40
    idx = np.minimum((np.arange(len(p)) * k / n).astype(np.int64), k - 1)
    h = np.bincount(idx, weights=p, minlength=k)
    mitte = (np.arange(k) + 0.5) / k
    ausbruch = mitte * n >= theta / 100.0 * n
    ymax = float(h[ausbruch].max()) if ausbruch.any() else float(h.max())
    farben = [C.COLOR_EXAKT if a else C.COLOR_GRAU for a in ausbruch]
    fig = go.Figure(go.Bar(x=mitte, y=h, marker_color=farben, width=1.0 / k * 0.92, hovertemplate="Endgröße/N %{x:.3f}: %{y:.4f}<extra></extra>", name="exakte Verteilung"))
    fig.add_vline(x=z, line=dict(color=C.COLOR_GLEICHUNG, width=3, dash="dash"))
    fig.add_vline(x=ex_mean, line=dict(color=C.COLOR_EXAKT, width=2))
    fig.add_annotation(x=z, y=1.0, yref="paper", text="Gleichung", showarrow=False, yanchor="bottom", font=dict(color=C.COLOR_GLEICHUNG))
    fig.update_yaxes(title_text="Wahrscheinlichkeit je Streifen", range=[0, 1.5 * ymax])
    fig.update_xaxes(title_text="Endgröße / N", range=[0, 1])
    fig.update_layout(showlegend=False)
    return _base(fig, 320)


def build_lupe(z: float, ex_mean: float, sim_mean: float, sim_se: float):
    """Lupe: Gleichung, exaktes Mittel im Ausbruch und Simulationsmittel (± 2 Standardfehler) auf einer Achse, die nur so breit ist wie der Unterschied."""
    werte = [z, ex_mean] + ([sim_mean] if math.isfinite(sim_mean) else [])
    breite = max(abs(z - ex_mean) * 2.5, (2.4 * sim_se if math.isfinite(sim_se) else 0.0), 1e-6)
    mitte = 0.5 * (min(werte) + max(werte))
    fig = go.Figure()
    fig.add_vline(x=z, line=dict(color=C.COLOR_GLEICHUNG, width=3, dash="dash"))
    fig.add_trace(go.Scatter(x=[ex_mean], y=["exakt"], mode="markers", marker=dict(symbol="diamond", size=14, color=C.COLOR_EXAKT), name="exaktes Mittel im Ausbruch",
                             hovertemplate="exakt: %{x:.5f}<extra></extra>"))
    if math.isfinite(sim_mean):
        fig.add_trace(go.Scatter(x=[sim_mean], y=["Simulation"], mode="markers", marker=dict(size=12, color=C.COLOR_AGENTEN), name="Simulationsmittel ± 2 Standardfehler",
                                 error_x=dict(type="data", array=[2.0 * sim_se if math.isfinite(sim_se) else 0.0], color=C.COLOR_AGENTEN), hovertemplate="Simulation: %{x:.5f}<extra></extra>"))
    fig.update_xaxes(title_text="Endgröße / N (gestrichelt: Gleichung)", range=[mitte - breite, mitte + breite], tickformat=".4f")
    fig.update_yaxes(categoryorder="array", categoryarray=["Simulation", "exakt"])
    return _base(fig, 220)


def build_fehler_n(zeilen):
    """Fehler des Mittels (exakt, Betrag) und Streuung je Lauf gegen N, doppeltlogarithmisch, mit Hilfslinien der Steigung −1 und −1/2 ab dem ersten N."""
    ns = [z["n"] for z in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=[abs(z["err"]) for z in zeilen], mode="lines+markers", name="|Fehler des Mittels| (exakt)", line=dict(color=C.COLOR_AGENTEN, width=3),
                             hovertemplate="N = %{x}: %{y:.2e}<extra></extra>"))
    fig.add_trace(go.Scatter(x=ns, y=[z["sd"] for z in zeilen], mode="lines+markers", name="Streuung je Lauf im Ausbruch", line=dict(color=C.COLOR_EXAKT, width=3),
                             hovertemplate="N = %{x}: %{y:.4f}<extra></extra>"))
    if zeilen:
        e0, s0, n0 = abs(zeilen[0]["err"]), zeilen[0]["sd"], ns[0]
        fig.add_trace(go.Scatter(x=ns, y=[e0 * n0 / n for n in ns], mode="lines", line=dict(color=C.COLOR_AGENTEN, dash="dot", width=1), name="Steigung −1", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=ns, y=[s0 * math.sqrt(n0 / n) for n in ns], mode="lines", line=dict(color=C.COLOR_EXAKT, dash="dot", width=1), name="Steigung −1/2", hoverinfo="skip"))
    fig.update_xaxes(title_text="N", type="log")
    fig.update_yaxes(title_text="Anteil von N", type="log", exponentformat="power")
    return _base(fig, 340)


def build_kurven(e, uhr: str):
    """Kurven der Läufe (grau, höchstens 12 gezeigt), Gleichung (grün), Mittelkurve (rot) der gewählten Uhr; Achsen fest."""
    git = list(e.gitter)
    fig = go.Figure()
    for i, c in enumerate(e.kurven_proben):
        fig.add_trace(go.Scatter(x=git, y=list(c), mode="lines", line=dict(color=C.COLOR_GRAU, width=1), showlegend=(i == 0), name="einzelne Läufe", hoverinfo="skip"))
    if e.gleichung:
        fig.add_trace(go.Scatter(x=git, y=list(e.gleichung)[: len(git)], mode="lines", line=dict(color=C.COLOR_GLEICHUNG, width=3, dash="dash"), name="Gleichung"))
    mk = e.mk_al if uhr == "ausgerichtet" else e.mk
    fig.add_trace(go.Scatter(x=git, y=list(mk), mode="lines", line=dict(color=C.COLOR_AGENTEN, width=3),
                             name="Mittelkurve (am Anstieg ausgerichtet)" if uhr == "ausgerichtet" else "Mittelkurve (feste Uhr)"))
    top = max(max(e.g_hoehe, 0.0), float(np.nanmax(mk)) if len(mk) else 0.0)
    if e.kurven_proben:
        top = max(top, float(np.max(np.array(e.kurven_proben))))
    fig.update_xaxes(title_text="Zeit in Genesungsdauern", range=[git[0], git[-1]])
    fig.update_yaxes(title_text="Anteil Infizierte", range=[0, 1.12 * top])
    return _base(fig, 360)


def build_leiter(e):
    """Fehler der mittleren Endgröße im Ausbruch gegen den exakten Mittelwert (Punkt ± 2 Standardfehler) für Tau-Leaping und Langevin, dazu der Euler-Fehler der Gleichung."""
    fig = go.Figure()
    namen = [z["name"] for z in e.zeilen[1:]]
    fig.add_trace(go.Scatter(x=[z["err"] for z in e.zeilen[1:]], y=namen, mode="markers", marker=dict(size=12, color=C.COLOR_AGENTEN), name="Fehler des Verfahrens (± 2 Standardfehler)",
                             error_x=dict(type="data", array=[2.0 * z["se"] if math.isfinite(z["se"]) else 0.0 for z in e.zeilen[1:]], color=C.COLOR_AGENTEN),
                             hovertemplate="%{y}: %{x:.2e}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[e.euler_err] * len(namen), y=namen, mode="markers", marker=dict(symbol="diamond", size=12, color=C.COLOR_GLEICHUNG), name="Euler der Gleichung (gegen den Fixpunkt)",
                             hovertemplate="Euler: %{x:.2e}<extra></extra>"))
    fig.add_vline(x=0.0, line=dict(color="rgba(120,120,120,0.8)", width=1))
    fig.update_xaxes(title_text="Fehler der mittleren Endgröße / N (positiv: über dem Bezug)", tickformat=".1e")
    return _base(fig, 240)
