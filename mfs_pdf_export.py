"""PDF-Export der aktuellen Einstellung (fpdf2). Kernschriften sind latin-1: Umlaute gehen, Sonderzeichen werden ersetzt."""

from __future__ import annotations

from fpdf import FPDF

from mfs_evaluation import E1, de, pct, verdict_gleichung

_REPLACE = {"→": "->", "–": "-", "—": "-", "−": "-", "≤": "<=", "≥": ">=", "·": "*", "„": '"', "“": '"', "²": "^2", "³": "3", "×": "x", "√": "Wurzel", "≈": "~",
            "σ": "sigma", "θ": "theta", "τ": "tau", "π": "pi", "Δ": "Delta", "½": "1/2", "′": "'", "⁻": "-", "¹": "1", "≠": "!=", "∝": "~", "⁰": "0", "⁴": "4", "⁵": "5", "⁶": "6",
            "⁷": "7", "⁸": "8", "⁹": "9", "∞": "unendlich"}


def _s(text) -> str:
    out = str(text)
    for old, new in _REPLACE.items():
        out = out.replace(old, new)
    return out.encode("latin-1", "replace").decode("latin-1")


def build_pdf(e: E1) -> bytes:
    """Ein A4-Blatt: Einstellung, Zahlen des ersten Experiments (Gleichung gegen exakt), Verdikt."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, _s("Gut durchmischt: Gleichung gegen Agenten"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, _s(f"Zeitstetiges SIR auf N = {e.n} gut durchmischten Agenten, R0 = {de(e.r0, 1)}, I0 = {e.i0}, Ausbruch = Endgröße >= {e.theta} % von N, "
                            f"Toleranz {de(e.toleranz, 1)} %, {e.laeufe} Läufe der Ereignisliste. Quelle der exakten Zahlen: {e.quelle_exakt}."), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    zeilen = [("Gleichung (Endanteil z)", de(e.z, 5)), ("exaktes Mittel im Ausbruch / N", de(e.ex_mean, 5) if e.definiert else "-"),
              ("Unterschied zur Gleichung", pct(e.rel) if e.definiert else "-"), ("P(Ausbruch), exakt", de(e.p_out, 4) if e.definiert else "-"),
              ("Simulationsmittel im Ausbruch / N", f"{de(e.sim_mean, 5)} +- {de(e.sim_se, 5)}" if e.sim_n_out > 1 else "-"),
              ("Läufe, ab denen der Unterschied sichtbar wird", f"{e.noetig:,.0f}".replace(",", ".") if e.definiert else "-")]
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(95, 6, _s("Größe"), border=1)
    pdf.cell(60, 6, _s("Wert"), border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    for name, wert in zeilen:
        pdf.cell(95, 6, _s(name), border=1)
        pdf.cell(60, 6, _s(wert), border=1)
        pdf.ln()
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, _s(verdict_gleichung(e)[1].replace("**", "")), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 4, _s("Quelle: mittelfeld-sir-demo, Sebastian Hanisch."), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
