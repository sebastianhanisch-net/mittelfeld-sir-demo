"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: lädt app.py mit den Standardeinstellungen, klickt jeden Button, fährt jeden Regler an seine beiden
Enden und prüft, dass kein Python-Fehler auftritt (insbesondere `StreamlitDuplicateElementId` bei Diagrammen ohne eindeutiges key= und Fehler bei Reglern mit festen Werten).

Alle Regler dieser Demo sind Auswahlregler (`select_slider`, `radio`) mit festen Werten; dazu das Eingabefeld des Zufalls-Seeds."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import mfs_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    at = _fresh_app()
    assert at.title and "Gut durchmischt" in at.title[0].value
    assert [e.label for e in at.expander if "Mathematische Formulierung" in e.label]


def test_every_button_click_does_not_raise():
    at = _fresh_app()
    labels = [b.label for b in at.button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):      # nacheinander in derselben Sitzung: jeder Klick läuft auf dem Zustand des vorigen
        if AUTOPLAY_MARKER in label:
            continue
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


@pytest.mark.parametrize("state_key", [k for k, spec in P.SETTING_SPECS.items() if spec.options is not None])
def test_every_option_regler_at_its_first_and_last_option_does_not_raise(state_key):
    spec = P.SETTING_SPECS[state_key]
    at = _fresh_app()
    art = at.radio if state_key == "uhr_radio" else at.select_slider
    for wert in (spec.options[0], spec.options[-1]):
        art(key=state_key).set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (state_key, wert, [str(e) for e in at.exception])


def test_seed_input_at_its_bounds_does_not_raise():
    for wert in P.bounds("seed_input"):
        at = _fresh_app()
        at.number_input(key="seed_input").set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (wert, [str(e) for e in at.exception])


def test_pdf_wird_erst_nach_dem_klick_erzeugt_und_dann_angeboten():
    at = _fresh_app()
    assert not [d for d in at.get("download_button")]
    at.button(key="pdf_make").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert [d for d in at.get("download_button")]
