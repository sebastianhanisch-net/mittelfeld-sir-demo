"""Presets: Vollständigkeit, gültige Werte, das erste Preset ist die Voreinstellung, und jedes Preset zeigt das Verdikt, das seine Hilfe verspricht."""

import math

import pytest

import mfs_constants as C
import mfs_evaluation as E
import mfs_presets as P


def _werte(preset):
    return {key: preset.get(key, C.DEFAULTS[key]) for key in C.DEFAULTS}


def _e1(preset):
    w = _werte(preset)
    return E.analysiere_e1(w["n"], w["r0"], w["i0"], w["theta"], w["laeufe"], w["toleranz"], w["seed"])


def test_every_preset_has_help_and_only_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_allowed_option_values():
    for name, preset in C.PRESETS.items():
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            if spec.options is not None:
                assert wert in spec.options, (name, key)
            else:
                assert spec.lo <= wert <= spec.hi


def test_default_preset_equals_the_default_settings():
    erstes = next(iter(C.PRESETS))
    assert C.PRESETS[erstes] == {}
    assert _werte(C.PRESETS[erstes]) == C.DEFAULTS


def test_setting_specs_cover_every_preset_key_and_defaults_are_options():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    for key, state_key in P.PRESET_KEYS.items():
        spec = P.SETTING_SPECS[state_key]
        assert spec.default == C.DEFAULTS[key]
        if spec.options is not None:
            assert spec.default in spec.options and spec.lo == spec.options[0] and spec.hi == spec.options[-1]


def test_preset_namen_enthalten_keine_planungswoerter():
    for name in list(C.PRESETS) + list(C.PRESET_HELP.values()):
        for wort in ("Stück", "Phase 0", "Standardfall", "Standard:", "Kein Effekt"):
            assert wort not in name, (wort, name)


def test_permalink_wert_wird_auf_die_naechste_option_gesetzt():
    spec = P.SETTING_SPECS["n_slider"]
    assert P.begrenze(spec, 1) == 100 and P.begrenze(spec, 5000) in (3000, 10000) and P.begrenze(spec, 10 ** 9) == 10000 and P.begrenze(spec, 990) == 1000
    assert P.begrenze(P.SETTING_SPECS["r0_slider"], 2.4) == 2.0 and P.begrenze(P.SETTING_SPECS["r0_slider"], 0.1) == 1.1
    assert P.begrenze(P.SETTING_SPECS["uhr_radio"], "ausgerichtet") == "ausgerichtet" and P.begrenze(P.SETTING_SPECS["uhr_radio"], "quer") == "fest"
    assert P.begrenze(P.SETTING_SPECS["seed_input"], -5) == 0 and P.begrenze(P.SETTING_SPECS["seed_input"], 10 ** 12) == C.SEED_MAX


# ------------------------------------------------------------------------------------------------------------------------ je Preset das versprochene Verdikt
def test_preset_ausgangslage():
    e = _e1(C.PRESETS["Ausgangslage: R0 = 2, N = 1000"])
    art, text = E.verdict_gleichung(e)
    assert art == "success" and "genügt für jede Ausbruchsgrenze" in text and "größter Unterschied dort 0,55 %" in text
    assert not e.sichtbar and 2180 < e.noetig < 2200          # „sichtbar ab etwa 2200“ in der Hilfe


def test_preset_zu_klein_n100_30_laeufe():
    e = _e1(C.PRESETS["Zu klein: N = 100, 30 Läufe"])
    art, text = E.verdict_gleichung(e)
    assert art == "warning" and "genügt nicht" in text and "-5,96 %" in text and not e.sichtbar and 95 < e.noetig < 105  # Hilfe: 5,96 %, sichtbar ab etwa 100


def test_preset_unterschied_nicht_sichtbar_n10000():
    e = _e1(C.PRESETS["Unterschied nicht sichtbar: N = 10 000"])
    art, text = E.verdict_gleichung(e)
    assert e.quelle_exakt == "eingefroren" and art == "success" and "-0,02 %" in text and not e.sichtbar and 21600 < e.noetig < 21800    # Hilfe: 0,02 %, ab etwa 21.700


def test_preset_kaum_ansteckung_r0_1_1():
    e = _e1(C.PRESETS["Kaum Ansteckung: R0 = 1,1"])
    art, text = E.verdict_gleichung(e)
    assert art == "warning" and "27,62 %" in text and "-18,59 %" in text and e.vorzeichenwechsel          # Hilfe: 27,6 %, θ = 2 %: −18,6 %


def test_preset_starke_ansteckung_r0_3():
    e = _e1(C.PRESETS["Starke Ansteckung: R0 = 3"])
    art, text = E.verdict_gleichung(e)
    assert art == "success" and "genügt für jede Ausbruchsgrenze" in text and e.rel_alle <= 0.0007 + 1e-6 and e.rel_alle > 0.00065   # Hilfe: höchstens 0,07 %


def test_preset_viele_anfangsinfizierte_i0_20_streuung_der_gipfelzeit_kleiner():
    w1, w20 = _werte({}), _werte(C.PRESETS["Viele Anfangsinfizierte: I0 = 20"])
    e1 = E.analysiere_e2(w1["n"], w1["r0"], w1["i0"], w1["theta"], w1["kurven"], w1["uhr"], w1["seed"])
    e20 = E.analysiere_e2(w20["n"], w20["r0"], w20["i0"], w20["theta"], w20["kurven"], w20["uhr"], w20["seed"])
    assert e20.sd_tpk < 0.62 * e1.sd_tpk, (e20.sd_tpk, e1.sd_tpk)


def test_preset_feiner_schritt_fehler_nicht_von_null_zu_trennen_euler_5_6e_minus_4():
    w = _werte(C.PRESETS["Feiner Schritt: τ = 0,01"])
    e = E.analysiere_e3(w["n"], w["r0"], w["i0"], w["theta"], w["tau"], w["e3_laeufe"], w["seed"])
    art, text = E.verdict_leiter(e)
    assert art == "warning" and text.count("nicht von null zu trennen") == 2 and E.sci(e.euler_err) == "5,6·10⁻⁴"
    assert e.laeufe_gekuerzt and e.laeufe_tau < w["e3_laeufe"]
