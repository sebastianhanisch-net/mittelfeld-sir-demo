"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Alle Regler außer dem Zufalls-Seed sind Auswahlregler mit festen Werten (`C.*_OPTIONEN`): die großen N liegen nur vorgerechnet vor, und ihre Zellen gibt es nur für diese Werte.
Ein Wert aus der Adresszeile wird auf den nächsten erlaubten Wert gesetzt (Zahlen) bzw. auf den Standard (Text)."""

import random
from dataclasses import dataclass

import streamlit as st

import mfs_constants as C

D = C.DEFAULTS


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object = None
    hi: object = None
    options: tuple | None = None


def _opt(url_param, caster, default, options):
    return SettingSpec(url_param, caster, default, options[0], options[-1], tuple(options))


SETTING_SPECS = {
    "n_slider": _opt("n", int, D["n"], C.N_OPTIONEN),
    "r0_slider": _opt("r0", float, D["r0"], C.R0_OPTIONEN),
    "i0_slider": _opt("i0", int, D["i0"], C.I0_OPTIONEN),
    "theta_slider": _opt("th", int, D["theta"], C.THETA_OPTIONEN),
    "seed_input": SettingSpec("seed", int, D["seed"], 0, C.SEED_MAX),
    "laeufe_slider": _opt("l", int, D["laeufe"], C.LAEUFE_OPTIONEN),
    "toleranz_slider": _opt("tol", float, D["toleranz"], C.TOLERANZ_OPTIONEN),
    "kurven_slider": _opt("kv", int, D["kurven"], C.KURVEN_OPTIONEN),
    "uhr_radio": _opt("uhr", str, D["uhr"], C.UHR_OPTIONEN),
    "tau_slider": _opt("tau", float, D["tau"], C.TAU_OPTIONEN),
    "e3_laeufe_slider": _opt("e3l", int, D["e3_laeufe"], C.E3_LAEUFE_OPTIONEN),
    "k_slider": _opt("k", int, D["k"], C.K_OPTIONEN),
}
PRESET_KEYS = {"n": "n_slider", "r0": "r0_slider", "i0": "i0_slider", "theta": "theta_slider", "seed": "seed_input", "laeufe": "laeufe_slider", "toleranz": "toleranz_slider",
               "kurven": "kurven_slider", "uhr": "uhr_radio", "tau": "tau_slider", "e3_laeufe": "e3_laeufe_slider", "k": "k_slider"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def options(state_key):
    return SETTING_SPECS[state_key].options


def begrenze(spec: SettingSpec, value):
    """Wert aus der Adresszeile auf einen erlaubten Wert setzen: Zahlen auf die nächste Option bzw. in die Grenzen, Text nur wenn er eine Option ist (sonst Standard)."""
    if spec.options is not None:
        if spec.caster is str:
            return value if value in spec.options else spec.default
        return min(spec.options, key=lambda o: abs(o - value))
    return min(max(spec.lo, value), spec.hi)


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf erlaubte Werte begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            st.session_state[state_key] = begrenze(spec, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`).
    Sonst bliebe der alte Reglerwert stehen, und Markierung und angezeigter Fall stimmten nicht überein."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
