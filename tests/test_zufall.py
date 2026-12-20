"""Zufallsquelle: SplitMix64 gleich der Vorlage (Testvektoren), die Feldversion gleich der Einzelversion, Logarithmus und Kosinus plattformfest (Algorithmen aus fdlibm), Normalpaare."""

import math
from pathlib import Path

import numpy as np
import pytest

import mfs_zufall as Z
from mfs_rng import SplitMix64, exact_cos, exact_log
from oracle_ref import SM64


def test_vorlage_testvektoren():
    g = SplitMix64(0)
    assert [g.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]
    g = SplitMix64(42)
    assert g.random().hex() == "0x1.7bae644c5fd6dp-1" and g.random().hex() == "0x1.477f199d93378p-3"
    assert exact_log(2.0) == 0.6931471805599453 and exact_cos(1.0) == 0.5403023058681398


def test_kopie_der_vorlage_im_website_repo_ist_gleich():
    vorlage = Path(__file__).resolve().parents[2] / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
    if not vorlage.exists():
        pytest.skip("Vorlage nicht erreichbar (nur das Demo-Repo ist ausgecheckt)")
    assert (Path(__file__).resolve().parent.parent / "mfs_rng.py").read_bytes() == vorlage.read_bytes()


def test_feldversion_ist_bitgleich_der_einzelversion():
    """gleichverteilt(seed, zähler) mit den Zählern 1, 2, 3, … gibt dieselben Zahlen wie SplitMix64(seed).random() nacheinander (eigene Kopie des Orakels und die der Vorlage)."""
    for seed in (0, 42, 2026, 999999, 20261220):
        z = np.arange(1, 2001, dtype=np.uint64)
        feld = Z.gleichverteilt(seed, z)
        g, h = SM64(seed), SplitMix64(seed)
        einzel = np.array([g.random() for _ in range(2000)])
        assert feld.tolist() == einzel.tolist()
        assert feld[:50].tolist() == [h.random() for _ in range(50)]
    u = Z.gleichverteilt(5, np.arange(1, 100000, dtype=np.uint64))
    assert u.min() >= 0.0 and u.max() < 1.0 and abs(u.mean() - 0.5) < 0.005


def test_laeufe_bekommen_getrennte_zaehlerbereiche():
    a = Z.gleichverteilt(3, np.array([0 * Z.STRIDE_EREIGNIS + 1, 1 * Z.STRIDE_EREIGNIS + 1], dtype=np.uint64))
    assert a[0] != a[1]
    assert Z.STRIDE_EREIGNIS >= 4 * 10000 * 2 and Z.STRIDE_SCHRITT >= 2 * 40000 + 2  # Zähler eines Laufs reichen für 10^4 Agenten bzw. 400/0,01 Schritte


def test_abgeleitete_seeds_sind_verschieden_und_stabil():
    s = {Z.abgeleiteter_seed(2026, m, n) for m in range(1, 6) for n in (100, 1000)}
    assert len(s) == 10
    assert Z.abgeleiteter_seed(2026, 1, 100) == Z.abgeleiteter_seed(2026, 1, 100)
    assert Z.abgeleiteter_seed(2026, 1, 100) != Z.abgeleiteter_seed(2027, 1, 100)
    assert 0 <= Z.abgeleiteter_seed(2026, 1, 100) <= Z.MASK


def test_vln_gleich_exact_log_bitgenau():
    x = np.array([1e-300, 1e-12, 0.001, 0.1, 0.25, 0.5, 0.7071067811865476, 0.9999999999999999, 1.0, 1.5, 2.0, 10.0, 12345.678])
    assert Z.vln(x).tolist() == [exact_log(float(v)) for v in x]
    assert max(abs(float(Z.vln(np.array([v]))[0]) - math.log(v)) / abs(math.log(v)) for v in x if v != 1.0) < 3e-16


def test_vcos_und_vsin_gegen_exact_cos_und_math():
    x = np.linspace(0.0, 6.9, 700)
    assert np.abs(Z.vcos(x) - np.array([exact_cos(float(v)) for v in x])).max() < 2.3e-16  # beide aus fdlibm, in der letzten Stelle können sie sich unterscheiden
    assert np.abs(Z.vcos(x) - np.cos(x)).max() < 3e-16
    assert np.abs(Z.vsin(x) - np.sin(x)).max() < 3e-16


def test_normalpaar_hat_mittel_null_und_varianz_eins_und_die_richtige_umkehr():
    u1 = Z.gleichverteilt(1, np.arange(1, 200001, dtype=np.uint64))
    u2 = Z.gleichverteilt(2, np.arange(1, 200001, dtype=np.uint64))
    z1, z2 = Z.normalpaar(u1, u2)
    for z in (z1, z2):
        assert abs(z.mean()) < 0.01 and abs(z.var() - 1.0) < 0.01
    assert abs(float(np.corrcoef(z1, z2)[0, 1])) < 0.01
    # Box-Muller: z1² + z2² = −2 ln(1 − u1)
    assert np.allclose(z1 ** 2 + z2 ** 2, -2.0 * np.log(1.0 - u1), rtol=1e-12)
    # und das Verhältnis z2/z1 ist tan(2π u2)
    k = (np.abs(z1) > 0.1)
    assert np.allclose((z2 / z1)[k], np.tan(2 * math.pi * u2)[k], rtol=1e-6, atol=1e-6)
