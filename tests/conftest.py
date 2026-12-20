"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mini():
    """N = 3 Agenten, R0 = 2, ein Anfangsinfizierter. Handrechnung (siehe test_oracle_mittelfeld_sir.py): Ansteckung im ersten Schritt mit p = (4/3)/(4/3 + 1) = 4/7;
    Endgröße 1: 3/7, Endgröße 2: 36/175, Endgröße 3: 64/175."""
    return dict(N=3, R0=2.0, I0=1, verteilung={1: Fraction(3, 7), 2: Fraction(36, 175), 3: Fraction(64, 175)})
