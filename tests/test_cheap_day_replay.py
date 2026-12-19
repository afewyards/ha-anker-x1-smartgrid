from pathlib import Path

import pytest

from scripts.replay_fixture import bought_kwh

FX = Path(__file__).parent / "fixtures" / "france_20261219"


def test_cheap_day_fills():
    assert bought_kwh(FX, 27.0) == pytest.approx(10.83, abs=0.3)


def test_flat_tariff_unchanged():
    flat = {f"2026-12-{d}": {str(h): 0.25 for h in range(24)} for d in range(11, 19)}
    # Same call on the code before the 72 h view.
    assert bought_kwh(FX, 27.0, prices=[0.25] * 96, history=flat) == pytest.approx(4.4643, abs=0.05)
