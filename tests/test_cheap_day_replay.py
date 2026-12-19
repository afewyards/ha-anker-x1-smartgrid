from pathlib import Path

import pytest

from scripts.replay_fixture import bought_kwh

FX = Path(__file__).parent / "fixtures" / "france_20261219"


def test_baseline_reproduces():
    assert bought_kwh(FX, 27.0) == pytest.approx(4.35, abs=0.3)
