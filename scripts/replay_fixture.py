#!/usr/bin/env python3
"""Replay ``decision.compute_decision`` on a captured day and report the planned grid charge.

A fixture dir holds prices.json (the day's quarter prices), history.json (hourly
price history), options.json (planner options), plan.json (load/PV rows and the
efficiency curve) and sun.json.

    python scripts/replay_fixture.py tests/fixtures/france_20261219 27
"""

from __future__ import annotations

import dataclasses
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from homeassistant.util import dt as dt_util

from custom_components.anker_x1_smartgrid import decision, pricing_store
from custom_components.anker_x1_smartgrid.efficiency import BinStat, EfficiencyCurve
from custom_components.anker_x1_smartgrid.models import Config, PlanState, PlantInputs, PriceSlot

NOW = datetime(2026, 12, 19, 4, 45, tzinfo=UTC)
TIME_ZONE = ZoneInfo("Europe/Paris")
# Derived from the device at setup, so never part of the stored options.
DEVICE = {"capacity_kwh": 20.0, "max_charge_w": 12000.0, "max_export_w": 12000.0}


def _utc(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(UTC)


def _curve(raw: dict) -> EfficiencyCurve:
    def bins(direction: str) -> list[BinStat]:
        return [
            BinStat(**{**b, "hi_w": float("inf") if b["hi_w"] is None else b["hi_w"]}, direction=direction)
            for b in raw[direction]
        ]

    charge, discharge = bins("charge"), bins("discharge")
    return EfficiencyCurve(charge, discharge, charge[0].eta, discharge[0].eta)


class _Load:
    """The captured plan's load forecast; hours it does not cover repeat that hour of day."""

    def __init__(self, rows: dict[datetime, dict]) -> None:
        self.by_start = {t: r["load_w"] for t, r in rows.items()}
        self.by_hour = {t.hour: w for t, w in self.by_start.items()}

    def predict(self, start: datetime, temp, fallback_w: float, *, quantile: float = 0.5) -> float:
        return self.by_start.get(start, self.by_hour.get(start.hour, fallback_w))


def bought_kwh(
    fixture_dir: Path,
    soc_start: float,
    *,
    prices: list[float] | None = None,
    history: dict[str, dict[str, float]] | None = None,
    **cfg_overrides,
) -> float:
    """Planned grid charge (kWh) from ``NOW``; ``prices`` and ``history`` replace the captured ones."""

    def read(name: str):
        return json.loads((Path(fixture_dir) / f"{name}.json").read_text())

    slots = [PriceSlot(_utc(p["from"]), p["price"]) for p in read("prices")]
    if prices is not None:
        slots = [PriceSlot(s.start, p) for s, p in zip(slots, prices, strict=True)]
    plan = read("plan")
    rows = {_utc(r["start"]): r for r in plan["horizon"]}
    watts = [[(t, r["pv_w"]) for t, r in rows.items() if r["pv_w"] is not None]]
    sun = read("sun")
    rising, setting = _utc(sun["next_rising"]), _utc(sun["next_setting"])
    cfg = dataclasses.replace(Config.from_dict({**read("options"), **DEVICE}), **cfg_overrides)
    if history is None:
        history = read("history")
    out: dict = {}

    previous_tz = dt_util.DEFAULT_TIME_ZONE
    dt_util.set_default_time_zone(TIME_ZONE)
    try:
        tomorrow = dt_util.as_local(NOW).date() + timedelta(days=1)
        estimated = pricing_store.estimate_day_after_horizon(
            history, slots, tomorrow, weight_today=cfg.price_blend_weight_today
        )
        decision.compute_decision(
            PlanState.initial(NOW),
            PlantInputs(soc_start, 0.0, NOW),
            slots,
            0.0,
            setting,
            _Load(rows),
            None,
            cfg,
            # Before sunrise there is no sunset left for yesterday (coordinator.read_sun_times).
            sun_times=(None, rising, setting),
            today_watts=watts,
            estimated_tomorrow=estimated,
            typical_day=pricing_store.typical_day(history),
            eta_curve=_curve(plan["efficiency_curve"]),
            _out=out,
        )
    finally:
        dt_util.set_default_time_zone(previous_tz)
    # A KeyError here means the DP failed; its warning says why.
    return sum(out["grid_request"].values()) / 1000.0 * out["slot_minutes"] / 60.0


if __name__ == "__main__":
    print(round(bought_kwh(Path(sys.argv[1]), float(sys.argv[2])), 2))
