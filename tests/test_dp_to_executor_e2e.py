"""E1 (Phase E gate) — DP-to-executor integration coverage.

Closes the 2026-07-08 full-review gap: no existing test drives the REAL DP
(``decision.compute_decision`` / ``optimize.optimize_grid``) through the REAL
executor (``Controller._tick_impl``) to a clamped actuator setpoint. Every
executor test in ``tests/test_controller_export_executor.py`` stubs
``compute_decision`` via ``_patched_compute_decision``; every DP test in
``tests/test_controller_dp.py`` stops at ``compute_decision``'s return value
(or mocks ``optimize_grid`` outright) and never reaches ``ctrl.tick()``.

This file does neither: prices/PV/SoC are crafted so the real DP
deterministically commits (or refuses) the CURRENT hour, then
``await ctrl.tick()`` runs the unmodified ``_tick_impl`` end-to-end and the
assertions read the ``StubActuator`` — the same surface production code
drives. Task E2 (extracting ``executor.py`` out of ``controller.py``) is
gated on this file existing and passing.

Scenario provenance: each scenario below was empirically verified against the
real DP before being written down here (not hand-waved) — see the case
docstrings for the economic mechanism that makes the outcome unambiguous.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone, UTC

import pytest

from custom_components.anker_x1_smartgrid import const
from custom_components.anker_x1_smartgrid import controller as ctrl_mod
from custom_components.anker_x1_smartgrid import executor, scheduler
from custom_components.anker_x1_smartgrid.controller import Controller
from custom_components.anker_x1_smartgrid.models import (
    Config,
    ControllerState,
    ExportState,
    PlanState,
)
from tests.helpers import StubActuator, StubHass, StubRecorder, StubStore


# ---------------------------------------------------------------------------
# Harness — built on the shared stubs (tests/helpers.py); NOT importing
# tests/test_controller_export_executor.py's _patched_compute_decision or any
# other compute_decision/optimize_grid stub. The DP runs for real every time.
# ---------------------------------------------------------------------------


def _make_cfg(**overrides) -> Config:
    """Config with simple, generous limits so DP arithmetic stays legible.

    max_charge_w == max_export_w == 6000 (== the
    hardware ceiling const.SETPOINT_MAX_W) so a clamped executor setpoint of
    6000 W in the export cases is unambiguously the hardware clamp, not a
    narrower cfg limit.
    """
    defaults = dict(
        capacity_kwh=10.0,
        soc_floor=10.0,
        soc_target=97.0,
        max_charge_w=6000.0,
        max_export_w=6000.0,
        eta_charge=0.92,
        round_trip_eff=0.85,
        cycle_cost_eur_per_kwh=0.04,
        enable_export=True,
        export_fee_eur_per_kwh=0.02,
        export_eps_lo_kwh=0.2,
        export_eps_hi_kwh=0.4,
        export_dwell_min=0,  # no dwell — state transitions are immediate
        min_dwell_min=0,
    )
    defaults.update(overrides)
    return Config(**defaults)  # type: ignore[arg-type]


def _make_controller(hass, actuator=None, cfg_overrides=None):
    """Build a real Controller wired to StubHass/StubActuator/StubRecorder/StubStore."""
    data = {
        const.CONF_ENT_SOC: "sensor.soc",
        const.CONF_ENT_METER_POWER: "sensor.meter_power",
        const.CONF_ENT_PRICE: "sensor.price",
        const.CONF_ENT_PV_TODAY: [],
        const.CONF_ENT_PV_TOMORROW: [],
        const.CONF_ENT_SUN: "sun.sun",
        const.CONF_ENT_BATTERY_POWER: "sensor.battery_power",
        const.CONF_ENT_PV_POWER: "sensor.pv_power",
        const.CONF_ENT_INVERTER_LOSS: "sensor.inverter_loss",
        const.CONF_ENT_SETPOINT: "number.setpoint",
        const.CONF_ENT_ENGAGE: "switch.engage",
        const.CONF_ENT_WORKMODE: "select.workmode",
        const.CONF_ENT_IRRADIANCE: "sensor.irradiance",
        const.CONF_ENT_TEMP: "weather.home",
        const.CONF_ENT_EXPORT_PRICE: "sensor.export_price",
    }
    act = actuator or StubActuator()
    ctrl = Controller(
        hass=hass,
        data=data,
        recorder=StubRecorder(),
        actuator=act,
        store=StubStore(),
    )
    ctrl.cfg = _make_cfg(**(cfg_overrides or {}))
    return ctrl, act


def _seed_price_forecast(hass, now: datetime, prices: list[float]) -> None:
    """Seed sensor.price with a forecast attribute — the real coordinator-read path
    (coordinator.read_price_slots) parses this into PriceSlot objects for the DP."""
    hass.set_state(
        "sensor.price",
        str(prices[0]),
        {
            "forecast": [
                {
                    "datetime": (now + timedelta(hours=i)).isoformat(),
                    "electricity_price": int(p * const.PRICE_SCALE),
                }
                for i, p in enumerate(prices)
            ]
        },
    )


def _seed_common(hass, now: datetime, *, soc: str, export_price: str, sunset_h: float = 8.0) -> None:
    """States every scenario needs: SoC, meter, PV/battery telemetry, sun, export price.

    PV/meter/battery are all zero so the DP's PV/load arithmetic stays simple
    and the scenario's outcome is driven entirely by price + SoC, not solar.
    """
    hass.set_state("sensor.soc", soc)
    hass.set_state("sensor.meter_power", "0.0")
    hass.set_state("sensor.pv_power", "0.0")
    hass.set_state("sensor.battery_power", "0.0")
    hass.set_state("sensor.irradiance", "0.0")
    hass.set_state("weather.home", "clear", {"temperature": 15.0})
    hass.set_state("sensor.export_price", export_price)
    sunset_iso = (now + timedelta(hours=sunset_h)).isoformat()
    hass.set_state("sun.sun", "above_horizon", {"next_setting": sunset_iso})


# ---------------------------------------------------------------------------
# Case 1 — cheap-hour grid charge (real DP → FORCING → engage_and_charge)
# ---------------------------------------------------------------------------


class TestCheapHourGridCharge:
    """Low SoC + cheap NOW / expensive later ⇒ real DP puts the charge kWh in
    the current hour ⇒ decide_state FORCES ⇒ engage_and_charge fires.

    Mechanism: with soc=15% (deep below soc_target=97%) and hour 0 priced far
    below every other window hour (0.05 vs 0.35), the DP's arbitrage math has
    no cheaper hour to defer to and no reason to wait — charging now is
    strictly dominant. Verified empirically against the real DP before
    writing this test (see module docstring).
    """

    BASE = datetime(2026, 6, 25, 3, 0, tzinfo=UTC)  # 03:00 UTC, cheap overnight hour

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_forcing_charge_respects_max_charge_w(self, monkeypatch):
        monkeypatch.setattr(ctrl_mod.dt_util, "utcnow", lambda: self.BASE)

        hass = StubHass()
        ctrl, act = _make_controller(hass)
        _seed_common(hass, self.BASE, soc="15.0", export_price="0.30")
        # Cheap now, expensive for the rest of the window — unambiguous FORCING trigger.
        _seed_price_forecast(hass, self.BASE, [0.05] + [0.35] * 11)
        ctrl.export_state = ExportState(engaged=False, state_since=self.BASE - timedelta(hours=1))

        await ctrl.tick()

        assert ctrl.plan.state is ControllerState.FORCING, (
            f"real DP must select the current cheap hour for charging; got plan.state={ctrl.plan.state}"
        )
        charge_calls = [c for c in act.calls if c[0] == "engage_and_charge"]
        assert len(charge_calls) == 1, f"expected exactly one engage_and_charge call; calls={act.calls}"
        setpoint = charge_calls[0][1]
        # Sign convention: negative = charge (see guard.command_setpoint docstring).
        assert setpoint < 0.0, f"FORCING setpoint must be negative (charge direction); got {setpoint}"
        # Respects cfg.max_charge_w (== solar-ceiling/limit path here, since PV=0
        # keeps the solar-reservation ceiling from ever binding tighter).
        assert abs(setpoint) <= ctrl.cfg.max_charge_w + 1e-6, (
            f"setpoint magnitude {abs(setpoint)} exceeds max_charge_w={ctrl.cfg.max_charge_w}"
        )
        assert not any(c[0] == "engage_export" for c in act.calls), "FORCING must not also call engage_export"

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_forcing_charge_respects_grid_import_limit_w(self, monkeypatch):
        """Executor-layer mirror of regret._max_grid_dc: the live FORCING setpoint
        must not exceed cfg.grid_import_limit_w even when it is narrower than
        cfg.max_charge_w (the inverter rate). PV=0 throughout this scenario
        (see _seed_common), so the whole FORCING request is grid import.
        """
        monkeypatch.setattr(ctrl_mod.dt_util, "utcnow", lambda: self.BASE)

        hass = StubHass()
        ctrl, act = _make_controller(hass, cfg_overrides={"grid_import_limit_w": 2000.0})
        _seed_common(hass, self.BASE, soc="15.0", export_price="0.30")
        _seed_price_forecast(hass, self.BASE, [0.05] + [0.35] * 11)
        ctrl.export_state = ExportState(engaged=False, state_since=self.BASE - timedelta(hours=1))

        await ctrl.tick()

        assert ctrl.plan.state is ControllerState.FORCING, (
            f"real DP must select the current cheap hour for charging; got plan.state={ctrl.plan.state}"
        )
        charge_calls = [c for c in act.calls if c[0] == "engage_and_charge"]
        assert len(charge_calls) == 1, f"expected exactly one engage_and_charge call; calls={act.calls}"
        setpoint = charge_calls[0][1]
        assert setpoint < 0.0, f"FORCING setpoint must be negative (charge direction); got {setpoint}"
        assert ctrl.cfg.grid_import_limit_w < ctrl.cfg.max_charge_w, (
            "test setup must actually put the import limit below the inverter rate"
        )
        assert abs(setpoint) <= ctrl.cfg.grid_import_limit_w + 1e-6, (
            f"setpoint magnitude {abs(setpoint)} exceeds grid_import_limit_w={ctrl.cfg.grid_import_limit_w}"
        )

    def _hvac_controller(self, monkeypatch, hass):
        monkeypatch.setattr(ctrl_mod.dt_util, "utcnow", lambda: self.BASE)
        ctrl, act = _make_controller(
            hass, cfg_overrides={"capacity_kwh": 40.0, "max_charge_w": 11000.0, "grid_import_limit_w": 12000.0}
        )
        _seed_common(hass, self.BASE, soc="15.0", export_price="0.30")
        _seed_price_forecast(hass, self.BASE, [0.05] + [0.35] * 11)
        ctrl.export_state = ExportState(engaged=False, state_since=self.BASE - timedelta(hours=1))
        return ctrl, act

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_forcing_charge_leaves_room_for_house_load(self, monkeypatch):
        """grid_import_limit_w bounds TOTAL meter import: an HVAC step (+4 kW) takes 4 kW off the charge."""
        hass = StubHass()
        ctrl, act = self._hvac_controller(monkeypatch, hass)
        hass.set_state("sensor.meter_power", "1300.0")  # pv 0, battery 0 -> house load 1300 W
        await ctrl.tick()
        act.last_write_at -= const.TICK_SECONDS  # the next tick comes a minute on
        hass.set_state("sensor.meter_power", "5300.0")
        await ctrl.tick()

        assert ctrl.plan.state is ControllerState.FORCING
        assert [c[1] for c in act.calls if c[0] == "engage_and_charge"] == [-10700.0, -6700.0]
        assert not any(c[0] == "release_to_self" for c in act.calls)

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_tick_after_a_meter_cut_keeps_the_charge_down_while_the_meter_sits_at_the_limit(self, monkeypatch):
        """The fast path cuts a load step between ticks; the next tick must not raise the charge back."""
        hass = StubHass()
        ctrl, act = self._hvac_controller(monkeypatch, hass)
        hass.set_state("sensor.meter_power", "1300.0")
        await ctrl.tick()
        assert act.last_setpoint_w == -10700.0
        # +4 kW house load lands mid-tick: the meter reads 16 kW against a 12 kW limit.
        hass.set_state("sensor.battery_power", "-10700.0")
        hass.set_state("sensor.meter_power", "16000.0")
        act.last_write_at = float("-inf")
        await executor.trim_to_meter(ctrl)
        assert act.last_setpoint_w == -6700.0
        hass.set_state("sensor.battery_power", "-6700.0")
        hass.set_state("sensor.meter_power", "12000.0")
        await ctrl.tick()

        assert [c[1] for c in act.calls if c[0] == "engage_and_charge"] == [-10700.0, -6700.0, -6700.0]

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_tick_and_meter_cut_stay_under_the_battery_charge_limit(self, monkeypatch):
        hass = StubHass()
        ctrl, act = self._hvac_controller(monkeypatch, hass)
        ctrl.cfg = Config.from_dict({**asdict(ctrl.cfg), const.CONF_BATTERY_CHARGE_LIMIT_W: 4000.0})
        # The limit bounds grid charging only; the planner keeps the inverter rate for solar.
        assert (ctrl.cfg.max_charge_w, ctrl.cfg.grid_charge_max_w) == (11000.0, 4000.0)
        hass.set_state("sensor.meter_power", "1300.0")
        await ctrl.tick()
        # House jumps by 8 kW: meter 13300 against the 12000 connection limit.
        hass.set_state("sensor.battery_power", "-4000.0")
        hass.set_state("sensor.meter_power", "13300.0")
        act.last_write_at = float("-inf")
        await executor.trim_to_meter(ctrl)
        # Load gone: the tick raises again, but only to the battery limit.
        hass.set_state("sensor.battery_power", "-2700.0")
        hass.set_state("sensor.meter_power", "4000.0")
        await ctrl.tick()
        # 5 kW of PV over the 1.3 kW house: the setpoint is a TOTAL charge target, so solar sits inside the limit.
        hass.set_state("sensor.pv_power", "5000.0")
        hass.set_state("sensor.battery_power", "-4000.0")
        hass.set_state("sensor.meter_power", "300.0")
        await ctrl.tick()

        assert ctrl.plan.state is ControllerState.FORCING
        assert [c[1] for c in act.calls if c[0] == "engage_and_charge"] == [-4000.0, -2700.0, -4000.0, -4000.0]

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_forcing_charge_reads_the_house_draw_off_the_live_meter(self, monkeypatch):
        """A stale PV must not cancel a stale house load: the cap takes the house's draw from the live meter."""
        hass = StubHass()
        ctrl, act = self._hvac_controller(monkeypatch, hass)
        ctrl._last_house_load_w, ctrl._last_pv_w = 800.0, 3000.0
        hass.set_state("sensor.pv_power", "unavailable")
        hass.set_state("sensor.meter_power", "4000.0")
        await ctrl.tick()

        assert ctrl._house_load_fresh is False
        assert ctrl.plan.state is ControllerState.FORCING
        assert [c[1] for c in act.calls if c[0] == "engage_and_charge"] == [-8000.0]

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_forcing_charge_converges_under_the_limit_when_the_pack_overdraws(self, monkeypatch):
        """A pack taking 2.7 % more than commanded must not settle the meter above grid_import_limit_w."""
        hass = StubHass()
        ctrl, act = self._hvac_controller(monkeypatch, hass)
        ctrl.cfg = replace(ctrl.cfg, grid_import_limit_w=10000.0)
        house_w = 1300.0
        for _ in range(5):
            batt_w = 1.027 * act.last_setpoint_w
            hass.set_state("sensor.battery_power", str(batt_w))
            hass.set_state("sensor.meter_power", str(house_w - batt_w))
            await ctrl.tick()

        assert house_w - 1.027 * act.last_setpoint_w <= 10000.0

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_forcing_charge_backs_off_at_once_when_a_tapering_pack_meets_a_load_jump(self, monkeypatch):
        """A pack drawing far less than commanded: the request follows the measured draw, not the stale setpoint."""
        hass = StubHass()
        ctrl, act = self._hvac_controller(monkeypatch, hass)
        ctrl.cfg = replace(ctrl.cfg, grid_import_limit_w=10000.0)
        hass.set_state("sensor.meter_power", "1300.0")
        await ctrl.tick()
        act.last_write_at -= const.TICK_SECONDS  # the next tick comes a minute on
        hass.set_state("sensor.battery_power", "-2000.0")
        hass.set_state("sensor.meter_power", "7300.0")  # house jumped to 5300 W
        await ctrl.tick()

        assert [c[1] for c in act.calls if c[0] == "engage_and_charge"] == [-8700.0, -4700.0]

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_forcing_charge_without_battery_power_trusts_only_a_pinned_pack(self, monkeypatch):
        """No battery reading: an engaged charge pins the pack at its setpoint; a free pack may be feeding the house."""
        hass = StubHass()
        ctrl, act = self._hvac_controller(monkeypatch, hass)
        hass.set_state("sensor.battery_power", "unavailable")
        hass.set_state("sensor.meter_power", "4000.0")
        await ctrl.tick()
        await ctrl.tick()
        hass.set_state("sensor.meter_power", "13000.0")  # 8 kW charge + 5 kW house
        await ctrl.tick()

        assert [c[1] for c in act.calls if c[0] == "engage_and_charge"] == [0.0, -8000.0, -7000.0]


# ---------------------------------------------------------------------------
# Case 2 — export hour (real DP → committed export NOW → engage_export)
# ---------------------------------------------------------------------------


class TestExportHour:
    """High price NOW + high SoC surplus + a cheap trough later in the window
    ⇒ real DP commits the current (peak) hour to export ⇒ engage_export fires,
    clamped to the hardware ceiling.

    Mechanism: soc=85% (well above the reserve the DP must protect for the
    cheap trough at +8h), hour 0 priced far above every other window hour
    (0.60 vs 0.25/0.07) ⇒ discharging now to the grid beats holding for the
    cheap trough (which the DP will simply re-buy cheaply later). Verified
    empirically against the real DP before writing this test.
    """

    BASE = datetime(2026, 6, 22, 14, 0, tzinfo=UTC)  # 14:00 UTC, price peak

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_export_setpoint_clamped_to_hardware_ceiling(self, monkeypatch):
        monkeypatch.setattr(ctrl_mod.dt_util, "utcnow", lambda: self.BASE)

        hass = StubHass()
        # cfg limits are pushed ABOVE the rail so the hardware clamp is the
        # binding term.  They used to both sit at 6000 and coincide with
        # SETPOINT_MAX_W; now that the rail is a backstop above any real
        # hardware (limits are device-derived per install), a cfg at the old
        # default would bind first and the clamp would go unexercised.
        # The pack is widened for the same reason: the executor exports at the
        # DP's committed rate, so at the 10 kWh default the DP's own commitment
        # (~3 kW) would bind long before the rail.  60 kWh above the reserve
        # lets the DP commit past 20 kW in the peak hour.
        ctrl, act = _make_controller(
            hass,
            cfg_overrides={
                "capacity_kwh": 60.0,
                "max_export_w": const.SETPOINT_MAX_W + 5000.0,
                "grid_import_limit_w": const.SETPOINT_MAX_W + 5000.0,
            },
        )
        _seed_common(hass, self.BASE, soc="85.0", export_price="0.55", sunset_h=6.0)
        # Peak now (0.60), mid-range, a cheap trough at +8h (0.07), mid-range tail.
        prices = [0.60] + [0.25] * 7 + [0.07] + [0.25] * 8
        _seed_price_forecast(hass, self.BASE, prices)
        ctrl.export_state = ExportState(engaged=False, state_since=self.BASE - timedelta(hours=1))

        await ctrl.tick()

        assert ctrl.plan.state is not ControllerState.FORCING, (
            f"this scenario must not also trigger a charge; got {ctrl.plan.state}"
        )
        export_calls = [c for c in act.calls if c[0] == "engage_export"]
        assert len(export_calls) == 1, f"expected exactly one engage_export call; calls={act.calls}"
        setpoint = export_calls[0][1]
        # SAFETY-NET: engage_export must be strictly positive (sign convention).
        assert setpoint > 0.0, f"engage_export setpoint must be > 0; got {setpoint}"
        # Min-threshold: comfortably clear of the quantization/eps noise floor.
        assert setpoint >= 100.0, f"export setpoint {setpoint} suspiciously close to zero"
        # Clamped to the hardware ceiling (const.SETPOINT_MAX_W) — cfg limits are
        # equal to it here (6000), so this proves the clamp is actually applied,
        # not merely under it by accident.
        assert setpoint <= const.SETPOINT_MAX_W + 1e-6, (
            f"export setpoint {setpoint} exceeds hardware ceiling {const.SETPOINT_MAX_W}"
        )
        assert setpoint == pytest.approx(const.SETPOINT_MAX_W, abs=1e-6), (
            f"surplus is large enough that the executor should saturate at the "
            f"±{const.SETPOINT_MAX_W}W ceiling; got {setpoint}"
        )
        assert not any(c[0] == "engage_and_charge" for c in act.calls), (
            "export tick must not also call engage_and_charge"
        )

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_export_setpoint_follows_committed_rate(self, monkeypatch):
        """Same scenario at the default 10 kWh pack: the executor exports at the
        rate the real DP committed, not at the cap.

        The DP commits ~3 kW for the peak hour here (the rest of the pack is
        held for the trough at +8h).  Before the rate clamp the executor read
        that commitment as a bare on/off gate and drained at the export cap
        instead — emptying the pack to the ride-out reserve on a plan that
        asked for 3 kWh.  Gross = committed net + house load (300 W seeded).
        """
        monkeypatch.setattr(ctrl_mod.dt_util, "utcnow", lambda: self.BASE)

        hass = StubHass()
        ctrl, act = _make_controller(
            hass,
            cfg_overrides={
                "max_export_w": const.SETPOINT_MAX_W + 5000.0,
                "grid_import_limit_w": const.SETPOINT_MAX_W + 5000.0,
                # The trough at +8h is out of reach, so the ride-out reserve holds the rest.
                "backup_reserve_refill_h": 1.0,
            },
        )
        _seed_common(hass, self.BASE, soc="85.0", export_price="0.55", sunset_h=6.0)
        prices = [0.60] + [0.25] * 7 + [0.07] + [0.25] * 8
        _seed_price_forecast(hass, self.BASE, prices)
        ctrl.export_state = ExportState(engaged=False, state_since=self.BASE - timedelta(hours=1))

        await ctrl.tick()

        export_calls = [c for c in act.calls if c[0] == "engage_export"]
        assert len(export_calls) == 1, f"expected exactly one engage_export call; calls={act.calls}"
        setpoint = export_calls[0][1]
        assert setpoint == pytest.approx(3300.0), (
            f"executor must follow the DP's committed rate (3000 net + 300 load comp); got {setpoint}"
        )
        assert setpoint < const.SETPOINT_MAX_W, "the cap must not be the binding term in this scenario"


# ---------------------------------------------------------------------------
# Case 3 — passive hour (real DP → no arbitrage ⇒ no engagement)
# ---------------------------------------------------------------------------


class TestPassiveHour:
    """Flat prices across the whole window + comfortable mid-range SoC ⇒ the
    real DP has no arbitrage opportunity (nothing cheaper to defer to, nothing
    more expensive to sell into) ⇒ zero schedule ⇒ no actuator calls at all.
    """

    BASE = datetime(2026, 6, 25, 12, 0, tzinfo=UTC)

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_flat_prices_comfortable_soc_stays_passive(self, monkeypatch):
        monkeypatch.setattr(ctrl_mod.dt_util, "utcnow", lambda: self.BASE)

        hass = StubHass()
        ctrl, act = _make_controller(hass)
        _seed_common(hass, self.BASE, soc="50.0", export_price="0.20")
        _seed_price_forecast(hass, self.BASE, [0.20] * 12)
        ctrl.export_state = ExportState(engaged=False, state_since=self.BASE - timedelta(hours=1))

        await ctrl.tick()

        assert ctrl.plan.state is ControllerState.PASSIVE, (
            f"flat prices + comfortable SoC must stay PASSIVE; got {ctrl.plan.state}"
        )
        assert act.calls == [], f"no arbitrage opportunity ⇒ no actuator engagement at all; calls={act.calls}"
        assert not ctrl.export_state.engaged, "export_state must not report engaged"


# ---------------------------------------------------------------------------
# Case 4 — anti-fight: stale FORCING residue vs real DP wanting export NOW
# ---------------------------------------------------------------------------


class TestAntiFightExportWinsOverStaleForcing:
    """A stale FORCING plan (carried over from a previous tick, e.g. a
    deadband-hold that never got reset) must NOT block this tick's export.

    Reuses the exact export-hour price/SoC shape from ``TestExportHour``
    (real DP commits the current peak hour to export), but seeds
    ``ctrl.plan`` as still-FORCING from 20 minutes ago and the actuator as
    already charging, mirroring a stuck prior tick. Because THIS tick's real
    DP decision is not FORCING, ``_tick_impl`` takes the else-branch: it first
    releases the stale FORCING engagement (the FORCING→PASSIVE transition
    safe-release), then runs the export executor, which finds the committed
    export plan and engages. Export must win — the guard fixed in
    memory/executor-charge-export-fight-fixed.md.
    """

    BASE = datetime(2026, 6, 22, 14, 0, tzinfo=UTC)

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_export_wins_and_stale_forcing_is_released(self, monkeypatch):
        monkeypatch.setattr(ctrl_mod.dt_util, "utcnow", lambda: self.BASE)

        hass = StubHass()
        ctrl, act = _make_controller(hass)
        _seed_common(hass, self.BASE, soc="85.0", export_price="0.55", sunset_h=6.0)
        prices = [0.60] + [0.25] * 7 + [0.07] + [0.25] * 8
        _seed_price_forecast(hass, self.BASE, prices)

        # Stale residue: a previous tick left the controller FORCING (charging)
        # even though NOTHING about the seeded inputs would make the current
        # real DP choose FORCING (verified by TestExportHour above using the
        # identical price/SoC shape).
        ctrl.plan = PlanState(ControllerState.FORCING, self.BASE - timedelta(minutes=20), ())
        ctrl.export_state = ExportState(engaged=False, state_since=self.BASE - timedelta(hours=1))
        act.engaged = True
        act.last_setpoint_w = -6000.0

        await ctrl.tick()

        assert ctrl.plan.state is not ControllerState.FORCING, (
            f"the real DP does not select this hour for charging; the stale "
            f"FORCING residue must not survive the tick. got {ctrl.plan.state}"
        )

        release_idx = next(
            (i for i, c in enumerate(act.calls) if c[0] == "release_to_self"),
            None,
        )
        export_idx = next(
            (i for i, c in enumerate(act.calls) if c[0] == "engage_export"),
            None,
        )
        assert release_idx is not None, (
            f"stale FORCING must be released (FORCING→PASSIVE transition); calls={act.calls}"
        )
        assert export_idx is not None, f"export must win this tick despite the stale FORCING residue; calls={act.calls}"
        assert release_idx < export_idx, (
            f"the stale FORCING release must happen BEFORE the export engages (anti-fight ordering); calls={act.calls}"
        )
        export_setpoint = act.calls[export_idx][1]
        assert export_setpoint > 0.0, f"engage_export setpoint must be > 0; got {export_setpoint}"
        assert not any(c[0] == "engage_and_charge" for c in act.calls), (
            "export must win outright — no engage_and_charge this tick"
        )


# ---------------------------------------------------------------------------
# Case 5 — backup reserve (real DP → hold under the reserve, refill, one release)
# ---------------------------------------------------------------------------


class TestBackupReserve:
    BASE = datetime(2026, 6, 25, 20, 0, tzinfo=UTC)

    async def _tick(self, monkeypatch, ctrl, hass, at, soc, prices):
        monkeypatch.setattr(ctrl_mod.dt_util, "utcnow", lambda: at)
        _seed_common(hass, at, soc=soc, export_price="0.0")
        _seed_price_forecast(hass, at, prices)
        await ctrl.tick()

    @staticmethod
    def _spy_dips(monkeypatch) -> list:
        """Record, per tick, whether the plan runs the pack under the reserve in the slot the hold was asked about."""
        seen: list = []
        real = scheduler.backup_reserve_hold
        monkeypatch.setattr(
            scheduler, "backup_reserve_hold", lambda *a, **kw: seen.append(kw["dips"]) or real(*a, **kw)
        )
        return seen

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_holds_until_the_cheap_slot_refills_then_releases_once(self, monkeypatch):
        hass = StubHass()
        ctrl, act = _make_controller(
            hass, cfg_overrides={"backup_reserve_soc": 30.0, "enable_export": False, "export_dwell_min": 15}
        )
        ctrl.hold_state = ctrl.export_state = ExportState(engaged=False, state_since=self.BASE - timedelta(hours=1))
        ctrl.plan = PlanState(ControllerState.PASSIVE, self.BASE - timedelta(hours=1), ())
        dips = self._spy_dips(monkeypatch)
        prices = [0.30, 0.30, 0.30, 0.02] + [0.30] * 8

        def window(h):
            return prices[h:] + [0.30] * h

        for h in (0, 1, 2):
            await self._tick(monkeypatch, ctrl, hass, self.BASE + timedelta(hours=h), "12.0", window(h))
            assert ctrl.plan.state is not ControllerState.FORCING
        assert [c[0] for c in act.calls] == ["engage_hold"] * 3
        assert dips == [False] * 3  # the plan stops the pack where it starts, under the reserve

        at = self.BASE + timedelta(hours=3)
        await self._tick(monkeypatch, ctrl, hass, at, "12.0", window(3))
        assert ctrl.plan.state is ControllerState.FORCING
        assert any(c[0] == "engage_and_charge" for c in act.calls)

        at += timedelta(hours=1)
        # The refill ends just over the reserve: the hold carries straight on, no release yet.
        await self._tick(monkeypatch, ctrl, hass, at, "30.5", window(4))
        assert [c[0] for c in act.calls].count("release_to_self") == 0
        assert ctrl.hold_state.engaged
        assert dips[-1] is False
        await self._tick(monkeypatch, ctrl, hass, at + timedelta(minutes=20), "32.0", window(4))
        names = [c[0] for c in act.calls]
        assert names.count("release_to_self") == 1
        assert not ctrl.hold_state.engaged
        collapsed = [n for i, n in enumerate(names) if i == 0 or n != names[i - 1]]
        assert collapsed == ["engage_hold", "engage_and_charge", "engage_hold", "release_to_self"]

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_planned_dip_runs_under_the_reserve_without_a_hold_then_refills(self, monkeypatch):
        """Peak now, cheap two hours later: the plan spends the reserve and buys it back in the trough."""
        hass = StubHass()
        ctrl, act = _make_controller(
            hass, cfg_overrides={"backup_reserve_soc": 30.0, "enable_export": False, "export_dwell_min": 15}
        )
        ctrl.hold_state = ctrl.export_state = ExportState(engaged=False, state_since=self.BASE - timedelta(hours=1))
        ctrl.plan = PlanState(ControllerState.PASSIVE, self.BASE - timedelta(hours=1), ())
        dips = self._spy_dips(monkeypatch)
        prices = [0.40, 0.40, 0.02, 0.02] + [0.30] * 8

        def window(h):
            return prices[h:] + [0.30] * h

        for h, soc in ((0, "30.0"), (1, "25.0")):
            await self._tick(monkeypatch, ctrl, hass, self.BASE + timedelta(hours=h), soc, window(h))
            assert ctrl.plan.state is ControllerState.PASSIVE
            assert not ctrl.hold_state.engaged
        assert act.calls == []
        assert dips == [True, True]

        await self._tick(monkeypatch, ctrl, hass, self.BASE + timedelta(hours=2), "20.0", window(2))
        assert ctrl.plan.state is ControllerState.FORCING
        assert [c[0] for c in act.calls] == ["engage_and_charge"]

        # A point under the reserve after the trough: the plan stops there again.
        await self._tick(monkeypatch, ctrl, hass, self.BASE + timedelta(hours=4), "29.0", window(4))
        assert ctrl.hold_state.engaged
        assert dips[-1] is False
        assert [c[0] for c in act.calls] == ["engage_and_charge", "engage_hold"]

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def _hourly_ticks(self, monkeypatch, ctrl, hass, prices, ticks):
        for minutes, soc in ticks:
            at = self.BASE + timedelta(minutes=minutes)
            hour = minutes // 60
            monkeypatch.setattr(ctrl_mod.dt_util, "utcnow", lambda at=at: at)
            _seed_common(hass, at, soc=soc, export_price="0.0")
            _seed_price_forecast(hass, self.BASE + timedelta(hours=hour), prices[hour:] + [0.25] * hour)
            await ctrl.tick()
            assert ctrl.plan.state is ControllerState.PASSIVE

    def _hourly_controller(self, hass, held):
        ctrl, act = _make_controller(
            hass,
            cfg_overrides={
                "backup_reserve_soc": 40.0,
                "enable_export": False,
                "export_dwell_min": 15,
                "idle_drain_w": 0.0,
            },
        )
        ctrl.export_state = ExportState(engaged=False, state_since=self.BASE - timedelta(hours=1))
        ctrl.hold_state = ExportState(engaged=held, state_since=self.BASE - timedelta(hours=1))
        ctrl.plan = PlanState(ControllerState.PASSIVE, self.BASE - timedelta(hours=1), ())
        return ctrl, act

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_hourly_dip_makes_no_write_near_the_hour(self, monkeypatch):
        """60-min slots, no standby: a tick 2 minutes before a dip hour ends neither holds nor releases."""
        hass = StubHass()
        ctrl, act = self._hourly_controller(hass, held=False)
        dips = self._spy_dips(monkeypatch)
        ticks = ((0, "40.0"), (30, "38.0"), (58, "36.0"), (60, "35.9"), (118, "32.0"), (120, "31.9"))
        await self._hourly_ticks(monkeypatch, ctrl, hass, [0.40] * 3 + [0.02] * 2 + [0.25] * 19, ticks)
        assert act.calls == []
        assert dips == [True] * 6

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_hourly_hold_at_the_reserve_never_releases_near_the_hour(self, monkeypatch):
        hass = StubHass()
        ctrl, act = self._hourly_controller(hass, held=True)
        await self._hourly_ticks(monkeypatch, ctrl, hass, [0.25] * 24, ((0, "40.0"), (58, "40.0"), (60, "40.0")))
        assert {c[0] for c in act.calls} == {"engage_hold"}
        assert ctrl.hold_state.engaged

    @pytest.mark.e2e
    @pytest.mark.asyncio
    async def test_refill_ticks_are_recorded_as_forcing_not_hold(self, monkeypatch):
        hass = StubHass()
        ctrl, act = _make_controller(
            hass, cfg_overrides={"backup_reserve_soc": 30.0, "enable_export": False, "export_dwell_min": 15}
        )
        ctrl.hold_state = ctrl.export_state = ExportState(engaged=False, state_since=self.BASE - timedelta(hours=1))
        ctrl.plan = PlanState(ControllerState.PASSIVE, self.BASE - timedelta(hours=1), ())
        recorded = []
        original = ctrl._record_sample

        async def spy(now, inputs, **kw):
            recorded.append(kw.get("state"))
            return await original(now, inputs, **kw)

        ctrl._record_sample = spy
        prices = [0.30, 0.30, 0.30, 0.02] + [0.30] * 8
        window = prices[3:] + [0.30] * 3
        at = self.BASE + timedelta(hours=3)
        for i, soc in enumerate(["12.0", "18.0", "24.0"]):
            await self._tick(monkeypatch, ctrl, hass, at + timedelta(minutes=i), soc, window)
            assert not ctrl.hold_state.engaged
        assert [getattr(s, "value", s) for s in recorded] == ["forcing"] * 3
        n0 = len(act.calls)
        await self._tick(monkeypatch, ctrl, hass, at + timedelta(hours=1), "30.5", prices[4:] + [0.30] * 4)
        assert ctrl.hold_state.engaged
        assert [c[0] for c in act.calls[n0:]] == ["engage_hold"]
