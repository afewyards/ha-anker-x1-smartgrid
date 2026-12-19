"""Tests for Anker X1 SmartGrid config flow."""

import dataclasses

import pytest
import voluptuous as vol
from homeassistant import config_entries
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.selector import EntitySelector
from pytest_homeassistant_custom_component.common import MockConfigEntry
from custom_components.anker_x1_smartgrid import const
from custom_components.anker_x1_smartgrid.const import DOMAIN
from custom_components.anker_x1_smartgrid.models import Config
from tests.test_anker_resolver import _register_anker_device
from tests.conftest import ANKER_TEST_ENTITIES
from homeassistant.data_entry_flow import section as _section


def _flat_schema_items(schema_obj):
    """{conf_key: (marker, validator)} across sections and top-level keys."""
    items = {}
    for marker, validator in schema_obj.schema.items():
        if isinstance(validator, _section):
            for m2, v2 in validator.schema.schema.items():
                items[m2.schema] = (m2, v2)
        else:
            items[marker.schema] = (marker, validator)
    return items


def _flat_keys(schema_obj):
    return set(_flat_schema_items(schema_obj))


def _flat_markers(schema_obj):
    return {key: mv[0] for key, mv in _flat_schema_items(schema_obj).items()}


def _nest(flat):
    """Group a flat options dict into the section-nested submit shape."""
    from custom_components.anker_x1_smartgrid.config_flow import OPTIONS_SECTIONS

    key_to_section = {key: name for name, keys in OPTIONS_SECTIONS.items() for key in keys}
    nested = {name: {} for name in OPTIONS_SECTIONS}
    for key, value in flat.items():
        sec = key_to_section.get(key)
        if sec is None:
            nested[key] = value
        else:
            nested[sec][key] = value
    return nested


def _validate_flat(schema_obj, flat):
    """Validate flat input against the sectioned schema; return a flat result."""
    from custom_components.anker_x1_smartgrid.config_flow import _flatten_sections

    return _flatten_sections(schema_obj(_nest(flat)))


def test_sections_cover_all_option_fields():
    from custom_components.anker_x1_smartgrid import config_flow

    fields = config_flow._options_fields({})
    field_keys = {marker.schema for marker in fields}
    section_keys = {k for keys in config_flow.OPTIONS_SECTIONS.values() for k in keys}
    assert field_keys == section_keys
    assert len(section_keys) == 47


def test_options_schema_is_sectioned_devices_expanded():
    from custom_components.anker_x1_smartgrid.config_flow import (
        OPTIONS_SECTIONS,
        SECTION_DEVICES,
        _options_schema,
    )

    schema_obj = _options_schema({})
    top = {k.schema: v for k, v in schema_obj.schema.items()}
    assert set(top) == set(OPTIONS_SECTIONS)
    for name, sec in top.items():
        assert isinstance(sec, _section)
        assert sec.options["collapsed"] is (name != SECTION_DEVICES)


def test_options_schema_offers_restore_workmode_defaulting_to_self_consumption():
    """The mode the battery falls back to when the planner releases is operator-set.

    Defaulting to anything that can grid-charge on its own (App-managed) is
    what produced the 2026-07-30 charge/export pump.
    """
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    assert const.CONF_RESTORE_WORKMODE in _flat_keys(schema_obj)
    out = _validate_flat(schema_obj, {})
    assert out[const.CONF_RESTORE_WORKMODE] == const.WORKMODE_SELF


def test_restore_workmode_rejects_the_engaged_vpp_mode():
    """Restoring into VPP/3rd-party would never release control."""
    import pytest
    import voluptuous as vol
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    with pytest.raises(vol.Invalid):
        _validate_flat(schema_obj, {const.CONF_RESTORE_WORKMODE: "VPP/3rd-party"})


def test_options_schema_excludes_device_derived_limits():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema, _schema

    assert const.CONF_MAX_CHARGE_W not in _flat_keys(_options_schema({}))
    assert const.CONF_MAX_EXPORT_W not in _flat_keys(_options_schema({}))
    install_keys = {k.schema for k in _schema({}).schema}
    assert const.CONF_MAX_CHARGE_W not in install_keys
    assert const.CONF_MAX_EXPORT_W not in install_keys


def test_flatten_sections_roundtrip():
    from custom_components.anker_x1_smartgrid.config_flow import _flatten_sections

    flat = {"soc_floor": 10.0, "soc_target": 90.0, "addon_url": "http://x:8099"}
    assert _flatten_sections(_nest(flat)) == flat


async def test_options_flow_saves_flat_options(hass):
    from custom_components.anker_x1_smartgrid.config_flow import OPTIONS_SECTIONS

    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"], user_input=_nest({const.CONF_SOC_TARGET: 90.0})
    )
    assert result2["type"] == "create_entry"
    assert entry.options[const.CONF_SOC_TARGET] == 90.0
    assert all(key not in OPTIONS_SECTIONS for key in entry.options)
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_user_flow_creates_entry(hass):
    device_id, _ = _register_anker_device(hass)
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    assert result["type"] == "form"
    result2 = await hass.config_entries.flow.async_configure(
        result["flow_id"], user_input={const.CONF_ANKER_DEVICE: device_id}
    )
    assert result2["type"] == "create_entry"
    assert result2["title"] == "Anker X1 SmartGrid"
    assert result2["data"]["soc_target"] == 97.0


async def _create_entry(hass):
    """Helper: run the user flow with a resolved Anker device, return the ConfigEntry."""
    device_id, _ = _register_anker_device(hass)
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    result2 = await hass.config_entries.flow.async_configure(
        result["flow_id"], user_input={const.CONF_ANKER_DEVICE: device_id}
    )
    return result2["result"]


# ---------------------------------------------------------------------------
# P1-T3 — CONF_ENT_WEATHER_FORECAST + CONF_RETENTION_HOURLY_DAYS
# ---------------------------------------------------------------------------


def test_weather_forecast_config_default():
    cfg = Config()
    assert cfg.ent_weather_forecast == "weather.forecast_home"


def test_weather_forecast_config_override():
    cfg = Config.from_dict({"ent_weather_forecast": "weather.other_station"})
    assert cfg.ent_weather_forecast == "weather.other_station"


def test_retention_hourly_days_config_default():
    cfg = Config()
    assert cfg.retention_hourly_days == 730


def test_retention_hourly_days_config_override():
    cfg = Config.from_dict({"retention_hourly_days": 365})
    assert cfg.retention_hourly_days == 365


def test_from_dict_both_new_keys_honored():
    cfg = Config.from_dict(
        {
            "ent_weather_forecast": "weather.custom",
            "retention_hourly_days": 180,
        }
    )
    assert cfg.ent_weather_forecast == "weather.custom"
    assert cfg.retention_hourly_days == 180


def test_schema_includes_weather_forecast():
    from custom_components.anker_x1_smartgrid.config_flow import _schema

    schema_obj = _schema({})
    keys = _flat_keys(schema_obj)
    assert const.CONF_ENT_WEATHER_FORECAST in keys


# ---------------------------------------------------------------------------
# P3-T1 — CONF_ADDON_URL / CONF_ADDON_TIMEOUT
# ---------------------------------------------------------------------------


def test_addon_url_config_default():
    cfg = Config()
    assert cfg.addon_url == "http://local-anker_x1_forecast:8099"


def test_addon_url_config_override():
    cfg = Config.from_dict({"addon_url": "http://192.168.1.100:8099"})
    assert cfg.addon_url == "http://192.168.1.100:8099"


def test_addon_timeout_config_default():
    cfg = Config()
    assert cfg.addon_timeout == 5


def test_addon_timeout_config_override():
    cfg = Config.from_dict({"addon_timeout": 30})
    assert cfg.addon_timeout == 30


def test_addon_config_all_defaults_when_absent():
    """from_dict with unrelated keys leaves all addon fields at defaults."""
    cfg = Config.from_dict({"soc_target": 80.0})
    assert cfg.addon_url == "http://local-anker_x1_forecast:8099"
    assert cfg.addon_timeout == 5


def test_addon_config_all_overrides_honoured():
    cfg = Config.from_dict(
        {
            "addon_url": "http://custom:9000",
            "addon_timeout": 10,
        }
    )
    assert cfg.addon_url == "http://custom:9000"
    assert cfg.addon_timeout == 10


def test_options_schema_includes_addon_url():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    keys = _flat_keys(schema_obj)
    assert const.CONF_ADDON_URL in keys


def test_addon_url_prefilled_default_on_fresh_entry():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    def suggested(defaults):
        return _flat_markers(_options_schema(defaults))[const.CONF_ADDON_URL].description["suggested_value"]

    assert suggested({}) == const.DEFAULT_ADDON_URL
    assert suggested({const.CONF_ADDON_URL: ""}) == ""  # a cleared address stays cleared on reopen


@pytest.mark.parametrize("submitted", [None, "", "   "])
async def test_addon_url_cleared_saves_empty(hass, submitted):
    """The frontend drops an emptied optional text field; that must save "" (add-on off),
    not bring back the stored or default URL."""
    entry = await _create_entry(hass)
    hass.config_entries.async_update_entry(entry, options={**entry.options, const.CONF_ADDON_URL: "http://addon:8099"})
    flat = {const.CONF_SOC_TARGET: 90.0}
    if submitted is not None:
        flat[const.CONF_ADDON_URL] = submitted
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(result["flow_id"], user_input=_nest(flat))
    assert result2["type"] == "create_entry"
    assert entry.options[const.CONF_ADDON_URL] == ""
    assert Config.from_dict({**entry.data, **entry.options}).addon_url == ""
    await _close(hass, entry)


async def test_addon_url_kept_when_submitted(hass):
    entry = await _create_entry(hass)
    hass.config_entries.async_update_entry(entry, options={**entry.options, const.CONF_ADDON_URL: "http://addon:8099"})
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"], user_input=_nest({const.CONF_ADDON_URL: "http://addon:8099"})
    )
    assert result2["type"] == "create_entry"
    assert entry.options[const.CONF_ADDON_URL] == "http://addon:8099"
    await _close(hass, entry)


def test_options_schema_addon_roundtrip():
    """The add-on address must round-trip through the options schema."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    result = _validate_flat(
        schema_obj,
        {
            const.CONF_ADDON_URL: "http://192.168.1.50:8099",
        },
    )
    assert result[const.CONF_ADDON_URL] == "http://192.168.1.50:8099"


# ---------------------------------------------------------------------------
# T0.3 — ent_export_price entity config
# ---------------------------------------------------------------------------


def test_ent_export_price_config_default():
    cfg = Config()
    assert cfg.ent_export_price == const.DEFAULT_ENT_EXPORT_PRICE


def test_ent_export_price_config_override():
    cfg = Config.from_dict({"ent_export_price": "sensor.feed_in"})
    assert cfg.ent_export_price == "sensor.feed_in"


def test_ent_export_price_config_absent_uses_default():
    """from_dict with unrelated keys leaves ent_export_price at default."""
    cfg = Config.from_dict({"soc_target": 80.0})
    assert cfg.ent_export_price == const.DEFAULT_ENT_EXPORT_PRICE


def test_options_schema_includes_ent_export_price():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    keys = _flat_keys(schema_obj)
    assert const.CONF_ENT_EXPORT_PRICE in keys


def test_options_schema_ent_export_price_suggested_value():
    """Export price uses suggested_value (clearable), not hard default."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({"ent_export_price": "sensor.feed_in"})
    schema_keys = _flat_markers(schema_obj)
    key = schema_keys[const.CONF_ENT_EXPORT_PRICE]
    assert key.description["suggested_value"] == "sensor.feed_in"


def test_options_schema_ent_export_price_roundtrip():
    """ent_export_price round-trips through _options_schema validation."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    result = _validate_flat(schema_obj, {const.CONF_ENT_EXPORT_PRICE: "sensor.feed_in"})
    assert result[const.CONF_ENT_EXPORT_PRICE] == "sensor.feed_in"


def test_default_entities_includes_ent_export_price():
    """DEFAULT_ENTITIES must carry the ent_export_price key so it lands in entry.data."""
    assert const.CONF_ENT_EXPORT_PRICE in const.DEFAULT_ENTITIES
    assert const.DEFAULT_ENTITIES[const.CONF_ENT_EXPORT_PRICE] == const.DEFAULT_ENT_EXPORT_PRICE


# ---------------------------------------------------------------------------
# Bug fix — options flow could never be saved on a fresh install: the
# stored ent_export_price default is "" (mirror-import sentinel), a bare
# EntitySelector rejects "" outright ("Entity is neither a valid entity ID
# nor a valid UUID"), and clearing any optional picker hits the same wall.
# ---------------------------------------------------------------------------


async def test_options_save_with_export_price_blank_succeeds(hass):
    """Fresh-install default ent_export_price="" must round-trip through a
    real options-flow save instead of raising an EntitySelector Invalid."""
    entry = await _create_entry(hass)
    assert entry.data[const.CONF_ENT_EXPORT_PRICE] == ""
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest({const.CONF_ENT_EXPORT_PRICE: ""}),
    )
    assert result2["type"] == "create_entry"
    assert entry.options[const.CONF_ENT_EXPORT_PRICE] == ""
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_options_save_with_export_price_omitted_succeeds(hass):
    """An untouched picker (key omitted entirely) must also save cleanly."""
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest({const.CONF_SOC_TARGET: 90.0}),
    )
    assert result2["type"] == "create_entry"
    assert const.CONF_ENT_EXPORT_PRICE not in entry.options or entry.options[const.CONF_ENT_EXPORT_PRICE] == ""
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_options_save_real_export_price_entity_roundtrips(hass):
    """A real entity id must still validate and be stored verbatim."""
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest({const.CONF_ENT_EXPORT_PRICE: "sensor.feed_in"}),
    )
    assert result2["type"] == "create_entry"
    assert entry.options[const.CONF_ENT_EXPORT_PRICE] == "sensor.feed_in"
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


def test_options_schema_stored_blank_export_price_suggests_none():
    """A stored "" must not prefill the picker with an invalid blank value
    (a prefilled "" would just get echoed straight back on save)."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({const.CONF_ENT_EXPORT_PRICE: ""})
    marker = _flat_markers(schema_obj)[const.CONF_ENT_EXPORT_PRICE]
    assert marker.description["suggested_value"] is None


def test_options_schema_stored_blank_price_suggests_none():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({const.CONF_ENT_PRICE: ""})
    marker = _flat_markers(schema_obj)[const.CONF_ENT_PRICE]
    assert marker.description["suggested_value"] is None


def test_options_schema_stored_blank_weather_forecast_suggests_none():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({const.CONF_ENT_WEATHER_FORECAST: ""})
    marker = _flat_markers(schema_obj)[const.CONF_ENT_WEATHER_FORECAST]
    assert marker.description["suggested_value"] is None


def test_options_schema_serializes_for_frontend_with_blank_pickers():
    """Regression guard for the actual fix mechanism: the options schema
    must still convert to the frontend JSON shape (voluptuous_serialize,
    the same helper HA's options-flow HTTP view uses to render the form)
    even when ent_price/ent_export_price/ent_weather_forecast are stored
    blank. A naive vol.Any("", EntitySelector(...)) wrapper passes plain
    vol.Schema validation but crashes this conversion (TypeError from
    voluptuous_serialize's issubclass(..., Enum) fallback), which would
    break the options form's rendering entirely — worse than the bug."""
    import voluptuous_serialize
    from homeassistant.helpers import config_validation as cv
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema(
        {
            const.CONF_ENT_EXPORT_PRICE: "",
            const.CONF_ENT_PRICE: "",
            const.CONF_ENT_WEATHER_FORECAST: "",
        }
    )
    converted = voluptuous_serialize.convert(schema_obj, custom_serializer=cv.custom_serializer)
    assert converted


# ---------------------------------------------------------------------------
# House-load field removed — house load is now computed (resolver-managed
# meter/inverter-loss roles), not a user-configurable entity picker.
# ---------------------------------------------------------------------------


def test_house_load_not_in_initial_schema():
    from custom_components.anker_x1_smartgrid.config_flow import _schema

    install_keys = {k.schema for k in _schema({}).schema}
    assert "ent_house_load" not in install_keys


def test_house_load_not_in_options_schema():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    assert "ent_house_load" not in _flat_keys(_options_schema({}))


def test_meter_power_and_inverter_loss_not_in_any_flow_schema():
    """Resolver-managed Anker roles never appear as pickable flow fields."""
    from custom_components.anker_x1_smartgrid.config_flow import _schema, _options_schema

    install_keys = {k.schema for k in _schema({}).schema}
    options_keys = _flat_keys(_options_schema({}))
    for key in ("ent_meter_power", "ent_inverter_loss"):
        assert key not in install_keys
        assert key not in options_keys


# ---------------------------------------------------------------------------
# Task 5 — CONF_SOC_FLOOR exposed in options flow
# ---------------------------------------------------------------------------


def test_options_schema_exposes_soc_floor():
    """CONF_SOC_FLOOR is settable via the options flow so the live entry can move to 5%."""
    from custom_components.anker_x1_smartgrid import const
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema = _options_schema({})
    keys = _flat_keys(schema)
    assert const.CONF_SOC_FLOOR in keys


# ---------------------------------------------------------------------------
# H1 — Export options in options flow
# ---------------------------------------------------------------------------


def test_options_schema_includes_enable_export():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    keys = _flat_keys(schema_obj)
    assert const.CONF_ENABLE_EXPORT in keys


def test_options_schema_enable_export_default():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    schema_keys = _flat_markers(schema_obj)
    assert schema_keys[const.CONF_ENABLE_EXPORT].default() is True


def test_options_schema_exposes_one_grid_connection_limit():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    keys = _flat_keys(_options_schema({}))
    assert [k for k in keys if k.startswith("grid_")] == [const.CONF_GRID_IMPORT_LIMIT_W]


def test_options_schema_includes_grid_import_limit_w():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    keys = _flat_keys(schema_obj)
    assert const.CONF_GRID_IMPORT_LIMIT_W in keys


def test_options_schema_grid_import_limit_w_default():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    schema_keys = _flat_markers(schema_obj)
    assert schema_keys[const.CONF_GRID_IMPORT_LIMIT_W].default() == const.DEFAULT_GRID_IMPORT_LIMIT_W


def test_options_schema_grid_import_limit_w_roundtrip():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    result = _validate_flat(schema_obj, {const.CONF_GRID_IMPORT_LIMIT_W: 4000.0})
    assert result[const.CONF_GRID_IMPORT_LIMIT_W] == 4000.0


def test_options_schema_grid_import_limit_w_rejects_negative():
    import pytest
    import voluptuous as vol
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    with pytest.raises(vol.Invalid):
        _validate_flat(schema_obj, {const.CONF_GRID_IMPORT_LIMIT_W: -100.0})


def test_options_schema_includes_charge_window_price_band():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    keys = _flat_keys(schema_obj)
    assert const.CONF_CHARGE_WINDOW_PRICE_BAND in keys


def test_options_schema_charge_window_price_band_default():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    schema_keys = _flat_markers(schema_obj)
    assert schema_keys[const.CONF_CHARGE_WINDOW_PRICE_BAND].default() == const.DEFAULT_CHARGE_WINDOW_PRICE_BAND


def test_options_schema_charge_window_price_band_roundtrip():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    result = _validate_flat(schema_obj, {const.CONF_CHARGE_WINDOW_PRICE_BAND: 0.010})
    assert result[const.CONF_CHARGE_WINDOW_PRICE_BAND] == 0.010


def test_options_schema_charge_window_price_band_rejects_negative():
    import pytest
    import voluptuous as vol
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    with pytest.raises(vol.Invalid):
        _validate_flat(schema_obj, {const.CONF_CHARGE_WINDOW_PRICE_BAND: -0.01})


def test_charge_window_price_band_reaches_config_from_options():
    """The option must actually drive cfg.charge_window_price_band.

    Config.from_dict filters by dataclass field name, so the CONF_ key and the
    Config field share a name by design — this test locks that coupling: a UI
    value that never reaches the DP's charge mask would be a silent no-op knob.
    """
    from custom_components.anker_x1_smartgrid.models import Config

    cfg = Config.from_dict({const.CONF_CHARGE_WINDOW_PRICE_BAND: 0.010})
    assert cfg.charge_window_price_band == 0.010


def test_options_schema_includes_cycle_cost_eur_per_kwh():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    keys = _flat_keys(schema_obj)
    assert const.CONF_CYCLE_COST_EUR_PER_KWH in keys


def test_options_schema_cycle_cost_eur_per_kwh_default():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    schema_keys = _flat_markers(schema_obj)
    assert schema_keys[const.CONF_CYCLE_COST_EUR_PER_KWH].default() == const.DEFAULT_CYCLE_COST_EUR_PER_KWH


def test_options_schema_cycle_cost_eur_per_kwh_roundtrip():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    result = _validate_flat(schema_obj, {const.CONF_CYCLE_COST_EUR_PER_KWH: 0.06})
    assert result[const.CONF_CYCLE_COST_EUR_PER_KWH] == 0.06


def test_options_schema_export_all_roundtrip():
    """All export fields round-trip through _options_schema validation."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    result = _validate_flat(
        schema_obj,
        {
            const.CONF_ENABLE_EXPORT: False,
            const.CONF_CYCLE_COST_EUR_PER_KWH: 0.05,
        },
    )
    assert result[const.CONF_ENABLE_EXPORT] is False
    assert result[const.CONF_CYCLE_COST_EUR_PER_KWH] == 0.05


def test_config_reflects_export_defaults():
    """Config model exposes export defaults correctly."""
    cfg = Config()
    assert cfg.enable_export is True
    assert cfg.max_export_w == const.DEFAULT_MAX_EXPORT_W
    assert cfg.cycle_cost_eur_per_kwh == const.DEFAULT_CYCLE_COST_EUR_PER_KWH
    assert cfg.export_dwell_min == const.DEFAULT_EXPORT_DWELL_MIN
    assert cfg.export_eps_lo_kwh == const.DEFAULT_EXPORT_EPS_LO_KWH
    assert cfg.export_eps_hi_kwh == const.DEFAULT_EXPORT_EPS_HI_KWH


def test_config_reflects_submitted_export_values():
    """Config.from_dict correctly applies submitted export values."""
    cfg = Config.from_dict(
        {
            "enable_export": False,
            "max_export_w": 3000.0,
            "cycle_cost_eur_per_kwh": 0.06,
            "export_dwell_min": 10,
            "export_eps_lo_kwh": 0.3,
            "export_eps_hi_kwh": 0.6,
        }
    )
    assert cfg.enable_export is False
    assert cfg.max_export_w == 3000.0
    assert cfg.cycle_cost_eur_per_kwh == 0.06
    assert cfg.export_dwell_min == 10
    assert cfg.export_eps_lo_kwh == 0.3
    assert cfg.export_eps_hi_kwh == 0.6


def test_config_reflects_grid_import_limit_w_default():
    """Config model exposes the import-side mirror's default correctly."""
    cfg = Config()
    assert cfg.grid_import_limit_w == const.DEFAULT_GRID_IMPORT_LIMIT_W
    # Default must stay comfortably above the stock inverter rate so it is
    # inert for existing installs (no plan change) — see const.py comment.
    assert cfg.grid_import_limit_w > const.DEFAULT_MAX_CHARGE_W


def test_config_reflects_submitted_grid_import_limit_w():
    """Config.from_dict correctly applies a submitted grid_import_limit_w."""
    cfg = Config.from_dict({"grid_import_limit_w": 4000.0})
    assert cfg.grid_import_limit_w == 4000.0


def test_stored_import_limit_is_the_connection_limit_both_ways():
    """The stored import limit bounds both directions; the old export key alone is ignored (setup reseeds it)."""
    from custom_components.anker_x1_smartgrid import energy

    cfg = Config.from_dict({"grid_import_limit_w": 11000.0, "grid_export_limit_w": 6000.0, "max_export_w": 13200.0})
    assert energy.grid_charge_request_w(dataclasses.replace(cfg, max_charge_w=20000.0), 0.0) == 11000.0
    assert energy.export_net_target_w(100.0, cfg) == 11000.0
    # Export stays bounded by the device's own rating too.
    assert energy.export_net_target_w(100.0, dataclasses.replace(cfg, max_export_w=6000.0)) == 6000.0


# ---------------------------------------------------------------------------
# Task 5 (co-opt) — CONF_EXPORT_FEE_EUR_PER_KWH exposed in options flow
# ---------------------------------------------------------------------------


def test_options_schema_exposes_export_fee():
    from custom_components.anker_x1_smartgrid import const
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema = _options_schema({})
    keys = _flat_keys(schema)
    assert const.CONF_EXPORT_FEE_EUR_PER_KWH in keys


# ---------------------------------------------------------------------------
# Task 2 — editable tunables + entity dropdowns in the options flow
# ---------------------------------------------------------------------------


def test_options_schema_includes_editable_tunables():
    """capacity_kwh excluded: it is always-derived (Task 8, finding 4.1) — see
    test_options_schema_excludes_capacity_kwh below."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    keys = _flat_keys(_options_schema({}))
    for key in (
        const.CONF_SOC_TARGET,
        const.CONF_ETA_CHARGE,
        const.CONF_RETENTION_DAYS,
        const.CONF_RETENTION_HOURLY_DAYS,
    ):
        assert key in keys


def test_options_schema_includes_entity_dropdowns():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    keys = _flat_keys(_options_schema({}))
    for key in (
        const.CONF_ENT_PV_TODAY,
        const.CONF_ENT_PV_TOMORROW,
        const.CONF_ENT_PV_PEAK_TODAY,
        const.CONF_ENT_PV_PEAK_TOMORROW,
        const.CONF_ENT_PV_POWER,
        const.CONF_ENT_WEATHER_FORECAST,
        const.CONF_ENT_PRICE,
        const.CONF_ENT_EXPORT_PRICE,
    ):
        assert key in keys


def test_options_schema_pv_today_roundtrips_a_list():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    result = _validate_flat(schema_obj, {const.CONF_ENT_PV_TODAY: ["sensor.a", "sensor.b"]})
    assert result[const.CONF_ENT_PV_TODAY] == ["sensor.a", "sensor.b"]


# ---------------------------------------------------------------------------
# PV-multi C — ent_pv_power multi-select picker (options flow, devices section)
# ---------------------------------------------------------------------------


def test_options_schema_includes_pv_power_multiselect():
    """ent_pv_power renders as a multi-select EntitySelector."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    items = _flat_schema_items(schema_obj)
    assert const.CONF_ENT_PV_POWER in items
    _marker, selector = items[const.CONF_ENT_PV_POWER]
    assert isinstance(selector, EntitySelector)
    assert selector.config["multiple"] is True


def test_options_schema_pv_power_in_devices_section():
    from custom_components.anker_x1_smartgrid.config_flow import (
        OPTIONS_SECTIONS,
        SECTION_DEVICES,
    )

    assert const.CONF_ENT_PV_POWER in OPTIONS_SECTIONS[SECTION_DEVICES]


def test_options_schema_pv_power_legacy_string_suggested_as_list():
    """A stored legacy single entity-id string renders prefilled as a one-element list."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({const.CONF_ENT_PV_POWER: "sensor.solar_power"})
    marker = _flat_markers(schema_obj)[const.CONF_ENT_PV_POWER]
    assert marker.description == {"suggested_value": ["sensor.solar_power"]}


def test_options_schema_pv_power_empty_suggests_none():
    """Nothing stored -> suggested_value is None (not []), so the DEFAULT_ENTITIES
    soft-role fallback (resolve_pv_power_entities) stays in effect on save-through."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    marker = _flat_markers(schema_obj)[const.CONF_ENT_PV_POWER]
    assert marker.description == {"suggested_value": None}


def test_options_schema_pv_power_roundtrips_a_list():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    result = _validate_flat(schema_obj, {const.CONF_ENT_PV_POWER: ["sensor.a", "sensor.b"]})
    assert result[const.CONF_ENT_PV_POWER] == ["sensor.a", "sensor.b"]


async def test_options_save_pv_power_two_entities_stores_list(hass):
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest({const.CONF_ENT_PV_POWER: ["sensor.pv_a", "sensor.pv_b"]}),
    )
    assert entry.options[const.CONF_ENT_PV_POWER] == ["sensor.pv_a", "sensor.pv_b"]
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_options_save_pv_power_empty_list_accepted(hass):
    """Saving with no PV-power sensors selected is accepted (falls back to the
    soft-role default at runtime), not rejected as a form error."""
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest({const.CONF_ENT_PV_POWER: []}),
    )
    assert result2["type"] == "create_entry"
    assert entry.options[const.CONF_ENT_PV_POWER] == []
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


def test_options_schema_soc_target_roundtrips():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    result = _validate_flat(schema_obj, {const.CONF_SOC_TARGET: 95.0})
    assert result[const.CONF_SOC_TARGET] == 95.0


# ---------------------------------------------------------------------------
# Task 3 — forecast-service picker + derive-on-save
# ---------------------------------------------------------------------------


def test_options_schema_includes_forecast_service_picker():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    keys = _flat_keys(_options_schema({}))
    assert const.CONF_FORECAST_SERVICE in keys


async def test_options_service_multiselect_derives_and_persists(hass):
    src = MockConfigEntry(domain="open_meteo_solar_forecast", title="Home")
    src.add_to_hass(hass)
    reg = er.async_get(hass)
    for tkey, oid in (
        ("energy_production_today_remaining", "home_energy_production_today_remaining"),
        ("energy_production_tomorrow", "home_energy_production_tomorrow"),
        ("power_highest_peak_time_today", "home_power_highest_peak_time_today"),
        ("power_highest_peak_time_tomorrow", "home_power_highest_peak_time_tomorrow"),
    ):
        reg.async_get_or_create(
            "sensor", src.domain, f"uid_{tkey}", config_entry=src, translation_key=tkey, suggested_object_id=oid
        )
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.config_entries.options.async_configure(
        result["flow_id"], user_input=_nest({const.CONF_FORECAST_SERVICE: [src.entry_id]})
    )
    assert entry.options[const.CONF_ENT_PV_TODAY] == ["sensor.home_energy_production_today_remaining"]
    assert entry.options[const.CONF_ENT_PV_TOMORROW] == ["sensor.home_energy_production_tomorrow"]
    assert entry.options[const.CONF_ENT_PV_PEAK_TODAY] == ["sensor.home_power_highest_peak_time_today"]
    # selection is now PERSISTED (was transient)
    assert entry.options[const.CONF_FORECAST_SERVICE] == [src.entry_id]
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_options_empty_selection_keeps_current_pv(hass):
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest(
            {
                const.CONF_FORECAST_SERVICE: [],
                const.CONF_ENT_PV_TODAY: ["sensor.manual_pv"],
            }
        ),
    )
    assert entry.options[const.CONF_ENT_PV_TODAY] == ["sensor.manual_pv"]
    assert entry.options[const.CONF_FORECAST_SERVICE] == []  # persisted, empty = forget
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_options_missing_peak_drops_peak_list_for_alignment(hass):
    """A source without peak sensors → peak list [] (all-or-nothing), never misaligned."""
    src = MockConfigEntry(domain="open_meteo_solar_forecast", title="Home")
    src.add_to_hass(hass)
    reg = er.async_get(hass)
    for tkey, oid in (
        ("energy_production_today_remaining", "home_energy_production_today_remaining"),
        ("energy_production_tomorrow", "home_energy_production_tomorrow"),
    ):
        reg.async_get_or_create(
            "sensor", src.domain, f"uid_{tkey}", config_entry=src, translation_key=tkey, suggested_object_id=oid
        )
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest(
            {
                const.CONF_FORECAST_SERVICE: [src.entry_id],
                const.CONF_ENT_PV_PEAK_TODAY: ["sensor.manual_peak"],
            }
        ),
    )
    assert entry.options[const.CONF_ENT_PV_TODAY] == ["sensor.home_energy_production_today_remaining"]
    # peak unresolved → dropped to [] to keep index alignment (replaces submitted manual peak)
    assert entry.options[const.CONF_ENT_PV_PEAK_TODAY] == []
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_options_two_sources_union_energy_and_align_peaks(hass):
    reg = er.async_get(hass)
    srcs = []
    for i in (1, 2):
        s = MockConfigEntry(domain="open_meteo_solar_forecast", title=f"Roof{i}")
        s.add_to_hass(hass)
        for tkey in ("energy_production_today_remaining", "power_highest_peak_time_today"):
            reg.async_get_or_create(
                "sensor",
                s.domain,
                f"uid{i}_{tkey}",
                config_entry=s,
                translation_key=tkey,
                suggested_object_id=f"roof{i}_{tkey}",
            )
        srcs.append(s)
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest({const.CONF_FORECAST_SERVICE: [srcs[0].entry_id, srcs[1].entry_id]}),
    )
    assert entry.options[const.CONF_ENT_PV_TODAY] == [
        "sensor.roof1_energy_production_today_remaining",
        "sensor.roof2_energy_production_today_remaining",
    ]
    assert entry.options[const.CONF_ENT_PV_PEAK_TODAY] == [
        "sensor.roof1_power_highest_peak_time_today",
        "sensor.roof2_power_highest_peak_time_today",
    ]
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_options_unchanged_selection_does_not_rebuild(hass):
    src = MockConfigEntry(domain="open_meteo_solar_forecast", title="Home")
    src.add_to_hass(hass)
    reg = er.async_get(hass)
    reg.async_get_or_create(
        "sensor",
        src.domain,
        "uid_today",
        config_entry=src,
        translation_key="energy_production_today_remaining",
        suggested_object_id="home_energy_production_today_remaining",
    )
    entry = await _create_entry(hass)
    r1 = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.config_entries.options.async_configure(
        r1["flow_id"], user_input=_nest({const.CONF_FORECAST_SERVICE: [src.entry_id]})
    )
    # Re-open, same selection but a hand-edited PV list → NOT rebuilt/clobbered.
    r2 = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.config_entries.options.async_configure(
        r2["flow_id"],
        user_input=_nest(
            {
                const.CONF_FORECAST_SERVICE: [src.entry_id],
                const.CONF_ENT_PV_TODAY: ["sensor.hand_added"],
            }
        ),
    )
    assert entry.options[const.CONF_ENT_PV_TODAY] == ["sensor.hand_added"]
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


def test_options_schema_forecast_service_is_multiselect_no_sentinel():
    from homeassistant.helpers.selector import SelectSelector
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema = _options_schema({})
    _marker, selector = _flat_schema_items(schema)[const.CONF_FORECAST_SERVICE]
    assert isinstance(selector, SelectSelector)
    assert selector.config["multiple"] is True
    assert all(o["value"] != "__keep__" for o in selector.config["options"])


def test_options_schema_stored_selection_filtered_to_available():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    # stored has a gone id + a live one; only the live one survives as suggested_value
    services = [("live-id", "Roof", "open_meteo_solar_forecast")]
    schema = _options_schema({const.CONF_FORECAST_SERVICE: ["gone-id", "live-id"]}, services=services)
    marker, _selector = _flat_schema_items(schema)[const.CONF_FORECAST_SERVICE]
    assert marker.description["suggested_value"] == ["live-id"]


# ---------------------------------------------------------------------------
# Task 1: Part B — Entity selector alignment
# ---------------------------------------------------------------------------


def test_export_price_uses_entity_selector():
    """CONF_ENT_EXPORT_PRICE should render as an EntitySelector, not cv.string."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema = _options_schema({})
    _marker, validator = _flat_schema_items(schema)["ent_export_price"]
    assert isinstance(validator, EntitySelector)


# ---------------------------------------------------------------------------
# Task 2A — Dropdown label format + sentinel rename
# ---------------------------------------------------------------------------


def test_options_schema_forecast_service_label_includes_integration_name():
    """Service option labels must be '{title} — {IntegrationName}'."""
    from homeassistant.helpers.selector import SelectSelector
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    services = [("entry-123", "My Roof", "open_meteo_solar_forecast")]
    schema = _options_schema({}, services=services)
    _marker, selector = _flat_schema_items(schema)[const.CONF_FORECAST_SERVICE]
    assert isinstance(selector, SelectSelector)
    opt = next(o for o in selector.config["options"] if o["value"] == "entry-123")
    assert opt["label"] == "My Roof — Open-Meteo"


# ---------------------------------------------------------------------------
# Anker device picker — schema presence
# ---------------------------------------------------------------------------


def test_user_schema_includes_anker_device():
    from homeassistant.helpers.selector import DeviceSelector
    from custom_components.anker_x1_smartgrid.config_flow import _schema

    schema = _schema({})
    key = next(k for k in schema.schema if k.schema == const.CONF_ANKER_DEVICE)
    assert isinstance(schema.schema[key], DeviceSelector)


def test_options_schema_includes_anker_device():
    from homeassistant.helpers.selector import DeviceSelector
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema = _options_schema({})
    _marker, selector = _flat_schema_items(schema)[const.CONF_ANKER_DEVICE]
    assert isinstance(selector, DeviceSelector)


def test_anker_device_selector_filters_integration():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema = _options_schema({})
    _marker, selector = _flat_schema_items(schema)[const.CONF_ANKER_DEVICE]
    assert selector.config["integration"] == const.ANKER_X1_DOMAIN


# ---------------------------------------------------------------------------
# Anker device picker — flow wiring (Task 3)
# ---------------------------------------------------------------------------


async def test_user_flow_with_device_resolves_into_data(hass):
    device_id, _ = _register_anker_device(hass, capacity_state="15.0")
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    result2 = await hass.config_entries.flow.async_configure(
        result["flow_id"], user_input={const.CONF_ANKER_DEVICE: device_id}
    )
    assert result2["type"] == "create_entry"
    data = result2["data"]
    assert data[const.CONF_ENT_SOC] == "sensor.anker_x1_battery_soc"
    assert data[const.CONF_ENT_SETPOINT] == "number.anker_x1_battery_setpoint_charge_discharge"
    assert data[const.CONF_ENT_ENGAGE] == "switch.anker_x1_modbus_control_hand_battery_to_ha_vpp"
    assert data[const.CONF_CAPACITY_KWH] == 15.0
    assert data[const.CONF_ANKER_DEVICE] == device_id


async def test_user_flow_missing_role_shows_error(hass):
    device_id, _ = _register_anker_device(hass, drop=("soc",))
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    result2 = await hass.config_entries.flow.async_configure(
        result["flow_id"], user_input={const.CONF_ANKER_DEVICE: device_id}
    )
    assert result2["type"] == "form"
    assert result2["errors"] == {"base": "anker_roles_missing"}


def test_user_schema_marks_anker_device_required():
    """Setup requires an Anker device so the 5 roles always resolve."""
    import voluptuous as vol
    from custom_components.anker_x1_smartgrid.config_flow import _schema

    schema = _schema({})
    key = next(k for k in schema.schema if k.schema == const.CONF_ANKER_DEVICE)
    assert isinstance(key, vol.Required)


async def test_user_flow_no_device_blocks_creation(hass):
    """Submitting setup without a device must not create an entry missing the 5
    Anker roles. The Required field is enforced by HA on every flow-manager
    submit (UI + REST/WS), surfacing as InvalidData rather than an entry."""
    import pytest
    from homeassistant.data_entry_flow import InvalidData

    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    with pytest.raises(InvalidData):
        await hass.config_entries.flow.async_configure(result["flow_id"], user_input={})


async def test_options_flow_device_resolves_into_options(hass):
    device_id, _ = _register_anker_device(hass)
    # Entry starts WITHOUT an anker device, so picking one in options is a real
    # change that triggers re-resolution into entry.options. (Setup now requires
    # a device, so this device-less starting state is built directly.)
    entry = MockConfigEntry(domain=DOMAIN, data={**const.DEFAULT_ENTITIES, **ANKER_TEST_ENTITIES})
    entry.add_to_hass(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.config_entries.options.async_configure(
        result["flow_id"], user_input=_nest({const.CONF_ANKER_DEVICE: device_id})
    )
    assert entry.options[const.CONF_ENT_SOC] == "sensor.anker_x1_battery_soc"
    assert entry.options[const.CONF_ANKER_DEVICE] == device_id
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_options_flow_no_device_no_error_no_resolution(hass):
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    res2 = await hass.config_entries.options.async_configure(
        result["flow_id"], user_input=_nest({const.CONF_SOC_FLOOR: 8.0})
    )
    assert res2["type"] == "create_entry"
    assert const.CONF_ENT_SOC not in entry.options  # not a schema field; not resolved
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


# ---------------------------------------------------------------------------
# Task 8 — drop inert capacity option (review finding 4.1)
#
# Capacity is ALWAYS-DERIVED from the Anker nominal-capacity sensor via
# anker_resolver.resolve_anker_config (install-time, and re-resolved
# in-memory on every reload). The options-flow field was inert: voluptuous
# re-fills it from the current merged value on every save, so a "user
# override" was indistinguishable from the resolver-derived default.
# ---------------------------------------------------------------------------


def test_options_schema_excludes_capacity_kwh():
    """The options flow no longer exposes capacity_kwh — it was inert."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    keys = _flat_keys(_options_schema({}))
    assert const.CONF_CAPACITY_KWH not in keys


# ---------------------------------------------------------------------------
# Task 9 — schema range bounds + cross-field soc_floor<soc_target check
# (review finding 4.2)
# ---------------------------------------------------------------------------


async def test_options_flow_rejects_soc_floor_above_target(hass):
    """Same cross-field guard applies to the options flow."""
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest(
            {
                const.CONF_SOC_FLOOR: 30.0,
                const.CONF_SOC_TARGET: 25.0,
            }
        ),
    )
    assert result2["type"] == "form"
    assert result2["errors"] == {"base": "soc_floor_above_target"}
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


def test_options_schema_range_bounds_on_soc_floor_target_eta():
    """Range guards live in the options schema now (install form lost the fields)."""
    import pytest
    import voluptuous as vol
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    with pytest.raises(vol.Invalid):
        _validate_flat(schema_obj, {const.CONF_SOC_FLOOR: 51.0})
    with pytest.raises(vol.Invalid):
        _validate_flat(schema_obj, {const.CONF_SOC_TARGET: 101.0})
    with pytest.raises(vol.Invalid):
        _validate_flat(schema_obj, {const.CONF_ETA_CHARGE: 1.5})
    ok = _validate_flat(schema_obj, {const.CONF_SOC_FLOOR: 10.0, const.CONF_SOC_TARGET: 90.0})
    assert ok[const.CONF_SOC_FLOOR] == 10.0


def test_options_schema_range_bounds_on_calibration_fields():
    """The calibration interval validator rejects just past its edge and accepts the edge itself."""
    import pytest
    import voluptuous as vol
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})

    with pytest.raises(vol.Invalid):
        _validate_flat(schema_obj, {const.CONF_CALIBRATION_INTERVAL_DAYS: 91})
    ok = _validate_flat(schema_obj, {const.CONF_CALIBRATION_INTERVAL_DAYS: 90})
    assert ok[const.CONF_CALIBRATION_INTERVAL_DAYS] == 90


async def test_controller_warns_when_soc_floor_above_firmware_floor(hass, caplog):
    """A soc_floor above the firmware 5% floor logs an INFO about the new
    semantics: soc_floor is export margin only, passive drain modeled to
    firmware floor."""
    import logging
    from unittest.mock import MagicMock
    from custom_components.anker_x1_smartgrid.controller import Controller

    data = dict(const.DEFAULT_ENTITIES)
    data[const.CONF_SOC_FLOOR] = 15.0
    with caplog.at_level(logging.INFO):
        Controller(
            hass=hass,
            data=data,
            recorder=MagicMock(),
            actuator=MagicMock(),
            store=MagicMock(),
        )
    assert any(
        "export margin only" in record.message and "firmware floor" in record.message for record in caplog.records
    )


# ---------------------------------------------------------------------------
# Task 16 — un-filter price pickers + expose round_trip_eff in options
# ---------------------------------------------------------------------------


def test_price_selectors_do_not_filter_by_monetary_device_class():
    """€/kWh tariff sensors (e.g. Zonneplan) carry no device_class, so the
    'monetary' filter used to hide them from the picker. Both price
    selectors must render as plain sensor-domain EntitySelectors now."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema = _options_schema({})
    for conf_key in (const.CONF_ENT_PRICE, const.CONF_ENT_EXPORT_PRICE):
        _marker, selector = _flat_schema_items(schema)[conf_key]
        assert isinstance(selector, EntitySelector)
        assert selector.config.get("device_class") is None
        assert selector.config.get("domain") == ["sensor"]


def test_options_schema_includes_round_trip_eff():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    keys = _flat_keys(schema_obj)
    assert const.CONF_ROUND_TRIP_EFF in keys


def test_options_schema_round_trip_eff_default():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    schema_keys = _flat_markers(schema_obj)
    assert schema_keys[const.CONF_ROUND_TRIP_EFF].default() == const.DEFAULT_ROUND_TRIP_EFF


def test_options_schema_round_trip_eff_rejects_above_range():
    import pytest
    import voluptuous as vol
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    with pytest.raises(vol.Invalid):
        _validate_flat(schema_obj, {const.CONF_ROUND_TRIP_EFF: 1.5})


def test_options_schema_round_trip_eff_accepts_in_range():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    result = _validate_flat(schema_obj, {const.CONF_ROUND_TRIP_EFF: 0.85})
    assert result[const.CONF_ROUND_TRIP_EFF] == 0.85


async def test_controller_no_warning_at_default_soc_floor(hass, caplog):
    """No warning when soc_floor stays at (or below) the firmware floor."""
    import logging
    from unittest.mock import MagicMock
    from custom_components.anker_x1_smartgrid.controller import Controller

    data = dict(const.DEFAULT_ENTITIES)
    with caplog.at_level(logging.WARNING):
        Controller(
            hass=hass,
            data=data,
            recorder=MagicMock(),
            actuator=MagicMock(),
            store=MagicMock(),
        )
    assert not any("firmware" in record.message.lower() for record in caplog.records)


def test_forecast_service_helper_text_present():
    """Verify helper text for forecast_service exists in BOTH the config step and the options section."""
    import json
    import pathlib

    base = pathlib.Path("custom_components/anker_x1_smartgrid")
    for rel in ("strings.json", "translations/en.json"):
        data = json.loads((base / rel).read_text())
        opt_desc = data["options"]["step"]["init"]["sections"]["solar_forecast"]["data_description"]["forecast_service"]
        cfg_desc = data["config"]["step"]["user"]["data_description"]["forecast_service"]
        for desc in (opt_desc, cfg_desc):
            assert "different arrays" in desc and "summed" in desc


def test_strings_cover_all_option_sections_and_fields():
    import json
    import pathlib
    from custom_components.anker_x1_smartgrid.config_flow import OPTIONS_SECTIONS

    strings = json.loads(pathlib.Path("custom_components/anker_x1_smartgrid/strings.json").read_text())
    sections = strings["options"]["step"]["init"]["sections"]
    assert set(sections) == set(OPTIONS_SECTIONS)
    for name, keys in OPTIONS_SECTIONS.items():
        assert sections[name]["name"], name
        assert sections[name]["description"], name
        assert set(sections[name]["data"]) == set(keys), name
        assert set(sections[name]["data_description"]) == set(keys), name


def test_strings_cover_install_fields():
    import json
    import pathlib
    from custom_components.anker_x1_smartgrid.config_flow import _schema

    strings = json.loads(pathlib.Path("custom_components/anker_x1_smartgrid/strings.json").read_text())
    user = strings["config"]["step"]["user"]
    form_keys = {k.schema for k in _schema({}).schema}
    assert set(user["data"]) == form_keys
    assert set(user["data_description"]) == form_keys
    assert "anker_roles_missing" in strings["config"]["error"]
    assert "soc_floor_above_target" in strings["options"]["error"]


def test_en_json_matches_strings_json():
    import json
    import pathlib

    base = pathlib.Path("custom_components/anker_x1_smartgrid")
    strings = json.loads((base / "strings.json").read_text())
    en = json.loads((base / "translations/en.json").read_text())
    assert en == strings


def test_options_schema_exposes_person_entities():
    from custom_components.anker_x1_smartgrid import const
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema = _options_schema({})
    keys = _flat_keys(schema)
    assert const.CONF_PERSON_ENTITIES in keys


def test_options_schema_person_entities_round_trips_selection():
    from custom_components.anker_x1_smartgrid import const
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    chosen = ["person.alice", "person.bob"]
    schema = _options_schema({const.CONF_PERSON_ENTITIES: chosen})
    # suggested_value is carried in the marker description for the person key
    marker, _selector = _flat_schema_items(schema)[const.CONF_PERSON_ENTITIES]
    assert marker.description == {"suggested_value": chosen}


# ---------------------------------------------------------------------------
# Task 3 — shrink install flow to device + core entities
# ---------------------------------------------------------------------------


def test_install_schema_is_minimal_core_fields():
    from custom_components.anker_x1_smartgrid.config_flow import _schema

    keys = {k.schema for k in _schema({}).schema}
    assert keys == {
        const.CONF_ANKER_DEVICE,
        const.CONF_ENT_PRICE,
        const.CONF_ENT_WEATHER_FORECAST,
        const.CONF_FORECAST_SERVICE,
    }


async def test_user_flow_derives_pv_from_forecast_service(hass):
    src = MockConfigEntry(domain="open_meteo_solar_forecast", title="Home")
    src.add_to_hass(hass)
    reg = er.async_get(hass)
    for tkey, oid in (
        ("energy_production_today_remaining", "home_energy_production_today_remaining"),
        ("energy_production_tomorrow", "home_energy_production_tomorrow"),
        ("power_highest_peak_time_today", "home_power_highest_peak_time_today"),
        ("power_highest_peak_time_tomorrow", "home_power_highest_peak_time_tomorrow"),
    ):
        reg.async_get_or_create(
            "sensor", src.domain, f"uid_{tkey}", config_entry=src, translation_key=tkey, suggested_object_id=oid
        )
    device_id, _ = _register_anker_device(hass)
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    result2 = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        user_input={
            const.CONF_ANKER_DEVICE: device_id,
            const.CONF_FORECAST_SERVICE: [src.entry_id],
        },
    )
    assert result2["type"] == "create_entry"
    assert result2["data"][const.CONF_ENT_PV_TODAY] == ["sensor.home_energy_production_today_remaining"]
    assert result2["data"][const.CONF_FORECAST_SERVICE] == [src.entry_id]


def test_options_schema_includes_static_price_fields():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    keys = _flat_keys(_options_schema({}))
    for k in (
        const.CONF_PRICE_MODE,
        const.CONF_STATIC_PRICE_IMPORT,
        const.CONF_STATIC_PRICE_OFFPEAK,
        const.CONF_STATIC_OFFPEAK_HOURS,
        const.CONF_STATIC_PRICE_EXPORT,
    ):
        assert k in keys


async def test_options_static_mode_requires_positive_import(hass):
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest(
            {
                const.CONF_PRICE_MODE: const.PRICE_MODE_STATIC,
                const.CONF_STATIC_PRICE_IMPORT: 0.0,
            }
        ),
    )
    assert result2["type"] == "form"
    assert result2["errors"]["base"] == "static_import_price_required"


async def test_options_static_offpeak_hours_must_parse(hass):
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest(
            {
                const.CONF_PRICE_MODE: const.PRICE_MODE_STATIC,
                const.CONF_STATIC_PRICE_IMPORT: 0.30,
                const.CONF_STATIC_PRICE_OFFPEAK: 0.10,
                const.CONF_STATIC_OFFPEAK_HOURS: "25:00-07:00",
            }
        ),
    )
    assert result2["type"] == "form"
    assert result2["errors"]["base"] == "static_offpeak_hours_invalid"


async def test_options_static_offpeak_requires_positive_price(hass):
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest(
            {
                const.CONF_PRICE_MODE: const.PRICE_MODE_STATIC,
                const.CONF_STATIC_PRICE_IMPORT: 0.30,
                const.CONF_STATIC_PRICE_OFFPEAK: 0.0,
                const.CONF_STATIC_OFFPEAK_HOURS: "01:00-06:00",
            }
        ),
    )
    assert result2["type"] == "form"
    assert result2["errors"]["base"] == "static_offpeak_price_required"


async def test_options_static_mode_valid_saves(hass):
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest(
            {
                const.CONF_PRICE_MODE: const.PRICE_MODE_STATIC,
                const.CONF_STATIC_PRICE_IMPORT: 0.30,
                const.CONF_STATIC_PRICE_OFFPEAK: 0.10,
                const.CONF_STATIC_OFFPEAK_HOURS: "01:00-06:00",
            }
        ),
    )
    assert result2["type"] == "create_entry"
    assert entry.options[const.CONF_PRICE_MODE] == const.PRICE_MODE_STATIC
    assert entry.options[const.CONF_STATIC_PRICE_IMPORT] == 0.30
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_options_sensor_mode_ignores_static_fields(hass):
    """Default price_mode=sensor: a zero static_price_import does NOT error."""
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest(
            {
                const.CONF_PRICE_MODE: const.PRICE_MODE_SENSOR,
                const.CONF_STATIC_PRICE_IMPORT: 0.0,
            }
        ),
    )
    assert result2["type"] == "create_entry"
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


# ---------------------------------------------------------------------------
# A0 — idle_drain_w (constant inverter/BMS standby DC drain, W)
# ---------------------------------------------------------------------------


def test_config_default_idle_drain_zero():
    cfg = Config()
    assert cfg.idle_drain_w == 0.0


def test_idle_drain_w_config_from_dict_roundtrip():
    cfg = Config.from_dict({"idle_drain_w": 130.0})
    assert cfg.idle_drain_w == 130.0


def test_idle_drain_w_config_absent_uses_default():
    """from_dict with unrelated keys leaves idle_drain_w at default."""
    cfg = Config.from_dict({"soc_target": 80.0})
    assert cfg.idle_drain_w == const.DEFAULT_IDLE_DRAIN_W


def test_idle_drain_w_option_accepted():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    keys = _flat_keys(schema_obj)
    assert const.CONF_IDLE_DRAIN_W in keys
    result = _validate_flat(schema_obj, {const.CONF_IDLE_DRAIN_W: 130.0})
    assert result[const.CONF_IDLE_DRAIN_W] == 130.0


def test_idle_drain_w_option_default():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    schema_keys = _flat_markers(schema_obj)
    assert schema_keys[const.CONF_IDLE_DRAIN_W].default() == const.DEFAULT_IDLE_DRAIN_W


def test_idle_drain_w_option_rejects_above_range():
    """Schema must reject idle_drain_w > 500.0."""
    import pytest
    import voluptuous as vol
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    with pytest.raises(vol.Invalid):
        _validate_flat(schema_obj, {const.CONF_IDLE_DRAIN_W: 501.0})


# ---------------------------------------------------------------------------
# Occupancy-wave flags — occ_adapt_fraction, occ_persistence_h,
# current_hour_blend exposed in the options-UI
# schema. These existed as models.Config fields only, so HA silently
# dropped them from the config entry's options on every UI options save
# (live incident). Purely additive: defaults here MUST equal the current
# Config dataclass defaults so an untouched options save is a no-op.
# ---------------------------------------------------------------------------


def test_options_schema_includes_occupancy_wave_flags():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    keys = _flat_keys(_options_schema({}))
    for key in (
        const.CONF_OCC_ADAPT_FRACTION,
        const.CONF_CURRENT_HOUR_BLEND,
    ):
        assert key in keys


def test_options_schema_occupancy_wave_flags_default_matches_config():
    """Schema defaults MUST equal models.Config defaults (parity-safe no-op save)."""
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema
    from custom_components.anker_x1_smartgrid.models import Config

    schema_obj = _options_schema({})
    schema_keys = _flat_markers(schema_obj)
    cfg = Config()
    assert schema_keys[const.CONF_OCC_ADAPT_FRACTION].default() == cfg.occ_adapt_fraction
    assert schema_keys[const.CONF_CURRENT_HOUR_BLEND].default() == cfg.current_hour_blend


def test_options_schema_occupancy_wave_flags_in_forecast_storage_section():
    from custom_components.anker_x1_smartgrid.config_flow import OPTIONS_SECTIONS, SECTION_FORECAST_STORAGE

    for key in (
        const.CONF_OCC_ADAPT_FRACTION,
        const.CONF_CURRENT_HOUR_BLEND,
    ):
        assert key in OPTIONS_SECTIONS[SECTION_FORECAST_STORAGE]


def test_options_schema_occupancy_wave_flags_roundtrip():
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    schema_obj = _options_schema({})
    result = _validate_flat(
        schema_obj,
        {
            const.CONF_OCC_ADAPT_FRACTION: 0.5,
            const.CONF_CURRENT_HOUR_BLEND: True,
        },
    )
    assert result[const.CONF_OCC_ADAPT_FRACTION] == 0.5
    assert result[const.CONF_CURRENT_HOUR_BLEND] is True


async def test_options_flow_saves_occupancy_wave_flags(hass):
    """Regression guard for the live incident: an untouched options save must
    NOT drop these keys (HA silently deletes schema-absent options on save)."""
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest({const.CONF_OCC_ADAPT_FRACTION: 0.3}),
    )
    assert result2["type"] == "create_entry"
    assert entry.options[const.CONF_OCC_ADAPT_FRACTION] == 0.3
    assert const.CONF_CURRENT_HOUR_BLEND in entry.options
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


# ---------------------------------------------------------------------------
# Backup reserve option
# ---------------------------------------------------------------------------


def test_backup_reserve_config_default_off():
    from custom_components.anker_x1_smartgrid.models import Config

    cfg = Config(capacity_kwh=10.0)
    assert cfg.backup_reserve_soc == 0.0
    assert cfg.backup_reserve_kwh == 0.0
    assert Config.from_dict({"capacity_kwh": 10.0, "backup_reserve_soc": 30.0}).backup_reserve_kwh == pytest.approx(3.0)


def test_backup_reserve_in_tunables_and_section():
    from custom_components.anker_x1_smartgrid.config_flow import _TUNABLES, OPTIONS_SECTIONS

    validator = next(v for k, _d, v in _TUNABLES if k == const.CONF_BACKUP_RESERVE_SOC)
    assert validator(0) == 0.0
    assert validator(90) == 90.0
    with pytest.raises(vol.Invalid):
        validator(91)
    with pytest.raises(vol.Invalid):
        validator(-1)
    assert any(const.CONF_BACKUP_RESERVE_SOC in keys for keys in OPTIONS_SECTIONS.values())
    refill = next(v for k, _d, v in _TUNABLES if k == const.CONF_BACKUP_RESERVE_REFILL_H)
    assert (refill(1), refill(48)) == (1.0, 48.0)
    for bad in (0, 49):
        with pytest.raises(vol.Invalid):
            refill(bad)
    assert any(const.CONF_BACKUP_RESERVE_REFILL_H in keys for keys in OPTIONS_SECTIONS.values())


async def test_options_flow_backup_reserve_boundary(hass):
    entry = await _create_entry(hass)
    for reserve, ok in ((60.0, False), (59.9, True)):
        result = await hass.config_entries.options.async_init(entry.entry_id)
        res = await hass.config_entries.options.async_configure(
            result["flow_id"],
            user_input=_nest({const.CONF_BACKUP_RESERVE_SOC: reserve, const.CONF_SOC_TARGET: 62.0}),
        )
        if ok:
            assert res["type"] == "create_entry"
        else:
            assert res["type"] == "form"
            assert res["errors"] == {"base": "backup_reserve_too_high"}
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_options_flow_backup_reserve_saved_and_zero_accepted(hass):
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    res = await hass.config_entries.options.async_configure(
        result["flow_id"], user_input=_nest({const.CONF_BACKUP_RESERVE_SOC: 30.0})
    )
    assert res["type"] == "create_entry"
    assert entry.options[const.CONF_BACKUP_RESERVE_SOC] == 30.0
    result = await hass.config_entries.options.async_init(entry.entry_id)
    res = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest({const.CONF_BACKUP_RESERVE_SOC: 0.0, const.CONF_SOC_TARGET: 10.0, const.CONF_SOC_FLOOR: 5.0}),
    )
    assert res["type"] == "create_entry"
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_options_flow_keeps_backup_reserve_refill_h(hass):
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    res = await hass.config_entries.options.async_configure(
        result["flow_id"], user_input=_nest({const.CONF_BACKUP_RESERVE_REFILL_H: 12.0})
    )
    assert res["type"] == "create_entry"
    assert entry.options[const.CONF_BACKUP_RESERVE_REFILL_H] == 12.0
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def _open_options(hass):
    entry = await _create_entry(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    return entry, result


async def _close(hass, entry):
    await hass.async_block_till_done()
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_tracked_devices_without_state_entities_creates_entry(hass):
    entry, result = await _open_options(hass)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest({const.CONF_SOC_TARGET: 88.0, const.CONF_DEVICE_POWER_ENTITIES: ["sensor.pc_power"]}),
    )
    assert result2["type"] == "create_entry"
    assert entry.options[const.CONF_DEVICE_POWER_ENTITIES] == ["sensor.pc_power"]
    assert entry.options[const.CONF_DEVICE_STATE_WATTS] == {}
    assert entry.options[const.CONF_SOC_TARGET] == 88.0
    await _close(hass, entry)


async def test_tracked_devices_state_entities_open_watts_step(hass):
    hass.states.async_set("switch.oven", "off", {"friendly_name": "Oven"})
    hass.states.async_set("sensor.pc_power", "5", {"friendly_name": "PC"})
    entry = await _create_entry(hass)
    hass.config_entries.async_update_entry(entry, options={**entry.options, const.CONF_HISTORY_DAYS: 5})
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest(
            {
                const.CONF_SOC_TARGET: 88.0,
                const.CONF_DEVICE_POWER_ENTITIES: ["sensor.pc_power"],
                const.CONF_DEVICE_STATE_ENTITIES: ["switch.oven", "sensor.pc_power"],
            }
        ),
    )
    assert result2["type"] == "form"
    assert result2["step_id"] == "device_watts"
    assert [k.schema for k in result2["data_schema"].schema] == ["switch.oven"]
    assert "Oven" in result2["description_placeholders"]["devices"]
    assert "PC" not in result2["description_placeholders"]["devices"]
    result3 = await hass.config_entries.options.async_configure(result["flow_id"], user_input={"switch.oven": 2400})
    assert result3["type"] == "create_entry"
    assert entry.options[const.CONF_DEVICE_STATE_WATTS] == {"switch.oven": 2400.0}
    assert entry.options[const.CONF_SOC_TARGET] == 88.0
    assert entry.options[const.CONF_DEVICE_STATE_ENTITIES] == ["switch.oven", "sensor.pc_power"]
    assert entry.options[const.CONF_HISTORY_DAYS] == 5
    assert entry.options[const.CONF_ADDON_URL] == ""  # omitted in the first step
    await _close(hass, entry)


async def test_tracked_devices_wattage_prefilled_and_dropped_with_entity(hass):
    entry, result = await _open_options(hass)
    await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest({const.CONF_DEVICE_STATE_ENTITIES: ["switch.oven", "switch.kettle"]}),
    )
    await hass.config_entries.options.async_configure(
        result["flow_id"], user_input={"switch.oven": 2400, "switch.kettle": 2000}
    )
    assert entry.options[const.CONF_DEVICE_STATE_WATTS] == {"switch.oven": 2400.0, "switch.kettle": 2000.0}

    result = await hass.config_entries.options.async_init(entry.entry_id)
    form = await hass.config_entries.options.async_configure(
        result["flow_id"], user_input=_nest({const.CONF_DEVICE_STATE_ENTITIES: ["switch.oven"]})
    )
    marker = next(iter(form["data_schema"].schema))
    assert marker.default() == 2400.0
    done = await hass.config_entries.options.async_configure(result["flow_id"], user_input={"switch.oven": 2400})
    assert done["type"] == "create_entry"
    assert entry.options[const.CONF_DEVICE_STATE_WATTS] == {"switch.oven": 2400.0}
    await _close(hass, entry)


async def test_tracked_devices_reopen_shows_stored_lists(hass):
    entry, result = await _open_options(hass)
    await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input=_nest({const.CONF_DEVICE_POWER_ENTITIES: ["sensor.pc_power"]}),
    )
    result = await hass.config_entries.options.async_init(entry.entry_id)
    markers = _flat_markers(result["data_schema"])
    assert markers[const.CONF_DEVICE_POWER_ENTITIES].description["suggested_value"] == ["sensor.pc_power"]
    assert markers[const.CONF_DEVICE_STATE_ENTITIES].description["suggested_value"] == []
    await _close(hass, entry)


def test_strings_cover_device_watts_step():
    import json
    import pathlib

    strings = json.loads(pathlib.Path("custom_components/anker_x1_smartgrid/strings.json").read_text())
    step = strings["options"]["step"]["device_watts"]
    assert step["title"] and "{devices}" in step["description"]


# ---------------------------------------------------------------------------
# Form trim and regroup, stored-settings migration
# ---------------------------------------------------------------------------

FIXED_NUMBERS = (
    "export_dwell_min",
    "export_eps_lo_kwh",
    "export_eps_hi_kwh",
    "export_min_block_kwh",
    "export_peak_lookback_h",
    "export_load_comp_factor",
    "charge_trough_lookback_h",
    "reserve_cheap_band",
    "price_history_days",
    "price_blend_weight_today",
    "load_adapt_fade_h",
    "occ_persistence_h",
    "min_train_samples",
    "addon_timeout",
    "soc_drift_deadband_kwh",
    "soc_drift_decay_halflife_h",
    "calibration_top_soc",
    "calibration_dwell_h",
)

FIXED_VALUES = {
    "export_dwell_min": 15,
    "export_eps_lo_kwh": 0.2,
    "export_eps_hi_kwh": 0.4,
    "export_min_block_kwh": 0.5,
    "export_peak_lookback_h": 4,
    "export_load_comp_factor": 1.0,
    "charge_trough_lookback_h": 8,
    "reserve_cheap_band": 0.20,
    "price_history_days": 14,
    "price_blend_weight_today": 0.5,
    "load_adapt_fade_h": 8,
    "occ_persistence_h": 4,
    "min_train_samples": 2000,
    "addon_timeout": 5,
    "soc_drift_deadband_kwh": 0.3,
    "soc_drift_decay_halflife_h": 0.0,
    "calibration_top_soc": 100.0,
    "calibration_dwell_h": 0.5,
}


@pytest.mark.parametrize(("key", "value"), FIXED_VALUES.items())
def test_fixed_numbers_have_their_literal_value(key, value):
    assert getattr(Config(), key) == value


def test_removed_option_keys_cover_the_fixed_numbers():
    from custom_components.anker_x1_smartgrid import REMOVED_OPTION_KEYS

    assert set(FIXED_VALUES) == set(FIXED_NUMBERS)
    assert (
        set(FIXED_NUMBERS)
        | {
            "anticipation_confidence_haircut",
            "anticipation_margin_eur_per_kwh",
            "grid_export_limit_w",
        }
        == REMOVED_OPTION_KEYS
    )


SPEC_SECTIONS = {
    "devices": ("anker_device", "ent_pv_power", "ent_weather_forecast", "person_entities"),
    "tracked_devices": ("device_power_entities", "device_state_entities"),
    "solar_forecast": (
        "forecast_service",
        "ent_pv_today",
        "ent_pv_tomorrow",
        "ent_pv_peak_today",
        "ent_pv_peak_tomorrow",
    ),
    "prices": (
        "price_mode",
        "ent_price",
        "ent_export_price",
        "static_price_import",
        "static_price_offpeak",
        "static_offpeak_hours",
        "static_price_export",
        "export_fee_eur_per_kwh",
        "slot_resolution",
    ),
    "battery_limits": (
        "soc_floor",
        "backup_reserve_soc",
        "backup_reserve_refill_h",
        "soc_target",
        "grid_import_limit_w",
        "battery_charge_limit_w",
        "battery_export_limit_w",
        "restore_workmode",
    ),
    "trading": (
        "enable_export",
        "cycle_cost_eur_per_kwh",
        "charge_margin_eur_per_kwh",
        "charge_window_price_band",
        "export_peak_band_frac",
        "soc_hedge_fraction",
    ),
    "losses_calibration": (
        "eta_charge",
        "round_trip_eff",
        "idle_drain_w",
        "calibration_enabled",
        "calibration_interval_days",
    ),
    "forecast_storage": (
        "load_adapt_fraction",
        "load_adapt_window_h",
        "occ_adapt_fraction",
        "current_hour_blend",
        "addon_url",
        "retention_days",
        "retention_hourly_days",
        "history_days",
    ),
}


def test_section_keys_total():
    from custom_components.anker_x1_smartgrid.config_flow import OPTIONS_SECTIONS

    assert sum(len(v) for v in OPTIONS_SECTIONS.values()) == 47
    assert {name: tuple(keys) for name, keys in OPTIONS_SECTIONS.items()} == SPEC_SECTIONS
    assert list(OPTIONS_SECTIONS) == list(SPEC_SECTIONS)


def test_migrate_v3_pops_fixed_numbers():
    from custom_components.anker_x1_smartgrid import migrate_options_v3

    out = migrate_options_v3(
        {
            "export_dwell_min": 30,
            "grid_export_limit_w": 6000,
            "use_measured_eta": True,
            "soc_floor": 10,
            "device_state_watts": {"switch.x": 5.0},
        }
    )
    assert out == {"use_measured_eta": True, "soc_floor": 10, "device_state_watts": {"switch.x": 5.0}}


@pytest.mark.parametrize("minor", [1, 2])
async def test_migrate_to_v3_cleans_options_and_data(hass, minor):
    entry = MockConfigEntry(
        domain=DOMAIN,
        minor_version=minor,
        data={"export_dwell_min": 30, "soc_target": 90.0},
        options={"grid_export_limit_w": 12000, "min_train_samples": 5, "soc_floor": 10},
    )
    entry.add_to_hass(hass)
    from custom_components.anker_x1_smartgrid import async_migrate_entry

    assert await async_migrate_entry(hass, entry)
    assert entry.minor_version == 3
    assert entry.data == {"soc_target": 90.0}
    assert "grid_export_limit_w" not in entry.options and "min_train_samples" not in entry.options
    assert entry.options["soc_floor"] == 10
    if minor == 1:
        assert entry.options[const.CONF_BATTERY_EXPORT_LIMIT_W] == 12000


def test_old_lab_options_load():
    import json
    from pathlib import Path

    from custom_components.anker_x1_smartgrid import REMOVED_OPTION_KEYS, migrate_options_v3

    raw = json.loads((Path(__file__).parent / "fixtures" / "options-2026-08-01.json").read_text())
    assert "export_dwell_min" in raw
    migrated = migrate_options_v3(raw)
    assert not REMOVED_OPTION_KEYS & set(migrated)
    assert {"use_measured_eta", "reserve_anchor"} <= set(raw) & set(migrated)
    cfg = Config.from_dict(migrated)
    assert cfg.export_dwell_min == const.DEFAULT_EXPORT_DWELL_MIN


async def test_fresh_install_stores_none_of_the_fixed_numbers(hass):
    entry = await _create_entry(hass)
    assert not set(FIXED_NUMBERS) & set(entry.data)
    await _close(hass, entry)


async def test_options_save_roundtrip(hass):
    from custom_components.anker_x1_smartgrid.config_flow import _options_schema

    entry = await _create_entry(hass)
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, const.CONF_DEVICE_STATE_WATTS: {"switch.x": 5.0}}
    )
    flat = {}
    for key, marker in _flat_markers(_options_schema({**entry.data, **entry.options})).items():
        if marker.default is not vol.UNDEFINED:
            flat[key] = marker.default()
        elif (marker.description or {}).get("suggested_value") is not None:
            flat[key] = marker.description["suggested_value"]
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result2 = await hass.config_entries.options.async_configure(result["flow_id"], user_input=_nest(flat))
    assert result2["type"] == "create_entry"
    assert set(entry.options) == set(flat) | {const.CONF_DEVICE_STATE_WATTS}
    assert entry.options[const.CONF_DEVICE_STATE_WATTS] == {}
    await _close(hass, entry)
