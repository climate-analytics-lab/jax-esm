"""Tests for the JCM adapter (:mod:`jem.components.jcm`).

These build a real ``jcm`` model, so they use the smallest configuration
SPEEDY physics supports -- T21 with 5 vertical levels on an aquaplanet --
and share it across the module: construction plus the first compiled step
dominates the runtime.
"""

import logging
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
import pytest
from jcm.date import DateData
from jcm.forcing import ForcingData, TimeSeries
from jcm.model import Model
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.surface.echam.surface_exchange_publisher import (
    EchamSurfaceExchange,
)
from jcm.physics.surface.surface_exchange import (
    SurfaceExchange as JcmSurfaceExchange,
)
from jcm.physics_interface import PhysicsState
from jcm.terrain import TerrainData

from jem.base.component import (
    Component,
    CouplingTime,
    SupportsBind,
    SupportsClockReset,
    SupportsXarray,
    TimeAxis,
)
from jem import constants
from jem.components.jcm import JCMComponent, exchange_fields

START_DATE = jdt.to_datetime("2000-01-01")
COUPLING_TIMESTEP = jdt.to_timedelta(1, "day")

# T21 on jcm's matching (64, 32) nodal grid; 5 levels is the fewest SPEEDY
# physics accepts (its convective cloud-top search needs kx >= 5).
LAYERS = 5
TRUNCATION = 21
GRID_SHAPE = (64, 32)


def _build_model() -> Model:
    coords = get_speedy_coords(layers=LAYERS, spectral_truncation=TRUNCATION)
    return Model(
        coords=coords,
        terrain=TerrainData.aquaplanet(coords),
        start_time=START_DATE,
    )


def _bound_component(model: Model) -> JCMComponent:
    component = JCMComponent(model)
    component.bind(
        coupling_timestep=COUPLING_TIMESTEP,
        start_date=START_DATE,
    )
    return component


def _coupling_time(step: int) -> CouplingTime:
    """Build the clock the coupler hands a component on step ``step``."""
    return CouplingTime(
        step=jnp.int32(step),
        time=START_DATE + jdt.to_timedelta(int(step), "day"),
        dt=86400.0,
    )


@pytest.fixture(scope="module")
def model() -> Model:
    return _build_model()


@pytest.fixture(scope="module")
def component(model) -> JCMComponent:
    return _bound_component(model)


@pytest.fixture(scope="module")
def stepped(component):
    """Two consecutive coupled steps, computed once for several tests."""
    carry0 = component.initialize()
    carry1, diagnostics1 = component.step(carry0, _coupling_time(0))
    carry2, diagnostics2 = component.step(carry1, _coupling_time(1))
    return carry0, carry1, carry2, diagnostics1, diagnostics2


def _build_echam_model() -> Model:
    """Build the smallest real ECHAM configuration jax-gcm's own tests use.

    T21 with ECHAM's standard 47-level hybrid table --
    ``jcm/checkpoint_test.py``'s ``test_echam_round_trip_and_condensate_metadata``
    is the same combination -- and a 30-minute step, the validated ECHAM
    default; one coupling day (``COUPLING_TIMESTEP``) is a whole 48 of them.
    """
    from jcm.physics.echam.echam_levels import get_echam_levels
    from jcm.physics.echam.echam_terms import echam_physics
    from jcm.utils import get_coords

    coords = get_coords(get_echam_levels(47), spectral_truncation=TRUNCATION)
    return Model(
        coords=coords,
        terrain=TerrainData.aquaplanet(coords),
        time_step=30,
        physics=echam_physics(),
        start_time=START_DATE,
    )


@pytest.fixture(scope="module")
def echam_model() -> Model:
    return _build_echam_model()


@pytest.fixture(scope="module")
def echam_component(echam_model) -> JCMComponent:
    return _bound_component(echam_model)


@pytest.fixture(scope="module")
def echam_stepped(echam_component):
    """One real coupled ECHAM step -- expensive, computed once per module.

    A single step is enough to exercise ``JCMDerived``/the surface exchange;
    the two-step scan requirement (CLAUDE.md's "Testing" section) is
    exercised separately, through a real ``Coupler``, by
    ``test_echam_two_coupled_steps_through_a_slab_ocean`` below.
    """
    carry0 = echam_component.initialize()
    carry1, diagnostics1 = echam_component.step(carry0, _coupling_time(0))
    return carry0, carry1, diagnostics1


# --------------------------------------------------------------------------
# Fast tests: no integration.
# --------------------------------------------------------------------------

def test_component_satisfies_protocols(component):
    """The wrapper is what the coupler tests for with ``isinstance``."""
    assert isinstance(component, Component)
    assert isinstance(component, SupportsBind)
    assert isinstance(component, SupportsXarray)
    assert isinstance(component, SupportsClockReset)
    assert component.name == "atm"


def _advanced_carry(component, carry):
    """Return ``carry`` as a run three days in would hold it, built without stepping.

    JCM's own clock (``time`` and ``step``) and the dycore's native elapsed
    counter are what a run advances and what a reset has to put back.
    """
    dycore = component.model.dycore
    state = carry["state"]
    state = dycore.with_sim_time(
        state, dycore.sim_time(state) + jnp.asarray(3 * 86400.0)
    )
    return dict(
        carry,
        state=state,
        time=START_DATE + jdt.to_timedelta(3, "day"),
        step=jnp.int32(144),
    )


def test_restart_clock_puts_jcms_clock_back_at_the_start(component):
    """Time, step and the dycore's own counter are those `initialize` builds."""
    fresh = component.initialize()
    advanced = _advanced_carry(component, fresh)

    reset = component.restart_clock(advanced)

    assert reset["time"] == START_DATE
    assert int(reset["step"]) == 0
    np.testing.assert_array_equal(
        component.model.dycore.sim_time(reset["state"]),
        component.model.dycore.sim_time(fresh["state"]),
    )
    # Functional: the carry it was given still holds the advanced clock.
    assert int(advanced["step"]) == 144


def test_restart_clock_keeps_the_atmospheres_memory(component):
    """Only the clock moves: dycore state, physics carry, derived and forcing stay."""
    fresh = component.initialize()
    advanced = _advanced_carry(component, fresh)
    reset = component.restart_clock(advanced)

    assert jax.tree_util.tree_structure(reset) == jax.tree_util.tree_structure(fresh)
    for key in ("physics", "derived", "forcing"):
        assert reset[key] is advanced[key]
    dycore = component.model.dycore
    # Every leaf of the dycore state but the native elapsed counter is the
    # advanced carry's own.
    zeroed = dycore.with_sim_time(
        advanced["state"], jnp.zeros_like(dycore.sim_time(advanced["state"]))
    )
    for left, right in zip(
        jax.tree_util.tree_leaves(reset["state"]),
        jax.tree_util.tree_leaves(zeroed),
    ):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
    for left, right in zip(
        jax.tree_util.tree_leaves(reset), jax.tree_util.tree_leaves(fresh)
    ):
        assert jnp.shape(left) == jnp.shape(right)
        assert jnp.result_type(left) == jnp.result_type(right)


def test_restart_clock_resets_to_the_date_the_model_was_bound_to():
    """The start is the coupler's start date, which `bind` made the model's own."""
    july = jdt.to_datetime("2000-07-01")
    coords = get_speedy_coords(layers=LAYERS, spectral_truncation=TRUNCATION)
    model = Model(
        coords=coords, terrain=TerrainData.aquaplanet(coords), start_time=july
    )
    component = JCMComponent(model)
    component.bind(coupling_timestep=COUPLING_TIMESTEP, start_date=july)

    reset = component.restart_clock(_advanced_carry(component, component.initialize()))

    assert reset["time"] == july
    assert int(reset["step"]) == 0


def test_step_before_bind_raises(model):
    """Stepping an unregistered component names the fix."""
    component = JCMComponent(model)
    with pytest.raises(RuntimeError, match="bind"):
        component.step({}, _coupling_time(0))


def test_bind_rejects_mismatched_start_date(model):
    """A start-date mismatch names both dates rather than silently drifting."""
    component = JCMComponent(model)
    other = jdt.to_datetime("1990-06-01")
    with pytest.raises(ValueError, match="Start-date mismatch"):
        component.bind(
            coupling_timestep=COUPLING_TIMESTEP,
            start_date=other,
        )


def test_bind_rejects_non_multiple_timestep(model):
    """The coupling interval must be a whole number of model timesteps."""
    component = JCMComponent(model)
    model_seconds = int(model.dt_si.to_timedelta().total_seconds())
    with pytest.raises(ValueError, match="whole multiple"):
        component.bind(
            coupling_timestep=jdt.to_timedelta(model_seconds + 1, "second"),
            start_date=START_DATE,
        )


def test_an_hourly_coupling_interval_steps(model):
    """A sub-daily coupling interval reaches jax-gcm as a whole number of seconds.

    jax-gcm takes the interval as a number of days and refuses one that is
    not a whole number of seconds. An hour is 1/24 of a day, which is not
    exact in float32, so the interval has to be worked out from the
    timedelta's integer seconds; an hourly-coupled atmosphere is what a
    nested or repeated workflow element steps.
    """
    component = JCMComponent(model)
    component.bind(coupling_timestep=jdt.to_timedelta(1, "hour"), start_date=START_DATE)
    assert component._coupling_days * 86400 == 3600.0

    carry, _ = component.step(
        component.initialize(),
        CouplingTime(step=jnp.int32(0), time=START_DATE, dt=3600.0),
    )
    assert int(carry["step"]) > 0


def test_initialize_does_not_integrate(model, monkeypatch):
    """``initialize()`` must build pytrees, not run the model.

    The previous adapter ran a whole coupling interval just to learn the
    shape of the diagnostics dict, which cost a step per run and started
    the atmosphere one interval ahead of the coupler's clock.
    """
    component = _bound_component(model)
    calls = []

    def _spy(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("initialize() integrated the model")

    monkeypatch.setattr(model, "run_from_state_with_carry", _spy)
    carry = component.initialize()

    assert calls == []
    assert set(carry) == {"state", "physics", "time", "step", "derived", "forcing"}
    assert carry["time"] == model.start_time
    assert int(carry["step"]) == 0
    assert carry["derived"].total_heat_flux.shape == GRID_SHAPE


def _jcm_surface_exchange(net_heat_flux, evaporation, precipitation,
                          u0=1.5, v0=-2.5, stress_u=0.08, stress_v=-0.03,
                          wind_reference="lowest_level", **tiles):
    """Build a real jax-gcm ``SurfaceExchange`` with hand-chosen values.

    The other guaranteed fields are filled with placeholders: JEM's
    translation does not read them (see ``exchange_fields``'s docstring).
    ``tiles`` are optional tile fields (``tile_names``, ``tile_fraction``,
    ``*_tile``), absent unless given.
    """
    field = lambda value: jnp.full(GRID_SHAPE, value)  # noqa: E731
    return JcmSurfaceExchange(
        net_heat_flux=field(net_heat_flux),
        sensible_heat_flux=field(0.0),
        latent_heat_flux=field(0.0),
        evaporation=field(evaporation),
        precipitation=field(precipitation),
        stress_u=field(stress_u),
        stress_v=field(stress_v),
        wind_speed=field(float(np.hypot(u0, v0))),
        wind_u=field(u0),
        wind_v=field(v0),
        wind_reference=wind_reference,
        air_reference="lowest_level",
        air_density=field(1.2),
        air_potential_temperature=field(290.0),
        downward_shortwave_flux=field(150.0),
        downward_longwave_flux=field(300.0),
        air_temperature=field(288.0),
        air_specific_humidity=field(0.008),
        surface_pressure=field(1.0e5),
        **tiles,
    )


def _fake_speedy_diagnostics(net_heat_flux=10.0, evaporation=0.002,
                             precipitation=0.008, u0=1.5, v0=-2.5,
                             stress_u=0.08, stress_v=-0.03):
    """Build a diagnostics dict shaped like SPEEDY's real ``surface_exchange`` output.

    The values are already in the contract's units (kg m-2 s-1, positive
    up/down); the wind sits at SPEEDY's own ``wind_reference="lowest_level"``.
    """
    return {
        "surface_exchange": _jcm_surface_exchange(
            net_heat_flux, evaporation, precipitation,
            u0=u0, v0=v0, stress_u=stress_u, stress_v=stress_v,
            wind_reference="lowest_level",
        ),
    }


def _fake_echam_diagnostics(net_heat_flux=7.0, evaporation=0.001,
                            precipitation=0.004, u0=4.0, v0=1.0,
                            stress_u=0.12, stress_v=0.02):
    """Build a diagnostics dict shaped like ECHAM's real ``surface_exchange`` output.

    The wind sits at ECHAM's own ``wind_reference="10m"`` (its
    stability-corrected 10 m reduction).
    """
    return {
        "surface_exchange": _jcm_surface_exchange(
            net_heat_flux, evaporation, precipitation,
            u0=u0, v0=v0, stress_u=stress_u, stress_v=stress_v,
            wind_reference="10m",
        ),
    }


def test_speedy_exchange_shapes_and_signs():
    """Sign flip only: evaporation/precipitation/stress/wind need no unit
    conversion or reshape, because the contract already publishes them in
    JEM's units and on JEM's grid -- see the module docstring's derivation
    table.
    """
    diagnostics = _fake_speedy_diagnostics()
    exchange = exchange_fields.from_diagnostics(diagnostics, nodal_shape=GRID_SHAPE)

    assert exchange.total_heat_flux.shape == GRID_SHAPE
    # jax-gcm's net_heat_flux is positive DOWN into the surface; JEM is up.
    np.testing.assert_allclose(exchange.total_heat_flux, -10.0)
    # Already kg m-2 s-1 and already the convective+large-scale total in the
    # published contract -- no conversion, no manual summing.
    np.testing.assert_allclose(exchange.evaporation, 0.002)
    np.testing.assert_allclose(exchange.precipitation, 0.008)
    # The stress is positive down -- the stress ON the surface -- in both
    # conventions, so it passes through unnegated.
    np.testing.assert_allclose(exchange.eastward_wind_stress, 0.08)
    np.testing.assert_allclose(exchange.northward_wind_stress, -0.03)
    np.testing.assert_allclose(exchange.u0, 1.5)
    np.testing.assert_allclose(exchange.v0, -2.5)
    for field in exchange:
        assert field.shape == GRID_SHAPE


def test_echam_exchange_translates_identically_to_speedy():
    """ECHAM's fluxes AND wind translate through the exact same code path as
    SPEEDY's, with no per-package branch anywhere in ``from_diagnostics``.
    """
    diagnostics = _fake_echam_diagnostics()
    exchange = exchange_fields.from_diagnostics(diagnostics, nodal_shape=GRID_SHAPE)

    # jax-gcm's net_heat_flux is positive DOWN; JEM's total_heat_flux is the
    # negative of it (positive UP) -- same sign flip as the SPEEDY case above.
    np.testing.assert_allclose(exchange.total_heat_flux, -7.0)
    np.testing.assert_allclose(exchange.evaporation, 0.001)
    np.testing.assert_allclose(exchange.precipitation, 0.004)
    np.testing.assert_allclose(exchange.eastward_wind_stress, 0.12)
    np.testing.assert_allclose(exchange.northward_wind_stress, 0.02)
    # ECHAM's wind sits at its own reference (10 m); the value passes through
    # exactly as SPEEDY's lowest-level wind does above.
    np.testing.assert_allclose(exchange.u0, 4.0)
    np.testing.assert_allclose(exchange.v0, 1.0)


def _tiled(sea_value, land_value, land_fraction=0.25):
    """Tile fields over ("sea", "land") whose weighted sum is the grid mean."""
    fraction = jnp.stack([jnp.full(GRID_SHAPE, 1.0 - land_fraction),
                          jnp.full(GRID_SHAPE, land_fraction)], axis=-1)
    tile = lambda sea, land: jnp.stack(  # noqa: E731
        [jnp.full(GRID_SHAPE, sea), jnp.full(GRID_SHAPE, land)], axis=-1)
    mean = (1.0 - land_fraction) * sea_value + land_fraction * land_value
    return mean, fraction, tile


def test_the_ocean_fields_are_the_sea_tile():
    """With SPEEDY's (sea, land) tiles the ``sea_*`` fields are the sea tile,
    in JEM's conventions, while the unprefixed ones stay the grid mean.
    """
    mean_heat, fraction, tile = _tiled(20.0, -40.0)
    mean_evap, _, _ = _tiled(4e-5, 1e-5)
    mean_stress, _, _ = _tiled(0.05, 0.25)
    se = _jcm_surface_exchange(
        mean_heat, mean_evap, 1e-5, stress_u=mean_stress, stress_v=-mean_stress,
        tile_names=("sea", "land"), tile_fraction=fraction,
        net_heat_flux_tile=tile(20.0, -40.0),
        evaporation_tile=tile(4e-5, 1e-5),
        stress_u_tile=tile(0.05, 0.25), stress_v_tile=tile(-0.05, -0.25))
    se.validate()
    exchange = exchange_fields.from_diagnostics(
        {"surface_exchange": se}, nodal_shape=GRID_SHAPE)

    np.testing.assert_allclose(exchange.sea_total_heat_flux, -20.0)
    np.testing.assert_allclose(exchange.sea_evaporation, 4e-5)
    np.testing.assert_allclose(exchange.sea_eastward_wind_stress, 0.05)
    np.testing.assert_allclose(exchange.sea_northward_wind_stress, -0.05)
    np.testing.assert_allclose(exchange.total_heat_flux, -mean_heat)
    np.testing.assert_allclose(exchange.eastward_wind_stress, mean_stress)
    assert exchange_fields.publishes_sea_tiles(se)
    # The land's evaporation is the land tile, not the cell mean.
    np.testing.assert_allclose(exchange.land_evaporation, 1e-5)
    assert exchange_fields.publishes_land_evaporation(se)
    # The ocean's share and the atmosphere's own land share add up to
    # exactly the grid-cell mean the atmosphere lost, so no part of a coastal
    # cell's flux is applied twice (jax-esm#147).
    land_heat_flux_up = -se.tile("net_heat_flux", "land")
    np.testing.assert_allclose(
        0.75 * exchange.sea_total_heat_flux + 0.25 * land_heat_flux_up,
        exchange.total_heat_flux, rtol=1e-6)
    # ... and the land's heat flux is the land tile in the same convention.
    np.testing.assert_allclose(exchange.land_total_heat_flux, land_heat_flux_up)
    np.testing.assert_allclose(exchange.land_total_heat_flux, 40.0)


def test_water_and_sea_ice_tiles_combine_into_the_sea_part():
    """A package that tiles the sea as water and sea ice (ECHAM's axis) gives
    the ocean their fraction-weighted mean over the sea part of the cell.
    """
    names = ("water", "sea_ice", "land")
    fraction = jnp.broadcast_to(jnp.array([0.45, 0.15, 0.4]), GRID_SHAPE + (3,))
    values = jnp.broadcast_to(jnp.array([30.0, -10.0, -50.0]), GRID_SHAPE + (3,))
    mean = float(jnp.sum(fraction[0, 0] * values[0, 0]))
    se = _jcm_surface_exchange(
        mean, 0.0, 0.0, tile_names=names, tile_fraction=fraction,
        net_heat_flux_tile=values)

    sea = exchange_fields.sea_tile(se, "net_heat_flux")
    np.testing.assert_allclose(sea, (0.45 * 30.0 - 0.15 * 10.0) / 0.6, rtol=1e-6)
    # Only the heat flux is tiled here, so the reader falls back for the rest.
    assert exchange_fields.sea_tile(se, "evaporation") is None
    assert not exchange_fields.publishes_sea_tiles(se)


def test_without_flux_tiles_the_ocean_fields_are_the_grid_mean():
    """A package with no flux tiles (ECHAM's delivered fluxes) leaves the
    ``sea_*`` fields equal to the grid mean rather than absent.
    """
    exchange = exchange_fields.from_diagnostics(
        _fake_echam_diagnostics(), nodal_shape=GRID_SHAPE)
    np.testing.assert_array_equal(exchange.sea_total_heat_flux, exchange.total_heat_flux)
    # The land's flux falls back to the grid mean the same way.
    np.testing.assert_array_equal(
        exchange.land_total_heat_flux, exchange.total_heat_flux)
    np.testing.assert_array_equal(exchange.sea_evaporation, exchange.evaporation)
    np.testing.assert_array_equal(
        exchange.sea_eastward_wind_stress, exchange.eastward_wind_stress)


def test_what_a_sea_ice_reads_is_the_contracts_own():
    """The state a thermodynamic sea ice reads passes through unchanged: the
    radiation, the wind speed, the surface pressure over p0, and the air over
    the sea part, which with SPEEDY's tiles is the sea tile's.
    """
    _, fraction, tile = _tiled(0.0, 0.0)
    se = _jcm_surface_exchange(
        10.0, 0.0, 0.0, tile_names=("sea", "land"), tile_fraction=fraction,
        air_temperature_tile=tile(271.0, 260.0),
        air_specific_humidity_tile=tile(3e-3, 1e-3),
    ).replace(surface_pressure=jnp.full(GRID_SHAPE, 9.5e4))
    exchange = exchange_fields.from_diagnostics(
        {"surface_exchange": se}, nodal_shape=GRID_SHAPE)

    np.testing.assert_allclose(exchange.downward_shortwave_flux, 150.0)
    np.testing.assert_allclose(exchange.downward_longwave_flux, 300.0)
    np.testing.assert_allclose(exchange.wind_speed, np.hypot(1.5, -2.5), rtol=1e-6)
    np.testing.assert_allclose(exchange.normalized_surface_pressure, 0.95, rtol=1e-6)
    np.testing.assert_allclose(exchange.sea_air_temperature, 271.0)
    np.testing.assert_allclose(exchange.sea_air_specific_humidity, 3e-3)


def test_one_reference_air_stands_for_the_seas_where_the_air_is_untiled():
    """ECHAM's surface layer has one reference air for every tile."""
    exchange = exchange_fields.from_diagnostics(
        _fake_echam_diagnostics(), nodal_shape=GRID_SHAPE)
    np.testing.assert_allclose(exchange.sea_air_temperature, 288.0)
    np.testing.assert_allclose(exchange.sea_air_specific_humidity, 0.008)


def test_liquid_only_precipitation_is_split_by_mitgcm_aims_rule():
    """SPEEDY condenses liquid only: a cell's precipitation is all snow where
    the lowest level brought dry-adiabatically to the surface,
    ``theta (ps / p0)**kappa``, is below 273.15 K, and all rain otherwise.
    """
    import jcm.constants as jcm_constants

    theta = jnp.linspace(265.0, 290.0, GRID_SHAPE[0] * GRID_SHAPE[1]).reshape(GRID_SHAPE)
    se = _jcm_surface_exchange(0.0, 0.0, 2e-5).replace(
        air_potential_temperature=theta,
        surface_pressure=jnp.full(GRID_SHAPE, 9.0e4))
    exchange = exchange_fields.from_diagnostics(
        {"surface_exchange": se}, nodal_shape=GRID_SHAPE)

    surface_air = np.asarray(theta) * 0.9 ** float(jcm_constants.akap)
    snow = surface_air < exchange_fields.SNOW_TEMPERATURE_THRESHOLD
    assert snow.any() and (~snow).any()
    np.testing.assert_allclose(np.asarray(exchange.snowfall)[snow], 2e-5)
    np.testing.assert_allclose(np.asarray(exchange.snowfall)[~snow], 0.0)
    np.testing.assert_allclose(
        np.asarray(exchange.rainfall + exchange.snowfall), 2e-5, rtol=1e-6)


def test_a_packages_own_phase_split_is_taken():
    se = _jcm_surface_exchange(0.0, 0.0, 4e-5).replace(
        precip_rain=jnp.full(GRID_SHAPE, 3e-5),
        precip_snow=jnp.full(GRID_SHAPE, 1e-5))
    exchange = exchange_fields.from_diagnostics(
        {"surface_exchange": se}, nodal_shape=GRID_SHAPE)
    np.testing.assert_allclose(exchange.rainfall, 3e-5)
    np.testing.assert_allclose(exchange.snowfall, 1e-5)


def test_the_first_steps_state_fields_are_the_initial_atmospheres(model):
    """Before its first step the atmosphere has published no fluxes, so those
    seed at zero; its state fields seed from the initial atmosphere, not zero,
    or a sea ice's bulk formula would see air at 0 K and 0 Pa.
    """
    import jcm.constants as jcm_constants

    derived = JCMComponent(model).initialize()["derived"]
    state = model.dycore.to_physics_state(model.bootstrap_state()[0])
    lowest_temperature = np.asarray(state.temperature[-1]).reshape(GRID_SHAPE)
    np.testing.assert_allclose(derived.sea_air_temperature, lowest_temperature)
    assert float(derived.sea_air_temperature.min()) > 150.0
    np.testing.assert_allclose(
        derived.normalized_surface_pressure,
        np.asarray(state.normalized_surface_pressure).reshape(GRID_SHAPE))
    np.testing.assert_allclose(
        derived.downward_longwave_flux,
        jcm_constants.sbc * lowest_temperature**4, rtol=1e-6)
    np.testing.assert_allclose(derived.downward_shortwave_flux, 0.0)
    np.testing.assert_allclose(derived.total_heat_flux, 0.0)


def test_the_ice_temperature_is_seeded_with_speedys_own_stand_in():
    """jax-gcm leaves ``sea_ice_temperature`` None without a coupled
    ice; exchanged, it is seeded with what SPEEDY uses in its absence, the
    SST capped at its freezing point, so the first step is the uncoupled one.
    A None field with no known stand-in is refused by name.
    """
    from jcm.physics.surface.speedy_surface_flux import SEA_ICE_FREEZING_TEMPERATURE

    from jem.components.jcm.component import _collapse_exchanged_forcing

    sst = jnp.linspace(268.0, 300.0, GRID_SHAPE[0] * GRID_SHAPE[1]).reshape(GRID_SHAPE)
    forcing = ForcingData.zeros(GRID_SHAPE, sea_surface_temperature=sst)
    assert forcing.sea_ice_temperature is None
    collapsed = _collapse_exchanged_forcing(
        forcing, ("sea_ice_temperature",), START_DATE)
    np.testing.assert_allclose(
        np.asarray(collapsed.sea_ice_temperature),
        np.minimum(np.asarray(sst), SEA_ICE_FREEZING_TEMPERATURE))
    with pytest.raises(ValueError, match="soilw_rel"):
        _collapse_exchanged_forcing(forcing, ("soilw_rel",), START_DATE)


def test_flat_column_diagnostics_reshape_onto_the_grid_with_no_transpose():
    """A column-vectorized package's flat fields land on the right grid cell.

    ECHAM's default composition (``vectorize_columns=True``) publishes every
    guaranteed field flat, ``(ix * il,)`` (see the module docstring's
    "Column-vectorized packages publish flat, not gridded" section) -- this
    pins the reshape against DISTINCT per-column values on a non-square grid,
    so a transpose or a wrong major axis would show up as values landing at
    the wrong ``(ix, il)`` cell, not merely as a shape that happens to have
    the right total size (the fixed-value fake diagnostics elsewhere in this
    module could not tell such a bug apart from a correct reshape).
    """
    ix, il = 3, 2
    ncols = ix * il
    flat = jnp.arange(ncols, dtype=jnp.float32)  # 0, 1, ..., 5
    zeros = jnp.zeros(ncols)
    diagnostics = {
        "surface_exchange": JcmSurfaceExchange(
            net_heat_flux=zeros, sensible_heat_flux=zeros, latent_heat_flux=zeros,
            evaporation=zeros, precipitation=zeros,
            stress_u=10 * flat, stress_v=-10 * flat,
            wind_speed=jnp.hypot(flat, flat), wind_u=flat, wind_v=-flat,
            air_density=zeros, air_potential_temperature=zeros,
            downward_shortwave_flux=zeros, downward_longwave_flux=zeros,
            air_temperature=zeros, air_specific_humidity=zeros,
            surface_pressure=zeros, wind_reference="lowest_level",
            air_reference="speedy_surface_layer",
        ),
    }
    # jax-gcm's own flatten is a plain C-order reshape(ncols) of an (ix, il)
    # array (lon-major); .reshape(ix, il) is its exact inverse, so the
    # expected grid is this same arange reshaped the same way.
    exchange = exchange_fields.from_diagnostics(diagnostics, nodal_shape=(ix, il))

    assert exchange.u0.shape == (ix, il)
    np.testing.assert_array_equal(np.asarray(exchange.u0), flat.reshape(ix, il))
    np.testing.assert_array_equal(np.asarray(exchange.v0), (-flat).reshape(ix, il))
    np.testing.assert_array_equal(
        np.asarray(exchange.eastward_wind_stress), (10 * flat).reshape(ix, il))
    np.testing.assert_array_equal(
        np.asarray(exchange.northward_wind_stress), (-10 * flat).reshape(ix, il))


def test_missing_surface_exchange_raises_jcms_own_key_error():
    """A package that publishes no ``surface_exchange`` at all (Held-Suarez)
    fails with jax-gcm's own pointed error, not a bare ``KeyError``.
    """
    with pytest.raises(KeyError, match="surface_exchange"):
        exchange_fields.from_diagnostics(
            {"radiation": None, "clouds": None}, nodal_shape=GRID_SHAPE)


def test_echam_new_reader_matches_a_real_echam_surface_exchange_step():
    """``from_diagnostics`` against a REAL ``EchamSurfaceExchange`` step's
    output -- evidence that the translation is correct end to end, wind
    included: the diagnostics dict is built by actually calling jax-gcm's own
    ``EchamSurfaceExchange`` term (not a reimplementation of it) on
    hand-chosen inputs, and the expected heat/water/wind values are derived
    by hand from those SAME inputs, following the ECHAM energy balance
    ``EchamSurfaceExchange`` itself documents (net radiation minus the
    turbulent fluxes; stratiform plus convective precipitation; the grid-mean
    10 m wind as the fraction-weighted sum of its tiles).
    """
    ncols, nsfc_type = 4, 3  # water, sea ice, land -- EchamSurfaceExchange's tile order
    shape_3d = (2, ncols)
    state = PhysicsState(
        temperature=jnp.full(shape_3d, 290.0),
        specific_humidity=jnp.full(shape_3d, 0.008),
        u_wind=jnp.zeros(shape_3d),
        v_wind=jnp.zeros(shape_3d),
        geopotential=jnp.zeros(shape_3d),
        normalized_surface_pressure=jnp.ones((ncols,)),
    )
    sensible_heat_flux, latent_heat_flux = 15.0, 85.0
    sw_down, sw_up, lw_down, lw_up = 200.0, 40.0, 300.0, 350.0
    precip_rain, precip_snow, precip_conv = 2e-5, 0.0, 1e-5
    evaporation = 3e-5
    wind_10m_u, wind_10m_v = 4.0, -1.5
    wind_10m = float(np.hypot(wind_10m_u, wind_10m_v))
    # Uniform per-tile wind trivially satisfies the tile invariant
    # (sum(tile_fraction * wind_u_tile) == wind_u) for any fractions that sum
    # to 1 -- the fractions themselves are not otherwise exercised here.
    tile_fraction = jnp.tile(jnp.array([0.6, 0.1, 0.3]), (ncols, 1))
    diagnostics = {
        "surface": SimpleNamespace(
            sensible_heat_flux=jnp.full((ncols,), sensible_heat_flux),
            latent_heat_flux=jnp.full((ncols,), latent_heat_flux),
            evaporation=jnp.full((ncols,), evaporation),
            momentum_flux_u=jnp.full((ncols,), 0.02),
            momentum_flux_v=jnp.full((ncols,), -0.01),
            temperature_2m=jnp.full((ncols,), 288.0),
            humidity_2m=jnp.full((ncols,), 0.008),
        ),
        "vertical_diffusion": SimpleNamespace(
            wind_10m=jnp.full((ncols,), wind_10m),
            wind_10m_u=jnp.full((ncols,), wind_10m_u),
            wind_10m_v=jnp.full((ncols,), wind_10m_v),
            surface_fraction=tile_fraction,
            wind_10m_u_tile=jnp.full((ncols, nsfc_type), wind_10m_u),
            wind_10m_v_tile=jnp.full((ncols, nsfc_type), wind_10m_v),
            wind_10m_tile=jnp.full((ncols, nsfc_type), wind_10m),
            # The open-water speed relative to the ocean current (jax-gcm#915);
            # JEM does not read it, but the publisher does.
            wind_10m_current_relative=jnp.full((ncols,), wind_10m),
        ),
        "radiation": SimpleNamespace(
            surface_sw_down=jnp.full((ncols,), sw_down),
            surface_sw_up=jnp.full((ncols,), sw_up),
            surface_lw_down=jnp.full((ncols,), lw_down),
            surface_lw_up=jnp.full((ncols,), lw_up),
        ),
        "clouds": SimpleNamespace(
            precip_rain=jnp.full((ncols,), precip_rain),
            precip_snow=jnp.full((ncols,), precip_snow),
        ),
        "convection": SimpleNamespace(
            precip_conv=jnp.full((ncols,), precip_conv),
            precip_conv_snow=jnp.zeros((ncols,))),
        "pressure_full": jnp.full(shape_3d, 95000.0),
        "surface_pressure": jnp.full((ncols,), 100000.0),
    }
    _tendency, diagnostics = EchamSurfaceExchange()(
        state, diagnostics, None, None)

    expected_net_heat_flux = (
        (sw_down - sw_up) + (lw_down - lw_up)
        - sensible_heat_flux - latent_heat_flux
    )
    expected_precipitation = precip_rain + precip_snow + precip_conv

    # nodal_shape=(2, 2) stands in for the real (ix, il) grid this flat,
    # column-vectorized diagnostics dict would come from; every value here is
    # uniform across columns, so this checks the translation, not the
    # reshape's index correspondence -- see
    # test_flat_column_diagnostics_reshape_onto_the_grid_with_no_transpose
    # for that.
    exchange = exchange_fields.from_diagnostics(diagnostics, nodal_shape=(2, 2))
    # jax-gcm's net_heat_flux is positive DOWN; JEM's total_heat_flux is its
    # negative (positive UP).
    np.testing.assert_allclose(exchange.total_heat_flux, -expected_net_heat_flux)
    np.testing.assert_allclose(exchange.evaporation, evaporation)
    np.testing.assert_allclose(exchange.precipitation, expected_precipitation)
    np.testing.assert_allclose(exchange.u0, wind_10m_u)
    np.testing.assert_allclose(exchange.v0, wind_10m_v)


# --------------------------------------------------------------------------
# Slow tests: these integrate the model.
# --------------------------------------------------------------------------

@pytest.mark.slow
def test_carry_structure_is_scannable(stepped):
    """A step must return exactly the carry structure, shapes and dtypes it got.

    This is what ``lax.scan`` enforces on the coupled step; checking it here
    localises a failure to this component.
    """
    carry0, carry1, _, _, _ = stepped
    assert jax.eval_shape(lambda: carry0) == jax.eval_shape(lambda: carry1)


@pytest.mark.slow
def test_physics_carry_is_threaded(component, stepped):
    """The cross-step physics carry evolves, and threading it is what stepping means.

    Two things at once: the carry is not a constant (so it genuinely holds
    state), and stepping twice from the initial carry gives the same answer
    as one two-step sequence -- i.e. nothing outside the carry is
    remembered between steps.
    """
    carry0, carry1, carry2, _, _ = stepped

    initial_leaves = jax.tree.leaves(carry0["physics"])
    stepped_leaves = jax.tree.leaves(carry1["physics"])
    assert any(
        not np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(initial_leaves, stepped_leaves)
    ), "the physics carry came back unchanged, so it is not being threaded"

    # Re-running the same two steps by hand must reproduce them exactly:
    # the component holds no hidden state of its own.
    replay1, _ = component.step(carry0, _coupling_time(0))
    replay2, _ = component.step(replay1, _coupling_time(1))
    np.testing.assert_allclose(
        replay2["derived"].total_heat_flux,
        carry2["derived"].total_heat_flux,
        rtol=1e-6, atol=1e-6,
    )
    for expected, actual in zip(jax.tree.leaves(carry2["physics"]),
                                jax.tree.leaves(replay2["physics"])):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected),
                                   rtol=1e-6, atol=1e-6)


@pytest.mark.slow
def test_derived_fields_are_finite_and_consistent(stepped):
    """The published exchange is finite and its freshwater flux is E - P."""
    _, carry1, _, _, _ = stepped
    derived = carry1["derived"]

    for name in ("total_heat_flux", "evaporation", "precipitation",
                 "eastward_wind_stress", "northward_wind_stress", "u0", "v0",
                 "sea_total_heat_flux", "sea_evaporation",
                 "sea_eastward_wind_stress", "sea_northward_wind_stress"):
        field = getattr(derived, name)
        assert field.shape == GRID_SHAPE
        assert bool(jnp.all(jnp.isfinite(field))), name

    np.testing.assert_allclose(
        derived.total_freshwater_flux,
        derived.evaporation - derived.precipitation,
        rtol=1e-6, atol=1e-12,
    )
    np.testing.assert_allclose(
        derived.sea_total_freshwater_flux,
        derived.sea_evaporation - derived.precipitation,
        rtol=1e-6, atol=1e-12,
    )


def test_the_ocean_fluxes_are_speedys_sea_tile(stepped):
    """``JCMDerived``'s ``sea_*`` fields are SPEEDY's published sea tile.

    On this aquaplanet every cell is sea, so the sea tile is also the grid
    mean -- the coast-cell case, where they differ, is pinned against
    hand-built tiles by ``test_the_ocean_fields_are_the_sea_tile``.
    """
    from jcm.physics.surface.surface_exchange import surface_exchange_from

    carry0, carry1, _, _, _ = stepped
    derived = carry1["derived"]
    contract = surface_exchange_from(derived.physics)

    assert exchange_fields.publishes_sea_tiles(contract)
    # The part of the cell they are over: all of it, on an aquaplanet, from
    # the very first exchange (`initialize`) on.
    np.testing.assert_array_equal(np.asarray(derived.sea_fraction), 1.0)
    np.testing.assert_array_equal(np.asarray(carry0["derived"].sea_fraction), 1.0)
    np.testing.assert_array_equal(
        np.asarray(derived.sea_total_heat_flux),
        -np.asarray(contract.tile("net_heat_flux", "sea")))
    np.testing.assert_array_equal(
        np.asarray(derived.sea_evaporation),
        np.asarray(contract.tile("evaporation", "sea")))
    np.testing.assert_array_equal(
        np.asarray(derived.sea_eastward_wind_stress),
        np.asarray(contract.tile("stress_u", "sea")))
    np.testing.assert_allclose(
        derived.sea_total_heat_flux, derived.total_heat_flux, rtol=1e-5, atol=1e-4)


def _build_land_model(land_model: str) -> Model:
    """Build a SPEEDY model with land and the given ``land_model``.

    The terrain mixes all-land, all-sea and fractional cells, so the land and
    sea tiles both matter and the cells where they are weighted are covered.
    """
    from jcm.physics.speedy.speedy_terms import speedy_physics

    coords = get_speedy_coords(layers=LAYERS, spectral_truncation=TRUNCATION)
    ix, il = coords.horizontal.nodal_shape
    fmask = np.zeros((ix, il))
    fmask[: ix // 3, :] = 1.0
    fmask[ix // 3: ix // 2, :] = 0.4
    return Model(
        coords=coords,
        terrain=TerrainData.from_coords(coords, fmask=jnp.asarray(fmask)),
        physics=speedy_physics(land_model=land_model),
        start_time=START_DATE,
    )


@pytest.fixture(scope="module")
def slab_land_component() -> JCMComponent:
    return _bound_component(_build_land_model("slab"))


@pytest.fixture(scope="module")
def prescribed_land_component() -> JCMComponent:
    return _bound_component(_build_land_model("prescribed"))


@pytest.fixture(scope="module")
def slab_land_stepped(slab_land_component):
    carry0 = slab_land_component.initialize()
    carry1, _ = slab_land_component.step(carry0, _coupling_time(0))
    return carry0, carry1


def test_the_land_heat_flux_is_speedys_land_tile(slab_land_component, slab_land_stepped):
    """``land_total_heat_flux`` is minus SPEEDY's land tile, and the tiles add up.

    Over land, sea and fractional cells alike the sea part's flux and the land
    part's flux, each weighted by its share of the cell, are the grid-mean
    flux the atmosphere published: nothing is applied twice or dropped on a
    coast.
    """
    from jcm.physics.surface.surface_exchange import surface_exchange_from

    carry0, carry1 = slab_land_stepped
    derived = carry1["derived"]
    contract = surface_exchange_from(derived.physics)
    land_fraction = 1.0 - np.asarray(slab_land_component.sea_fraction)

    # The terrain has all-land, fractional and all-sea cells, so the check is
    # not vacuous.
    assert land_fraction.max() == 1.0 and land_fraction.min() == 0.0
    assert np.any((land_fraction > 0.0) & (land_fraction < 1.0))
    np.testing.assert_array_equal(
        np.asarray(derived.land_total_heat_flux),
        -np.asarray(contract.tile("net_heat_flux", "land")))
    np.testing.assert_allclose(
        np.asarray(derived.sea_fraction) * np.asarray(derived.sea_total_heat_flux)
        + land_fraction * np.asarray(derived.land_total_heat_flux),
        np.asarray(derived.total_heat_flux), rtol=1e-5, atol=1e-4)
    # It differs from the grid mean where there is land, so it is the tile.
    assert not np.allclose(derived.land_total_heat_flux, derived.total_heat_flux)
    # The initial carry holds the field with the stepped carry's structure.
    assert (jax.eval_shape(lambda: carry0["derived"])
            == jax.eval_shape(lambda: carry1["derived"]))


def test_the_component_says_whether_the_atmosphere_integrates_the_land(
        slab_land_component, prescribed_land_component):
    """SPEEDY's default slab land integrates a land temperature; ``prescribed`` does not."""
    assert slab_land_component.integrates_land_temperature is True
    assert prescribed_land_component.integrates_land_temperature is False


def test_integrates_land_temperature_is_read_off_any_terms_land_model():
    """A term's ``land_model`` decides it, whichever package it is from.

    ECHAM's SLIM is ``"slim"``; a physics none of whose terms has a
    ``land_model`` integrates no land.
    """
    def integrates(terms) -> bool:
        model = SimpleNamespace(physics=SimpleNamespace(terms=terms))
        return JCMComponent.integrates_land_temperature.func(
            SimpleNamespace(model=model))

    assert integrates([SimpleNamespace(land_model="slim")]) is True
    assert integrates([SimpleNamespace(), SimpleNamespace(land_model="slab")]) is True
    assert integrates([SimpleNamespace(), SimpleNamespace(land_model="prescribed")]) is False
    assert integrates([SimpleNamespace()]) is False
    assert JCMComponent.integrates_land_temperature.func(
        SimpleNamespace(model=SimpleNamespace(physics=object()))) is False


def test_the_land_tile_reads_the_forcing_only_with_a_prescribed_land(
        slab_land_component, prescribed_land_component):
    """A prescribed land's flux follows ``forcing.stl_am``; a slab land's is carried.

    With ``land_model="prescribed"`` the land tile sees the temperature an
    exchanger writes into the forcing, so changing it changes the land tile's
    heat flux after one coupled step. With the default slab land the carried
    anomaly ``stl_anom`` is the integrated state, and it evolves.
    """
    carry0 = prescribed_land_component.initialize()
    warmer = carry0["forcing"].copy(stl_am=carry0["forcing"].stl_am + 10.0)
    base, _ = prescribed_land_component.step(carry0, _coupling_time(0))
    changed, _ = prescribed_land_component.step(
        {**carry0, "forcing": warmer}, _coupling_time(0))
    land = np.asarray(prescribed_land_component.sea_fraction) < 1.0
    flux_base = np.asarray(base["derived"].land_total_heat_flux)[land]
    flux_changed = np.asarray(changed["derived"].land_total_heat_flux)[land]
    # A warmer land loses more heat (positive upward).
    assert np.all(flux_changed > flux_base)
    np.testing.assert_array_equal(
        np.asarray(base["physics"]["_land_model"].stl_anom), 0.0)

    slab0 = slab_land_component.initialize()
    slab1, _ = slab_land_component.step(slab0, _coupling_time(0))
    assert not np.allclose(np.asarray(slab1["physics"]["_land_model"].stl_anom),
                           np.asarray(slab0["physics"]["_land_model"].stl_anom))


def test_initialize_does_not_warn_for_a_tiled_atmosphere(model, caplog):
    """SPEEDY publishes sea tiles, so the grid-mean fallback warning is quiet."""
    with caplog.at_level(logging.WARNING, logger="jem.components.jcm.component"):
        _bound_component(model).initialize()
    assert "sea-tile" not in caplog.text


@pytest.mark.slow
def test_to_xarray_has_time_axis_of_length_n(component, stepped):
    """Stacked diagnostics serialize through jcm with one record per step.

    Also pins how jcm labels that axis: absolute ``datetime64[ms]`` at the
    MIDPOINT of each averaging interval. Any component whose output is
    merged with the atmosphere's has to write the same representation.
    """
    _, _, _, diagnostics1, diagnostics2 = stepped
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), diagnostics1, diagnostics2)
    time_axis = TimeAxis(START_DATE, np.arange(2), COUPLING_TIMESTEP)

    dataset = component.to_xarray(stacked, time_axis)

    assert dataset.sizes["time"] == 2
    assert dataset.time.dtype == np.dtype("datetime64[ms]")
    np.testing.assert_array_equal(
        dataset.time.values,
        np.array(
            ["2000-01-01T12:00", "2000-01-02T12:00"], dtype="datetime64[ms]"
        ),
    )
    assert dataset.sizes["lon"], dataset.sizes["lat"] == GRID_SHAPE


@pytest.mark.slow
def test_to_xarray_rejects_a_mismatched_time_axis(component, stepped):
    """A time axis that does not match the records is a coupler-side bug."""
    _, _, _, diagnostics1, diagnostics2 = stepped
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), diagnostics1, diagnostics2)
    time_axis = TimeAxis(START_DATE, np.arange(3), COUPLING_TIMESTEP)

    with pytest.raises(ValueError, match="output records"):
        component.to_xarray(stacked, time_axis)


@pytest.mark.slow
def test_derived_wind_matches_the_published_contract_speedy(stepped):
    """``JCMDerived``'s wind and stress equal the published contract's.

    ``u0``/``v0`` are ``wind_u``/``wind_v``, and ``eastward_wind_stress``/
    ``northward_wind_stress`` are ``stress_u``/``stress_v``, bit for bit.

    Checked against the struct directly rather than trusting
    ``from_diagnostics``'s own claim, so a regression reading the wrong
    diagnostics field would not pass a bare finiteness check.
    """
    from jcm.physics.surface.surface_exchange import surface_exchange_from

    _, carry1, _, _, _ = stepped
    derived = carry1["derived"]
    contract = surface_exchange_from(derived.physics)

    assert contract.wind_reference == "lowest_level"
    # SPEEDY is grid-hosted, so contract.wind_u is already derived.u0's
    # (ix, il) shape and the reshape below is a no-op.
    np.testing.assert_array_equal(
        np.asarray(derived.u0),
        np.asarray(contract.wind_u).reshape(derived.u0.shape))
    np.testing.assert_array_equal(
        np.asarray(derived.v0),
        np.asarray(contract.wind_v).reshape(derived.v0.shape))
    np.testing.assert_array_equal(
        np.asarray(derived.eastward_wind_stress),
        np.asarray(contract.stress_u).reshape(derived.u0.shape))
    np.testing.assert_array_equal(
        np.asarray(derived.northward_wind_stress),
        np.asarray(contract.stress_v).reshape(derived.v0.shape))
    # A real stress, not a placeholder: SPEEDY's lowest level always moves.
    assert float(jnp.max(jnp.abs(derived.eastward_wind_stress))) > 0.0


@pytest.mark.slow
def test_derived_wind_matches_the_published_contract_echam(echam_stepped):
    """Same check as the SPEEDY test above, on a real ECHAM step.

    Also pins that ``JCMComponent`` completes a real ECHAM coupled step end
    to end.
    """
    from jcm.physics.surface.surface_exchange import surface_exchange_from

    _, carry1, _ = echam_stepped
    derived = carry1["derived"]
    for name in ("total_heat_flux", "evaporation", "precipitation",
                 "eastward_wind_stress", "northward_wind_stress", "u0", "v0"):
        assert bool(jnp.all(jnp.isfinite(getattr(derived, name)))), name

    contract = surface_exchange_from(derived.physics)
    assert contract.wind_reference == "10m"
    # ECHAM delivers no flux tiles, so the ocean's fields are the grid mean.
    assert not exchange_fields.publishes_sea_tiles(contract)
    np.testing.assert_array_equal(
        np.asarray(derived.sea_total_heat_flux), np.asarray(derived.total_heat_flux))
    # ECHAM's default composition is vectorize_columns=True, so
    # contract.wind_u/.wind_v come back flat and derived.u0/.v0 are already
    # reshaped onto the grid -- the comparison reshapes the raw contract
    # value the same way.
    np.testing.assert_array_equal(
        np.asarray(derived.u0),
        np.asarray(contract.wind_u).reshape(derived.u0.shape))
    np.testing.assert_array_equal(
        np.asarray(derived.v0),
        np.asarray(contract.wind_v).reshape(derived.v0.shape))
    np.testing.assert_array_equal(
        np.asarray(derived.eastward_wind_stress),
        np.asarray(contract.stress_u).reshape(derived.u0.shape))
    np.testing.assert_array_equal(
        np.asarray(derived.northward_wind_stress),
        np.asarray(contract.stress_v).reshape(derived.v0.shape))


@pytest.mark.slow
def test_echam_two_coupled_steps_through_a_slab_ocean(echam_model):
    """Two real steps through ``Coupler.generate_trajectory_function(2)``.

    Per CLAUDE.md's "Testing" section: only ``lax.scan`` catches a
    carry-structure mismatch, not a single component's ``step()`` in
    isolation. The default slab exchange table couples on
    ``total_heat_flux``/``total_freshwater_flux`` alone; it does not read
    the wind stress (only ``jem.fluxes.VerosExchange`` does -- see
    ``test_echam_veros_earth_configuration_steps`` in
    ``tests/unit/test_veros_setups.py``).
    """
    from jem.base.coupler import Coupler
    from jem.components import SlabOceanModel
    from jem.components.slab import SlabGrid
    from jem.exchangers import default_exchangers

    atm = _bound_component(echam_model)
    grid = SlabGrid.from_coords(echam_model.coords.horizontal)
    components = {"atm": atm, "ocn": SlabOceanModel(grid)}
    coupler = Coupler(
        components, default_exchangers(components),
        coupling_timestep=COUPLING_TIMESTEP, start_date=START_DATE,
    )
    carry = coupler.initialize()
    final, _diagnostics = coupler.generate_trajectory_function(2)(carry)

    derived = final.components["atm"]["derived"]
    for name in ("total_heat_flux", "evaporation", "precipitation",
                 "eastward_wind_stress", "northward_wind_stress", "u0", "v0"):
        assert bool(jnp.all(jnp.isfinite(getattr(derived, name)))), name


def test_rebinding_to_a_different_timestep_is_rejected(model):
    """One instance belongs to one coupled model; a conflicting second bind raises."""
    component = _bound_component(model)
    # The same clock again is a no-op.
    component.bind(coupling_timestep=COUPLING_TIMESTEP, start_date=START_DATE)
    with pytest.raises(ValueError, match="already bound"):
        component.bind(
            coupling_timestep=COUPLING_TIMESTEP * 2,
            start_date=START_DATE,
        )


# ---------------------------------------------------------------------------
# Forcing read from a file, and the fields a coupled run overwrites
# ---------------------------------------------------------------------------
#
# The atmosphere's `forcing` section is the one section a coupled model both
# reads from a file and overwrites every step. jax-gcm builds a time-varying
# boundary condition as a `TimeSeries` (values, time axis, alignment mode --
# three pytree leaves) and slices it by date internally; an exchanger writes a
# single `(ix, il)` array into the same field. These pin which fields end up
# which way, and that a coupled step with a file-forced atmosphere really does
# keep its carry structure.


@pytest.fixture(scope="module")
def file_forcing(model) -> ForcingData:
    """jax-gcm's packaged T30 surface climatology on the test model's grid.

    The same file `+configuration=earth-slab` names as
    `${jcm_data:bc/t30/clim/forcing.nc}`, reached through the resolver's own
    helper so the test and the configuration cannot drift onto different data.
    """
    from jem.config import package_data_path

    return ForcingData.from_file(
        package_data_path("jcm.data", "bc/t30/clim/forcing.nc"),
        coords=model.coords,
    )


def _is_time_series(value) -> bool:
    """Return True if ``value`` is a jax-gcm time-varying forcing leaf."""
    return isinstance(value, TimeSeries)


def test_file_forcing_starts_out_as_time_series(file_forcing):
    """The premise: a from-file boundary condition is a `TimeSeries`, not an array.

    Every other test in this section is about what JAX-ESM does with that, so
    if jax-gcm ever stopped building one there would be nothing left to fix
    and these would pass vacuously.
    """
    for name in ("sea_surface_temperature", "sice_am", "stl_am",
                 "snowc_am", "soilw_am"):
        assert _is_time_series(getattr(file_forcing, name)), name


def test_the_component_reports_which_forcing_fields_vary_in_time(
    model, file_forcing
):
    """`time_varying_forcing` is what a hand-written coupling has to declare."""
    assert set(JCMComponent(model, forcing=file_forcing).time_varying_forcing) == {
        "sea_surface_temperature", "sice_am", "stl_am", "snowc_am", "soilw_am",
    }
    # The default forcing is plain arrays throughout, so there is nothing to
    # declare and an exchange into it never changes the carry's structure.
    assert JCMComponent(model).time_varying_forcing == ()


def test_initialize_collapses_only_the_exchanged_forcing(model, file_forcing):
    """Declared fields become per-step arrays; the rest stay climatologies."""
    component = JCMComponent(
        model, forcing=file_forcing,
        exchanged_forcing=("sea_surface_temperature", "sice_am"),
    )
    forcing = component.initialize()["forcing"]

    for name in ("sea_surface_temperature", "sice_am"):
        value = getattr(forcing, name)
        assert not _is_time_series(value), name
        assert value.shape == GRID_SHAPE, name
    # Nothing supplies the land surface here, so it must still vary through
    # the year -- freezing it at the start date would be a silent change to
    # what the atmosphere stands on.
    for name in ("stl_am", "snowc_am", "soilw_am"):
        value = getattr(forcing, name)
        assert _is_time_series(value), name
        assert value.values.shape[0] > 1, name


def test_collapsed_forcing_is_the_climatology_at_the_start_date(
    model, file_forcing
):
    """The value a collapsed field takes is the file's, read at the start date."""
    component = JCMComponent(
        model, forcing=file_forcing, exchanged_forcing=("sea_surface_temperature",),
    )
    expected = file_forcing.select(
        DateData.set_date(START_DATE)
    ).sea_surface_temperature

    collapsed = np.asarray(
        component.initialize()["forcing"].sea_surface_temperature
    )
    np.testing.assert_array_equal(collapsed, np.asarray(expected))
    # And it is that date's slice rather than any date's: a mid-year one
    # differs, so the start date is doing real work here.
    midyear = np.asarray(file_forcing.select(
        DateData.set_date(jdt.to_datetime("2000-07-01"))
    ).sea_surface_temperature)
    assert not np.allclose(collapsed, midyear)


def test_initialize_leaves_the_forcing_alone_when_nothing_is_exchanged(
    model, file_forcing
):
    """An atmosphere no exchanger writes to keeps jax-gcm's forcing untouched."""
    component = JCMComponent(model, forcing=file_forcing)

    assert component.exchanged_forcing == ()
    assert component.initialize()["forcing"] is file_forcing


def test_set_exchanged_forcing_rejects_an_unknown_field(model):
    """A field `ForcingData` does not have is refused while the model is built."""
    component = JCMComponent(model)
    with pytest.raises(ValueError, match="sea_ice_fraction"):
        component.set_exchanged_forcing(["sice_am", "sea_ice_fraction"])
    # The declaration is all-or-nothing: the valid name in the same call is
    # not half-applied.
    assert component.exchanged_forcing == ()


def test_set_exchanged_forcing_deduplicates_and_keeps_order(model):
    component = JCMComponent(model)
    component.set_exchanged_forcing(["stl_am", "sice_am", "stl_am"])
    assert component.exchanged_forcing == ("stl_am", "sice_am")


def test_coupled_step_keeps_its_structure_with_file_forcing(model, file_forcing):
    """One coupled step with a file-forced atmosphere scans.

    The regression this section exists for: the standard exchange writes plain
    arrays into `atm.forcing`, so before the fields it writes were collapsed
    the atmosphere's carry had one pytree structure going into the first
    exchange and another coming out -- which `lax.scan` cannot carry, and
    which `Coupler` refuses by name at trace time.

    Traced with `jax.eval_shape` rather than run: the structure check is a
    trace-time check, so tracing is what exercises it, and it costs no
    compilation. No land model, so the file's land climatology is not
    exchanged and has to come through the step still time-varying.
    """
    from jem.base.coupler import Coupler
    from jem.components import SlabOceanModel, SlabSeaiceModel
    from jem.components.slab import SlabGrid
    from jem.exchangers import default_exchangers, exchanged_fields

    atm = JCMComponent(model, forcing=file_forcing)
    grid = SlabGrid.from_coords(model.coords.horizontal)
    components = {
        "atm": atm,
        "ocn": SlabOceanModel(grid),
        "seaice": SlabSeaiceModel(grid, name="seaice"),
    }
    exchangers = default_exchangers(components)
    # What a coupler's runner does: the coupling table is what knows which of
    # the atmosphere's boundary conditions somebody else supplies.
    atm.set_exchanged_forcing(exchanged_fields(exchangers, atm.name))
    assert atm.exchanged_forcing == ("sea_surface_temperature", "sice_am")

    coupler = Coupler(
        components, exchangers,
        coupling_timestep=COUPLING_TIMESTEP, start_date=START_DATE,
    )
    carry = coupler.initialize()
    final, _ = jax.eval_shape(coupler.generate_trajectory_function(1), carry)

    assert jax.tree_util.tree_structure(final) == jax.tree_util.tree_structure(carry)
    # The land surface nothing supplies came through with its time axis, so
    # the atmosphere goes on being given a seasonal cycle for it.
    assert _is_time_series(final.components["atm"]["forcing"].stl_am)
    assert final.components["atm"]["forcing"].stl_am.values.shape[0] > 1


def test_undeclared_file_forcing_is_refused_by_the_structure_check(
    model, file_forcing
):
    """An undeclared time-varying field is a named error, not a silent one.

    The declaration exists because of this: an exchanger writing an array
    into a field that is still a `TimeSeries` changes the carry's pytree
    structure, and the coupler's per-element check is what says so. Pinned
    here so that check is not weakened into accepting it -- the only right
    answer is to declare the field, which is what
    `jem.runners.build_coupler` does from the coupling table.
    """
    from jem.base.coupler import Coupler
    from jem.components import SlabOceanModel
    from jem.components.slab import SlabGrid
    from jem.exchangers import default_exchangers

    grid = SlabGrid.from_coords(model.coords.horizontal)
    components = {
        "atm": JCMComponent(model, forcing=file_forcing),
        "ocn": SlabOceanModel(grid),
    }
    coupler = Coupler(
        components, default_exchangers(components),
        coupling_timestep=COUPLING_TIMESTEP, start_date=START_DATE,
    )
    with pytest.raises(RuntimeError, match="changed the structure"):
        jax.eval_shape(
            coupler.generate_trajectory_function(1), coupler.initialize()
        )


def test_validate_names_the_spec_for_an_undeclared_file_forcing(
    model, file_forcing
):
    """The pre-flight catches it too, and names the row rather than the element.

    `Exchange.validate` runs on the initial carries before anything is
    compiled, so a `TimeSeries` destination that an exchanger would overwrite
    with one array is a build-time `ValueError` naming the spec -- where the
    coupler's own check, which still fires, can only name the workflow
    element `'exchange'` at trace time.
    """
    from jem.base.coupler import Coupler
    from jem.components import SlabOceanModel
    from jem.components.slab import SlabGrid
    from jem.exchangers import default_exchangers

    grid = SlabGrid.from_coords(model.coords.horizontal)
    components = {
        "atm": JCMComponent(model, forcing=file_forcing),
        "ocn": SlabOceanModel(grid),
    }
    exchangers = default_exchangers(components)
    coupler = Coupler(
        components, exchangers,
        coupling_timestep=COUPLING_TIMESTEP, start_date=START_DATE,
    )

    with pytest.raises(ValueError, match="atm.forcing.sea_surface_temperature"):
        exchangers["exchange"].validate(coupler.initialize().components)


def test_validate_passes_once_the_forcing_is_declared(model, file_forcing):
    """Declaring the field makes both ends the same pytree, and validate agrees."""
    from jem.base.coupler import Coupler
    from jem.components import SlabOceanModel
    from jem.components.slab import SlabGrid
    from jem.exchangers import default_exchangers, exchanged_fields

    grid = SlabGrid.from_coords(model.coords.horizontal)
    atm = JCMComponent(model, forcing=file_forcing)
    components = {"atm": atm, "ocn": SlabOceanModel(grid)}
    exchangers = default_exchangers(components)
    atm.set_exchanged_forcing(exchanged_fields(exchangers, atm.name))
    coupler = Coupler(
        components, exchangers,
        coupling_timestep=COUPLING_TIMESTEP, start_date=START_DATE,
    )

    exchangers["exchange"].validate(coupler.initialize().components)


@pytest.mark.slow
def test_earth_slab_runs_from_the_command_line(tmp_path):
    """`+configuration=earth-slab` runs end to end with its file forcing.

    The shipped configuration that couples a from-file-forced atmosphere,
    with SPEEDY's own slab land, to a slab ocean and sea ice -- the one the
    structure mismatch stopped
    before it had integrated a single step. A subprocess, like the aquaplanet
    smoke test in `test_driver.py`, because Hydra's composition from the
    installed package and the `${jcm_data:}` resolver are part of what is
    being checked.
    """
    import os
    import pathlib
    import subprocess
    import sys

    repository = pathlib.Path(__file__).resolve().parents[2]
    environment = dict(os.environ, JAX_PLATFORMS="cpu")
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(repository), environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)

    finished = subprocess.run(
        [sys.executable, "-m", "jem.main",
         "+configuration=earth-slab", "coupled_run=short_run"],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=1800,
    )
    assert finished.returncode == 0, finished.stderr[-4000:]

    run_directories = sorted((tmp_path / "outputs").glob("*/*"))
    assert len(run_directories) == 1, run_directories
    written = sorted(path.name for path in run_directories[0].glob("*.nc"))
    # No land component: the land is the atmosphere's own.
    assert written == [
        "atm-00000000.nc", "ocn-00000000.nc", "seaice-00000000.nc",
    ]

    # The polar surface the run starts from, end to end. Every record is the
    # ice cover the sea ice diagnosed from the ocean's SST that step, and the
    # ocean starts at the freezing point wherever the observed climatology is
    # ice-covered -- so the first record already has to show pack ice, not
    # ice-free poles, and every record has to be a fraction.
    import xarray as xr

    with xr.open_dataset(run_directories[0] / "seaice-00000000.nc") as sea_ice:
        fraction = sea_ice["ice_fraction"].values
        assert np.isfinite(fraction).all()
        assert float(fraction.min()) >= 0.0
        assert float(fraction.max()) <= 1.0
        assert float(fraction[0].max()) > 0.9
        assert float(fraction[0].mean()) > 0.01

    with xr.open_dataset(run_directories[0] / "ocn-00000000.nc") as ocean:
        # The whole field: land carries the 288.15 K fill value, which is
        # above freezing and so cannot hide an ocean cell below it. The
        # mixed layer keeps its own deficit (no clamp: the slab ice has no
        # energy budget), so the first record may sit a little below
        # freezing, but a climatology taken verbatim would put it tens of
        # kelvin below.
        sst = ocean["sea_surface_temperature"].isel(time=0).values
        assert float(sst.min()) > constants.seawater_freezing_point_K - 2.0

    with xr.open_dataset(run_directories[0] / "atm-00000000.nc") as atmosphere:
        # SPEEDY's slab land is live inside the coupled atmosphere: its
        # temperature anomaly from the `stl` climatology has moved over land
        # (it is held at zero where a cell has too little land to carry one).
        anomaly = atmosphere["land_model.stl_anom"].values
        assert np.isfinite(anomaly).all()
        assert float(np.abs(anomaly[-1]).max()) > 0.0

        # On this land-bearing grid the sea and land tiles partition each
        # cell's flux (#147): the ocean takes the first, SPEEDY's land the
        # second, and their weighted sum is what the atmosphere lost.
        sea_name = "surface_exchange.net_heat_flux_tile.0"
        assert atmosphere[sea_name].attrs["surface_type"] == "sea"
        land_fraction = atmosphere["surface_exchange.tile_fraction.1"].values
        sea = atmosphere[sea_name].values
        land = atmosphere["surface_exchange.net_heat_flux_tile.1"].values
        mean = atmosphere["surface_exchange.net_heat_flux"].values
        assert ((land_fraction > 0) & (land_fraction < 1)).any()
        np.testing.assert_array_less(
            np.abs((1 - land_fraction) * sea + land_fraction * land - mean),
            1e-5 * ((1 - land_fraction) * np.abs(sea)
                    + land_fraction * np.abs(land)) + 1e-3)

    with xr.open_dataset(run_directories[0] / "ocn-00000000.nc") as ocean:
        # The ocean was forced with the sea tile, not the grid mean, one
        # coupling step late (the exchange runs before the atmosphere).
        applied = ocean["total_heat_flux"].values
    wet = land_fraction[0] < 1.0
    np.testing.assert_allclose(
        applied[1:][:, wet], -sea[:-1][:, wet], rtol=1e-5, atol=1e-3)


def test_sea_fraction_is_in_the_working_precision():
    """A float32 land mask gives a float64 sea fraction in a float64 run.

    jax-gcm's terrain holds the mask in whatever dtype its file decoded to,
    and the sea fraction is a leaf of the atmosphere's carry: left in the
    mask's dtype it is the one single-precision leaf of a double-precision
    atmosphere, which is what a Veros configuration (x64) on a recent xarray
    built. Only the property is exercised, on a stand-in for the component, so
    that no model is built in double precision here.
    """
    stand_in = SimpleNamespace(
        model=SimpleNamespace(
            terrain=SimpleNamespace(fmask=np.full((4, 2), 0.25, dtype=np.float32))
        ),
        nodal_shape=(4, 2),
    )
    before = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        sea_fraction = JCMComponent.sea_fraction.fget(stand_in)
    finally:
        jax.config.update("jax_enable_x64", before)
    assert sea_fraction.dtype == jnp.float64
    np.testing.assert_array_equal(sea_fraction, np.full((4, 2), 0.75))
