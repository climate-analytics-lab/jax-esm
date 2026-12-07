# The jax-gcm dependency contract and the JCM adapter

## The jax-gcm dependency contract

JAX-ESM is built on jax-gcm but lives in its own repository and is installed
against a source *checkout* of it, not a PyPI release. Without a recorded
pin, "which jax-gcm does this work with?" has no answer, and a rename on the
jax-gcm side surfaces as an `AttributeError` or a `KeyError` deep inside
somebody's coupled run instead of at import time.

`jem/components/jcm/contract.py` records both halves of the contract:
`JCM_SUPPORTED_REV`, the revision every gate runs against (a full 40-character
sha, not an abbreviation, because that is what `actions/checkout` needs and
what `git rev-parse` in a jax-gcm checkout can be compared against directly),
and `JCM_INTEGRATION_POINTS`, every jax-gcm name JAX-ESM reaches for — the
functions it calls, the physics diagnostics fields the surface exchange is
read out of, the package data it resolves, and the constructors its
documented workflow asks a user to call — each entry saying what it is used
for, which is what makes it possible to decide whether an entry may be
deleted. `tests/unit/test_jcm_contract.py` walks that list against the
installed `jcm`, so a jax-gcm rename fails as "jax-gcm renamed or removed X,
which JAX-ESM used for Y, at revision Z" — at the cheapest possible moment,
rather than mid-run. It also parses every `import` of `jcm` under `jem/` and
fails naming any imported name that no entry covers, so the list cannot fall
behind the code (it sees imports only; an attribute read off a value a
jax-gcm function returned is listed by hand). Finally it asserts that the
revision the CI workflow checks out (`JCM_REV` in `.github/workflows/tests.yml`) equals `JCM_SUPPORTED_REV`,
so the pin and the workflow cannot drift apart. A non-blocking
`canary-jcm-dev` job separately tracks jax-gcm's `dev` branch, so drift stays
visible without blocking a pull request.

The pin is jax-gcm's 3.1.0 release, and `pyproject.toml`'s `jcm` requirement
is the range around it: at least 3.1.0, since 3.0.0 predates what the adapter
needs, and below 4.0, the next major version, which is where jax-gcm makes its
breaking changes. It is chosen and bumped by the policy in `contract.py`'s own
module docstring: a jax-gcm release whenever one has what JAX-ESM needs, and
always for a JAX-ESM release; between releases a commit on `dev` (a merge
commit there is fine) that this repository's required CI jobs run and pass
at, never a sha that is not on `dev` and never whatever `dev` happens to be at
bump time without running the gates at it. The current pin is needed for SPEEDY's land and
sea flux tiles and a coupled sea ice's forcing on `SurfaceExchange`
(jax-gcm#1213, with SPEEDY's own slab land, jax-gcm#1199, and
`ForcingData.sea_ice_temperature`, jax-gcm#1205), on top of the
package-independent near-surface wind vector (`wind_u`/`wind_v`,
jax-gcm#911/#914) that lets JAX-ESM read the wind the same way for every
physics package (see *The JCM adapter* below).

**One consequence a coupled configuration has to set explicitly.**
`jcm.forcing.resolve_align` is the one rule for the time alignment of an
atmosphere boundary condition (climatology vs. transient). An explicit
`wrap_year`, `by_date` or `by_date_interp` is taken as given. `auto`, the
default, resolves only a data-mirror or packaged product, whose alignment the
mirror manifest records; for any other file (a user's own, or an in-memory
dataset) it raises `ValueError` instead of guessing from the file's own time
axis, because a one-year transient archive and a monthly climatology look
alike. A configuration that reads a user-supplied forcing file therefore sets
`atmosphere.forcing.align` itself; the YAMLs under
`jem/config/configuration/` that do so say which value and why.

## The JCM adapter

`jem/components/jcm/component.py` wraps a `jcm.model.Model` (the spectral
atmosphere from jax-gcm) as `JCMComponent`. It is a wrapper object, not an
in-place adaptation: the atmosphere JEM drives is the same object the user
configured, and nothing in JCM has to know JEM exists. Its carry is:

```python
{
    "state":   <jcm modal (spectral) dycore state>,
    "physics": <jcm's cross-step physics carry, threaded, opaque>,
    "time":    <jax-gcm's own clock, a jax_datetime.Datetime>,
    "step":    <jax-gcm's own step counter>,
    "forcing": <jcm ForcingData; holds sea_surface_temperature, sice_am, ...>,
    "derived": JCMDerived(physics, total_heat_flux, total_freshwater_flux,
                          evaporation, precipitation,
                          eastward_wind_stress, northward_wind_stress,
                          u0, v0,
                          sea_total_heat_flux, sea_total_freshwater_flux,
                          sea_evaporation, sea_eastward_wind_stress,
                          sea_northward_wind_stress, sea_fraction,
                          land_evaporation, land_total_heat_flux,
                          downward_shortwave_flux, downward_longwave_flux,
                          wind_speed, normalized_surface_pressure,
                          sea_air_temperature, sea_air_specific_humidity,
                          rainfall, snowfall),
}
```

`initialize()` builds `state`/`physics` from the `(dycore_state,
physics_carry)` pair `Model.bootstrap_state()` returns and sets `time`/`step`
to the model's own `start_time` and zero; it does **not** integrate. Each
`step` calls `model.run_from_state_with_carry()` with the coupling interval
as both `save_interval` and `total_time`, and `carry["time"]`/`carry["step"]`
as `initial_time=`/`initial_step=`, so JCM sub-steps internally at its own
timestep, returns exactly one saved record per coupling step, and its own
clock keeps advancing continuously across coupling steps — carried
separately from the coupler's own `CoupledCarry.time` (see
{doc}`carry_and_clock`) because it is jax-gcm's `RunState`, not JEM's. If the
two ever disagree — which can only happen if the carry did not come from
this run, such as a checkpoint restored under the wrong start date —
`JCMComponent.step` logs an ERROR (through `jax.debug.callback`, since the
check runs inside the traced `lax.scan` and cannot raise) rather than
silently continuing.

**Reading the surface exchange.** `jem/components/jcm/exchange_fields.py`'s
`from_diagnostics()` is the single reader off jax-gcm's own
package-independent `diagnostics["surface_exchange"]` struct, published
identically by every physics package that resolves a surface (SPEEDY, ECHAM;
Held-Suarez opts out because it has no surface fluxes at all) — the heat and
water fluxes, the surface wind stress AND the near-surface wind vector. Translating that contract to
JEM's conventions is a sign flip, plus one reshape every field takes:

| jax-gcm field | jax-gcm convention | JEM field | JEM convention |
|---|---|---|---|
| `net_heat_flux` | W m⁻², positive **down** | `total_heat_flux` | W m⁻², positive **up** (negated here) |
| `evaporation` | kg m⁻² s⁻¹, positive up | `evaporation` | unchanged |
| `precipitation` | kg m⁻² s⁻¹, positive down | `precipitation` | unchanged |
| `stress_u` | N m⁻², positive down (stress **on** the surface) | `eastward_wind_stress` | unchanged |
| `stress_v` | N m⁻², positive down (stress **on** the surface) | `northward_wind_stress` | unchanged |
| `wind_u` | m s⁻¹, package's own reference | `u0` | unchanged |
| `wind_v` | m s⁻¹, package's own reference | `v0` | unchanged |

**Every field is also reshaped onto the atmosphere's `(ix, il)` nodal grid.**
ECHAM's `vectorize_columns=True` publishes every diagnostics field flat,
`(ix * il,)`, while SPEEDY publishes it already gridded; `from_diagnostics`
reshapes every field onto `nodal_shape` unconditionally, a no-op for SPEEDY
and the exact inverse of jax-gcm's own C-order flatten for ECHAM. See
`jem/components/jcm/exchange_fields.py`'s module docstring for the full
explanation.

`evaporation` and `precipitation` are already the convective+large-scale (or
convective+stratiform) total, computed once by the publisher, so no
package-specific arithmetic happens here at all beyond the reshape.

`stress_u`/`stress_v` keep jax-gcm's sign: "positive down" for a momentum
flux is the stress the atmosphere exerts *on* the surface (westerlies give a
positive eastward stress), which is JEM's convention for a stress and the one
Veros integrates. It is the stress the atmosphere column was actually given
that step, which is why `jem.fluxes.VerosExchange` hands it to the ocean
instead of applying a drag law of its own to the wind (jax-esm#132; see
{doc}`exchange`).

**The ocean's fields are over the sea part of the cell.** Every guaranteed
field is a grid-cell mean over land, sea and sea ice, so on a coastal cell it
contains the land part's flux and drag. `JCMDerived` therefore also carries
`sea_total_heat_flux`, `sea_evaporation`, `sea_total_freshwater_flux`
(`sea_evaporation - precipitation`) and `sea_eastward_wind_stress`/
`sea_northward_wind_stress`, in the same conventions, read from the
contract's per-tile fields by tile *name* (`SurfaceExchange.tile`, never an
assumed index): SPEEDY's `sea` tile, or the fraction-weighted mean of a
`water` and a `sea_ice` tile (`exchange_fields.sea_tile`). They are what the
standard exchange tables hand an ocean; the land part's flux stays with the
atmosphere's own land surface (SPEEDY's slab land), or goes to a `SlabLandModel`
through `land_total_heat_flux` (below). `sea_fraction` is the
part of the cell they are over, `1 - fmask` of the atmosphere's terrain, by
which a regridder weights them ({doc}`exchange`). Precipitation is one
field over the whole cell, so it has no sea tile. A package that publishes
no flux tiles (ECHAM delivers its fluxes untiled) leaves the `sea_*` fields
equal to the grid mean, and `initialize` logs a warning that a coastal ocean
cell will then also receive the land part's flux (jax-esm#147).

`land_evaporation` is the land tile's evaporation, which a land component's
soil supplies ({doc}`bucket_land`); with no land tile it is the grid mean, and
`JCMComponent.publishes_land_evaporation` is `False`, which
`default_exchanges` refuses to force a land with.

`land_total_heat_flux` is the net heat flux over the same land tile, in W m⁻²
and positive upward like every heat flux here (jax-gcm's `net_heat_flux` is
positive down, so it is negated once, at the boundary). It is what a land that
integrates its own temperature, `SlabLandModel`, is forced by
({doc}`slab_land`), and with the sea part's flux it adds up to the grid mean,
`sea_fraction * sea_total_heat_flux + (1 - sea_fraction) *
land_total_heat_flux == total_heat_flux`, so a coastal cell's energy is
neither applied twice nor dropped. Like `land_evaporation` it falls back to the
grid mean where the package publishes no land tile.

`JCMComponent.integrates_land_temperature` says whether the atmosphere's own
physics evolves the land's temperature: true when any term of its physics has
a `land_model` other than `"prescribed"` (SPEEDY's default slab land, ECHAM's
SLIM). It is read off the physics' static term attributes, nothing is
integrated, and `check_land_coupling` uses it to refuse a `SlabLandModel` under
an atmosphere that would be a second slab on the same land. To use that land,
build the atmosphere with SPEEDY's land prescribed
(`speedy_physics(land_model="prescribed")`), as `land=slab` does.

The rest are what a sea ice that solves its own surface energy balance reads
({doc}`winton_seaice`), taken unchanged from the contract: the downward
shortwave and the incident downward longwave, the wind speed, the surface
pressure over jax-gcm's `p0`, the air the sea's fluxes were computed against
(the `sea` tile of the air fields, else the package's one reference air) and
the precipitation by phase. SPEEDY condenses liquid only, so `rainfall` and
`snowfall` split its precipitation by MITgcm AIM's rule: snow where the
lowest level brought dry-adiabatically to the surface is below 273.15 K
(`exchange_fields.split_precipitation`); a package that splits its own is
taken at its word. `JCMComponent.publishes_sea_tiles` says whether the
package publishes its sea tile, which `default_exchanges` requires of a
Winton ice.

The atmosphere takes the ice's skin temperature in
`ForcingData.sea_ice_temperature`, the field a forcing file can also fill
(jax-gcm#1205). jax-gcm leaves it `None` when no file does, as the packaged
T30 climatology does not. An exchanged field must be an array from the first
step, so `initialize` then seeds it with SPEEDY's own stand-in
(`SEA_ICE_FREEZING_TEMPERATURE`, the SST capped at the saline freezing
point), and the first step is the uncoupled one; a file's value, if there is
one, is collapsed to the start date like any other exchanged field.

`wind_u` and `wind_v` sit at whichever reference the *publishing* package's
own surface closure defines — the contract's static `wind_reference` field
names which (`"10m"`/`"lowest_level"`). JEM publishes the wind as `u0`/`v0`
for a consumer that needs the wind itself and derives no stress from it: a
drag law applied to winds at two different heights would give each physics
package a different ocean forcing for the same flow. An ECHAM-composed
coupled model completes a step like any other package, coupled to a slab
surface or to **Veros**. Importing `veros` sets `jax_enable_x64` process-wide,
so a Veros-coupled ECHAM atmosphere traces its Tiedtke-Nordeng convection and
RRTMGP radiation in 64-bit mode; jax-gcm supports that from the pinned
revision on (jax-gcm#927, fixed by jax-gcm#946).
`tests/unit/test_veros_setups.py::test_echam_veros_earth_configuration_steps`
steps `veros-earth`'s ocean under ECHAM physics twice and checks every carry
field is finite. It is built in the test, not from the command line:
`veros-earth` composes jax-gcm's calibrated `speedy-t31` bundle, whose
parameter values a `physics@atmosphere.physics=echam` override would be
merged into, and its Winton sea ice is forced by the sea flux tile ECHAM
does not publish (`VerosExchange` refuses the pairing, as the standard table
does), so the test replaces the composed physics node with the ECHAM
group's and drops the ice. ECHAM's land is the prescribed-moisture tile
there (`atmosphere.physics.land_model=prescribed`): jax-gcm's default SLIM
land reads surface properties that exist only on T63 and finer grids, and
`veros-earth` is T31.

**Public surface.** Every JCM attribute the wrapper touches is public at the
pinned revision: the initial state and physics carry come from
`Model.bootstrap_state()`, and a
stacked `ModelPredictions` is repaired with `ModelPredictions.with_context(model)`
(which also stamps the atmosphere dataset's `jcm_prov_params` attribute,
recording that those parameter values were read from the live physics after
the trajectory was traced and scanned, rather than captured at trace time —
the truthful record for a coupled run). Each is a `JCM_INTEGRATION_POINTS`
entry, so a JCM refactor that moves one fails the contract test by name
instead of inside somebody's run.

`VerosComponent.step` compares Veros' own `variables.time` against the
coupler's clock, within `clock_tolerance_seconds`
(`jem.components.clock.clock_tolerance_seconds`) — one second, or eight
float32 ulps of the elapsed time, whichever is larger. Veros has no calendar,
so its counter is seconds since its setup's own start rather than since the
coupler's `start_date`: `bind` records the reading the setup holds when the
coupler adopts it, and the check compares `variables.time` minus that zero
point. A setup already integrated before it was wrapped therefore starts the
coupled run where it stands, while a *later* disagreement — a Veros restart
paired with a `CoupledCarry.time` from elsewhere in the run — is caught. Both
this check and the JCM clock-drift check above report through
`jax.debug.callback` rather than raising, since they run inside the coupled
`lax.scan`, where a Python exception cannot fire on a traced value.
