# CLAUDE.md

## Think Before Coding
This is a coupling framework: components are black boxes with their own state
layouts, their own timesteps and their own scientific conventions, and the bugs
that matter live in the seams between them. Don't assume. Don't hide confusion.
Surface tradeoffs.

Before implementing:

 - State your assumptions explicitly. If uncertain, ask.
 - If multiple interpretations exist, present them - don't pick silently.
 - If a simpler approach exists, say so. Push back when warranted.
 - If something is unclear, stop. Name what's confusing. Ask.

Always document these decisions in the comments, and if appropriate in the
documentation (and possibly in the high-level design documentation under
`docs/source/design/`).

Comments should always reference the current state of the code, and explain
*why* it is doing what it is doing, not how it is different to some previous
version of the code (which can get out of date and confusing).

## Finish the Job — No Half Implementations
When asked to fix or implement something, deliver the **complete, faithful**
solution by default — do not ship a partial fix, a band-aid, or a "good enough
for now" workaround and present it as done. In a coupler "faithful" specifically
means the coupled system is right, not just the file you edited: the flux the
exchanger moves has the sign, the units and the grid the receiving component
expects, the carry structure that comes out of a step matches the one that went
in, and conservation across the exchange is checked rather than assumed.

 - If the correct fix turns out to be deeper than expected, do the deeper fix.
   Don't silently descope to the shallow version.
 - A workaround/cap/guard is acceptable **only** as an explicitly-labelled
   stopgap that the user has agreed to — never as a substitute for the real fix.
 - Validate that the full fix actually works (tests + a short coupled run where
   relevant) before calling it done.
 - The only time to stop short is a genuine blocking decision that is the user's
   to make (per "Think Before Coding" above) — surface it and ask. Effort or
   tedium is not such a reason.

## Related findings get rolled into the PR; only unrelated ones become issues
When a piece of work surfaces additional defects or gaps, the default is to
**fix them in the same PR** whenever they are related to the work at hand — same
subsystem, same convention, same failure class, or anything a reviewer would
naturally want to see together. The maintainer would much rather review one
comprehensive PR than a cluster of small follow-ups. The test is: *would the
reviewer be surprised to find this fix in the PR?* If not, roll it in.

File a GitHub issue **only** for findings genuinely unrelated to the current
work — a different subsystem, something needing its own validation campaign, or
something blocked on resources or decisions the current PR cannot wait for. When
an issue is warranted:

 - Title it by the gap (not the PR that found it), with enough context to start
   cold: what is missing, where the hooks already are, and what reference
   behaviour applies.
 - Cross-link it from the code comment or docstring that notes the gap, and from
   the PR.

Either way, a docstring note or PR-body mention alone is never the resting place
for a known defect — it is either fixed in the PR or tracked in an issue.
Deliberately parked/rejected directions don't get an issue — record the decision
and its evidence where the decision was made instead.

## No bespoke run scripts — new configurations go through Hydra
Every runnable configuration must be expressible as a single command with
config-group overrides — never as a standalone driver script:

 - The command is `python -m jem.main` (or the `jem` console script) with the
   Hydra groups under `jem/config/`: `ocean`, `land`, `seaice`, `coupling`,
   `regrid`, `coupled_run` and `configuration`, plus **jax-gcm's own groups
   re-rooted under `atmosphere`** (`physics@atmosphere.physics=...`). A new
   backend, component or run pattern gets a config-group entry and, if it is a
   new *kind* of component, one line in `jem.runners.GROUP_TO_NAME` — never a
   branch in the runner, which `test_runners_has_no_component_kwargs` enforces.
 - **The one run loop is `jem.driver.run_chunked`.** It owns chunking, output,
   checkpoint/resume and the health gate, and every run default lives on its
   signature. Do not write a second loop; `jem/config/coupled_run/default.yaml`
   is its schema and repeats none of its values.
 - **Do not add standalone command-line driver scripts (a hand-rolled CLI plus
   a `run.sh`).** A new runnable configuration is a named
   `jem/config/configuration/*.yaml` with a comment saying WHY each setting is
   what it is, or a notebook calling the Python API (`Coupler`, the component
   classes, `run_chunked`). `examples/02_experimental/` holds a notebook and a
   README and no driver script; keep it that way.
 - **Python is the primary interface; config is a thin wrapper.** Every
   physical parameter and its default value lives once, as a Python default on
   the component class. YAML may carry only wiring (`_target_`, required
   inputs, the non-default choices that define a named configuration) — never a
   parameter default, which would immediately drift from the Python one.
 - Canonical/validated configurations get their own named config file with
   comments explaining WHY each setting is what it is, so a production run is
   one command.
 - One-off experiment scripts (personal paths, GPU indices, ad-hoc drivers) do
   not belong in the repo at all.

## Documentation lives with the change — no doc debt
Documentation updates are part of the change, not a follow-up. A PR that alters
user-facing behaviour is incomplete until the docs say so:

 - **Where things go.** General design decisions and analyses belong in
   `docs/source/design/*.md` (added to the toctree in
   `docs/source/design.rst`); implementation-specific details and gotchas
   belong in the PR description. Do **not** create ad-hoc top-level `*.md`
   files in the repo root.
 - **User-facing behaviour changes** (new or changed defaults, new component
   constructor arguments, new carry keys, new CLI/config knobs) must be
   reflected in `README.md` and/or `docs/source/getting_started.rst` (a new
   CLI/config knob) or `docs/source/python_api.md` (a new constructor
   argument) in the same PR.
 - Keep code cross-references (docstrings/comments pointing at design docs)
   updated when a doc moves.

## Project Overview

JAX-ESM (`jem`) is a fully differentiable **coupler** for Earth system
components, written in JAX. It does not implement a climate model of its own:
it connects independently-developed components — the JCM spectral atmosphere
from the sibling project [jax-gcm](https://github.com/climate-analytics-lab/jax-gcm)
(package `jcm`), JEM's own slab ocean and sea-ice models, and the Veros
ocean GCM — into one JIT-compilable, end-to-end differentiable simulation loop.

- **Package name:** `jem`
- **Python:** >= 3.11 (strict requirement; `X | Y` annotations)
- **License:** MIT
- **Status:** Beta (a pre-release of 1.0)

The design in three sentences:

- A **component** is any object satisfying the `Component` protocol in
  `jem/base/component.py`: a `name`, an `initialize() -> carry` and a
  `step(carry, time) -> (new_carry, diagnostics)`, plus the optional
  capabilities `SupportsXarray`, `SupportsBind`, `SupportsCheckpoint` and
  `SupportsClockReset`.
  There is still no base class to inherit from — it is a runtime-checkable
  `typing.Protocol` — so an external model is adapted by a thin wrapper class
  rather than being rewritten or monkey-patched.
- An **exchanger** is a plain function
  `(dict[str, carry], CouplingTime) -> dict[str, carry]`. It is the only place
  where components exchange information; there is no hidden flux bus.
- The **`Coupler`** owns the coupled model *and its clock*: it runs an ordered
  `workflow` naming components and exchangers once per coupling timestep, hands
  every component the same `CouplingTime`, and turns that step into a pure
  trajectory function with `generate_trajectory_function(iterations)`, driven
  by `jax.lax.scan`.

See `docs/source/design/carry_and_clock.md` for the carry layout and the
component contract, and `docs/source/design/architecture.md` for the steps
to add a component.

## Repository Structure

```
jem/                             # Main package
├── __init__.py                  # exports the coupling core (Coupler, the protocols,
│                                #   the exchangers, the output helpers, run_chunked)
├── accumulate.py                # in-scan diagnostic reductions (monthly_mean, windowed_mean)
├── adjoint.py                   # checkpointed_value_and_grad: gradients of long runs
├── checkpoint.py                # saving/loading a carry; the coupled directory layout
├── configurations.py            # load(name) -> LoadedConfiguration: a named configuration
│                                #   as built Python objects, no Hydra visible
├── constants.py                 # SurfaceConstants: what jcm.constants does not define
├── driver.py                    # run_chunked: THE chunked run loop, and its defaults
├── exchangers.py                # ExchangeSpec/Exchange + the standard coupling table
├── fluxes.py                    # VerosExchange: the exchange a table cannot carry (wind stress)
├── main.py                      # `python -m jem.main` (and the `jem` script): the Hydra entry point
├── output.py                    # postprocess / write_chunk: a chunk's files
├── plot.py                      # the notebooks' shared plotting helpers (optional `plot` extra)
├── provenance.py                # what produced an output file: the jem_prov_* attributes and
│                                #   the .provenance.json sidecars, on jax-gcm's schema
├── regrid.py                    # ESMFRegridders: the named maps a mixed-grid run uses
├── runners.py                   # composed config -> built objects -> run_chunked
├── config/                      # the Hydra config groups (wiring only, no defaults)
│   ├── config.yaml              #   jcm's groups under `atmosphere`, plus jem's own
│   └── <group>/*.yaml           #   ocean, land, seaice, coupling, regrid,
│                                #   coupled_run, configuration (the named ones)
├── base/
│   ├── component.py             # the contract: Component + optional capabilities,
│   │                            #   CoupledCarry, CouplingTime, TimeAxis, Exchanger
│   └── coupler.py               # Coupler — the coupled model, its clock and its step
├── components/
│   ├── clock.py                 # how far a wrapped model's own clock may drift from the coupler's
│   ├── jcm/                     # the JCM atmosphere (jax-gcm)
│   │   ├── component.py         #   JCMComponent: wrapper class, threads the physics carry
│   │   ├── contract.py          #   the pinned jax-gcm revision and every name JEM calls
│   │   ├── exchange_fields.py   #   SurfaceExchange: JCM's diagnostics -> JEM's conventions
│   │   └── forcing_window.py    #   restrict_forcing_to_window: keep only the records a run reads
│   ├── veros_component.py       # VerosComponent, the Veros ocean GCM (optional dep)
│   ├── veros/setups/            # importable Veros cases: double_drake, earth, global_latlon
│   └── slab/
│       ├── base.py              # SlabModelBase: grid, climatologies, xarray output
│       ├── grid.py              # SlabGrid.from_coords / .from_scrip
│       ├── slab_ocean_model/    # SlabOceanModel  (mixed layer, freeze/melt potential)
│       ├── slab_seaice_model/   # SlabSeaiceModel (ice fraction diagnosed from SST)
│       ├── bucket_land_model/   # BucketLandModel (soil water; the land's temperature is SPEEDY's)
│       ├── slab_land_model/     # SlabLandModel (land temperature, snow, vegetation, albedo; the bucket's soil water)
│       ├── winton_seaice_model/ # WintonSeaiceModel (thsice port: snow + two ice layers, frazil)
│       └── slab_atmosphere_model/  # SlabAtmosphereModel (idealized, for tests)
│           # each model directory holds a params.py: its flax.struct parameters
├── data/                        # packaged grids, masks and regridding weights
├── tools/                       # idealised_terrain: terrain files of an idealised geography
└── utils/                       # cycles, esmf_regrid, idealized_distribution, latlon_weights
docs/                            # Sphinx documentation (RST + MyST, shibuya theme)
├── source/design/               # design documents (this is where they go)
examples/                        # example notebooks (01_basic, 02_experimental, 03_non_geoscience)
tests/                           # tests/unit/ and tests/examples/
```

## Build & Install

```bash
pip install -e ".[dev]"
```

`jem` depends on `jcm` (jax-gcm). For development, install the sibling checkout
in editable mode *before* installing `jem`, so the pinned release does not
shadow it:

```bash
pip install -e ../jax-gcm
pip install -e ".[dev]"
```

## Testing and linting

Run all three gates locally before pushing; CI must confirm a result you have
already seen, not discover it:

```bash
ruff check .                                        # ruff==0.15.17, must be clean
JAX_PLATFORMS=cpu pytest tests -q -m "not slow"     # must pass
JAX_PLATFORMS=cpu mypy jem/ --ignore-missing-imports
```

`JAX_PLATFORMS=cpu` is required on GPU hosts: without it every test process
grabs the same GPU and XLA fails with `CUDA_ERROR_OUT_OF_MEMORY`.

Ruff is the only linter (config in `pyproject.toml`); no formatter, no
pre-commit hooks. Tests live under `tests/` (`tests/unit/`, `tests/examples/`),
named `test_*.py`. Mark tests over ~1 minute with `@pytest.mark.slow`.

## Key Coding Conventions

### Functional programming with JAX
- All functions must be **pure** (no side effects) to work with JAX
  transformations (`jit`, `grad`, `vmap`, and above all `lax.scan`).
- No Python `if`/`else` on JAX-traced values — use `jnp.where()` or
  `jax.lax.cond()`. Branching on a *static* Python configuration flag (e.g.
  `forcing_method`) at trace time is fine and is the intended pattern.
- Array shapes must be **statically known**; a step function must return a carry
  with exactly the pytree structure, shapes and dtypes it received, or
  `lax.scan` will reject it.
- Never cast a whole pytree to a dtype to make `scan` agree on structure — find
  and fix the leaf that is wrong.

### Data structures
Component state, forcing and derived quantities use `@tree_math.struct`, which
gives vector-math semantics and registers the class as a pytree. None of them
carries a clock — the coupler owns the only one:

```python
@tree_math.struct
class OceanState:
    sea_surface_temperature: jnp.ndarray
```

Only what *evolves* is state. A prescribed profile that depends on the
parameters (the ocean's mixed-layer depth) is recomputed from `carry["params"]`
in every step and written to the output as a derived field; caching it in the
state at initialization would silently make its parameters dead, with zero
gradient.

**Component parameters are differentiable.** Each slab model has a
`params.py` holding a `flax.struct.dataclass` whose numeric tunables are pytree
leaves you can take gradients with respect to, while genuinely *static*
configuration (flags selecting a code path at trace time) is marked
`pytree_node=False` and stays as Python aux data usable in ordinary `if`
branches:

```python
@struct.dataclass
class SlabOceanParameters:
    relaxation_time: float | jnp.ndarray = 60 * 86400.0              # differentiable leaf
    mixed_layer_depth_max: float | jnp.ndarray = 60.0                # differentiable leaf
    forcing_method: str = struct.field(pytree_node=False,
                                       default="none")               # static aux
```

The `float | jnp.ndarray` annotation is not decoration: mypy is a gate, and a
field annotated `jnp.ndarray` with a float default fails it, while the union
says exactly what the field accepts — a Python float from a default or a config,
or a traced array from an optimizer.

The parameters travel in the carry, as `carry["params"]`, rather than in a
closure over the model object, which is what makes `jax.grad` of a coupled run
with respect to a physical parameter work without any special casing in the
coupler. A new numeric tunable must not be made static: that hides it from
`jax.grad`, which is the whole point of the project.

### Logging, not printing
Use `logging.getLogger(__name__)`; there is **no** `print(...)` anywhere under
`jem/` and no new one should appear. A `print` inside a traced step function is
especially misleading: it fires once at trace time, not once per step. A library
must not write to a user's stdout either — the coupler logs its workflow at
DEBUG, and a driver or notebook is what prints.

### Physical constants
Constants shared with the atmosphere must come from **`jcm.constants`**, so that
the coupler and the atmosphere cannot disagree about `grav`, `cpd`, `tmelt` and
friends. Read them by attribute access on the module (`import jcm.constants as
c; ... c.grav`) rather than `from`-import, so a process-global
`set_constants(...)` override is honoured.

`jem/constants.py` holds only what `jcm.constants` genuinely does not define:
the properties of a seawater / ice *surface slab* and the bulk-formula
coefficients the idealized slab atmosphere uses. It follows the same pattern as
JCM's module — a frozen `SurfaceConstants` dataclass, a live singleton, a
`set_constants(...)` override (a whole instance or individual keyword fields)
and a module `__getattr__` — so `jem.constants.ocean_density` honours an
override made after import. Call `set_constants` *before* constructing the
components: a component reads the constants while building its initial carry and
while tracing its step.

Do not add a constant to `jem/constants.py` that `jcm.constants` already
defines. The values that used to be duplicated there were removed; the module
docstring tabulates each one against the `jcm.constants` name that replaced it,
including the three whose value changed.

### Naming
- **snake_case** for functions and variables, **PascalCase** for classes.
- Descriptive names for physical variables: `sea_surface_temperature`,
  `total_heat_flux`, `ice_frazil_melt_energy` — not `sst`, `hf`, `frzmlt`.
- Component and exchanger names share one namespace in a `Coupler` and must be
  unique. The functions that move fields between components are **exchangers**,
  not "mappers": one may regrid, compute a flux, convert units or simply copy a
  field, and "mapper" read as regridding.

### Sign and mask conventions
- Heat flux is **positive upward** (out of the surface); freshwater flux is
  positive upward (evaporation minus precipitation). JCM publishes downward
  positive, so the adapter negates once, at the boundary.
- Wind stress is the stress the atmosphere exerts **on the surface**
  (`eastward_wind_stress`/`northward_wind_stress`; westerlies give a positive
  eastward stress) — jax-gcm's "positive down" momentum flux and Veros'
  `surface_taux`, so it crosses the boundary unnegated. It is the
  atmosphere's own delivered stress, never one JEM recomputes from the wind,
  so momentum is conserved across the exchange.
- `ice_frazil_melt_energy` follows CESM's `frzmlt`: positive means the mixed
  layer went sub-freezing and new ice forms; negative means surplus heat is
  available to melt existing ice. A slab ocean clamps at freezing
  (`clamp_at_freezing`) only for a sea ice that takes that deficit (the
  Winton ice, which requires it); otherwise the mixed layer keeps it, so no
  heat is created.
- A sea ice's fraction is a fraction of the *sea part* of a cell (SPEEDY's
  `sice_am`), and its fluxes are per unit sea area. The atmosphere sees an ice
  through its fraction and, for the Winton ice, its skin temperature
  (`sea_ice_temperature`), never an effective SST: SPEEDY blends the
  two with the SST itself.
- A `SlabGrid`'s `fractional_mask` is the land fraction of each cell
  (1 = all land). A cell can hold both surfaces: `land_mask` is
  `fractional_mask > 0` and `ocean_mask` is `fractional_mask < 1`, and each
  surface is forced by the atmosphere's flux over its own part of the cell
  (the `sea_*` fields for an ocean, the `land_*` fields for a land), never by
  the grid-cell mean.
- Exactly one land evolves the land's temperature. By default it is the
  atmosphere's own (SPEEDY's slab land, inside jax-gcm), and a
  `BucketLandModel` (`land=bucket`) evolves only the soil water, forced by the
  land tile's evaporation. A `SlabLandModel` (`land=slab`) evolves the
  temperature itself, forced by the land tile's heat flux, and hands it to the
  atmosphere as `stl_am`; the atmosphere's own land must then be *prescribed*
  (`speedy_physics(land_model="prescribed")`, which `land=slab` sets), or two
  slabs are warmed by the same flux. `jem.exchangers.check_land_coupling`
  refuses that pairing, and both land models run the same soil-water code
  (`jem.components.slab.bucket_land_model`).

### Output conventions
A coupled run writes one dataset per component, and they are only useful
together if `xr.merge` aligns them rather than producing an outer join. The
conventions are JCM's, and every component follows them:

- **Dimensions** are `("time", "lon", "lat")` for a separable lon/lat grid, and
  `("time", "x", "y")` with 2-D auxiliary **`longitude`/`latitude`**
  coordinates (plus a CF `coordinates` attribute on each variable) for a
  curvilinear one — CF and xarray forbid a 2-D variable named after one of its
  own dimensions, and the 2-D coordinates are *not* called `lon`/`lat` because
  `xr.merge` of an atmosphere with a curvilinear component keeps the
  atmosphere's 1-D `lon`/`lat` and silently drops the 2-D ones of the same
  name. `jem.components.coordinates` defines both layouts for every component.
  The `x`/`y` of two components on curvilinear grids of different shapes cannot
  be merged (see `docs/source/design/output.md`).
- **Coordinate values** are degrees computed as `radians * 180 / pi` in float64
  (`jem.components.slab.grid.to_degrees`), which is character for character what
  `jcm.utils.data_to_xarray` does. Any other route risks a last-bit difference,
  which is enough to turn two 96-point longitude axes into a 119-point union.
- **The `time` coordinate** is an absolute `datetime64[ms]` axis — never
  "hours since <start>" — and record *k* is labelled with the **midpoint** of
  the interval it covers. `TimeAxis.datetimes()` is the single definition, and
  every component's `to_xarray` calls it (with `TimeAxis.attrs` for the CF
  attributes) directly rather than through a helper; it computes the same
  `datetime64[ms]` midpoints as `jcm.predictions.ModelPredictions.time_labels`,
  so every component's dataset merges with the atmosphere's on one exact time
  axis (`xr.merge(join="exact")`). JCM's own output also carries a
  `time_bounds` variable with each interval's start and end.
- **Variable names**: state and derived quantities keep their plain names, and
  every variable that came from a component's *forcing* is written with a
  `forcing_` prefix — `jem.base.component.FORCING_VARIABLE_PREFIX`,
  applied by `forcing_variable(name)`. Two components legitimately hold the
  same physical field — one produced it, the other received it — and without
  the prefix the merge of their datasets collides on the shared name. A new
  output variable that comes from `carry["forcing"]` goes through
  `forcing_variable()`; one that comes from `state` or `derived` does not.
  The prefix does not separate two *receivers* of the same flux over
  different parts of a cell (a land and a Winton sea ice both take an
  evaporation), so a land writes its tile's fluxes under the tile's name:
  `forcing_land_evaporation`, `forcing_land_total_heat_flux`.
- **Every variable is also tagged with its role**, `jem_role` — `state`,
  `derived` or `forcing` — by `jem.base.component.role_attrs(role)`, so that
  `ds.filter_by_attrs(jem_role="forcing")` answers the question without parsing
  names. The prefix and the attribute are not redundant: the prefix stops an
  `xr.merge` collision, the attribute is metadata. A variable that is none of
  the three (a grid mask, a layer thickness) is left untagged deliberately.

### Type hints and docstrings
- Type hints in public signatures; `mypy jem/ --ignore-missing-imports` is a
  gate.
- NumPy-style docstrings for public functions and classes.

### Testing
- Tests under `tests/unit/` (fast, no external data) and `tests/examples/`
  (notebook and example smoke tests).
- A coupling change is not tested until two steps through
  `Coupler.generate_trajectory_function(2)` exercise it — a unit test of one
  component's step function does not catch a carry-structure mismatch, which
  only `lax.scan` sees.
- Include gradient checks for anything that claims to be differentiable.
