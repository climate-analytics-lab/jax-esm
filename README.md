# JAX-ESM

A fully differentiable Earth-system coupler in JAX.

[![Tests](https://github.com/climate-analytics-lab/jax-esm/actions/workflows/tests.yml/badge.svg)](https://github.com/climate-analytics-lab/jax-esm/actions/workflows/tests.yml)
[![Docs](https://img.shields.io/badge/docs-source-blue)](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/index.rst)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/climate-analytics-lab/jax-esm/blob/main/LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Status: Beta](https://img.shields.io/badge/status-beta-yellow)

JAX-ESM (`jem`) does not implement a climate model of its own: it couples
independently-developed components — the JCM spectral atmosphere from
[jax-gcm](https://github.com/climate-analytics-lab/jax-gcm) (SPEEDY or
ICON/ECHAM physics), JEM's own slab ocean, land (bucket or slab) and sea-ice models, and
the [Veros](https://github.com/meteorologytoday/veros-jittable) ocean GCM —
into one JIT-compiled, end-to-end differentiable `jax.lax.scan` trajectory.
Every component's physical parameters travel in the scan carry as pytrees, so
`jax.grad` reaches them through a whole coupled run: calibration against
observations, hybrid physics-ML and sensitivity studies, with no adjoint
model to write. [`docs/source/python_api.md`](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/python_api.md)
shows `jax.grad` of a coupled run with respect to a component parameter, and
[this notebook](https://github.com/climate-analytics-lab/jax-esm/blob/main/examples/01_basic/03_aquaplanet_response_to_SST_perturbation_using_gradient.ipynb)
differentiates a coupled run with respect to its initial sea surface
temperature (a tangent-linear sensitivity with `jax.jvp`).

- **Any model plugs in.** A component is any object with a `name`,
  `initialize()` and `step(carry, time)` — a protocol, not a base class.
- **Explicit coupling.** Components exchange fields only through exchangers:
  plain functions that regrid, convert units or compute a flux.
- **One clock.** Every component steps on the same `jax_datetime` clock, and
  every component's output merges onto one time axis.
- **One run loop.** `run_chunked` handles chunking, output, checkpoint/resume
  and a health gate, with in-scan monthly means for long runs.
- **One command.** `python -m jem.main` (also installed as `jem`) composes a
  coupled model from Hydra config groups, with named configurations from an
  aquaplanet slab ocean to a Veros Earth.

![Surface specific humidity from a coupled JCM/slab-ocean run](https://github.com/climate-analytics-lab/jax-esm/raw/main/gallery/JCM_SOM_demo.gif)

## Installation

```bash
pip install --pre jax-esm
```

This installs `jem` and the jax-gcm it runs on (`jcm` from PyPI). `--pre` is
needed while 1.0 is a release candidate. JAX-ESM is tested against **one**
jax-gcm release, 3.1.0, recorded in
[`jem/components/jcm/contract.py`](https://github.com/climate-analytics-lab/jax-esm/blob/main/jem/components/jcm/contract.py) with every
jax-gcm name JAX-ESM calls.

The Veros configurations also need the jittable Veros fork, which is not on
PyPI:

```bash
# Optional: the jittable Veros fork, only needed for the Veros configurations.
# Check out the revision CI tests (the fork's `main` is a different commit).
# Veros is used from the checkout, as in CI: install its pinned requirements
# and put the checkout on PYTHONPATH.
git clone https://github.com/meteorologytoday/veros-jittable.git
cd veros-jittable && git checkout 180366b73b0fc1938b3db8fbdb5426bc546905c6 && pip install -r requirements.txt
export PYTHONPATH="$PWD:$PYTHONPATH"
```

See [`docs/source/getting_started.rst`](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/getting_started.rst) for
the install from a checkout and
[`docs/source/developers.rst`](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/developers.rst) for a development
install and the test/lint gates.

## Quick start

A complete, runnable aquaplanet simulation coupling the JCM atmosphere to
JEM's slab ocean — a couple of minutes on a laptop CPU:

```python
import jax_datetime as jdt
import jcm
from jcm.physics.speedy.speedy_coords import get_speedy_coords

from jem import Coupler, default_exchangers, run_chunked
from jem.components import JCMComponent, SlabOceanModel
from jem.components.slab import SlabGrid

start_date = jdt.to_datetime("2000-01-01")
coupling_timestep = jdt.to_timedelta(1, "day")

# The JCM atmosphere: a plain jcm.model.Model, wrapped as a component.
atm_model = jcm.model.Model(coords=get_speedy_coords(), start_time=start_date)
atm = JCMComponent(atm_model)

# Aquaplanet: the slab grid is built from the atmosphere's own horizontal grid,
# and with no fractional mask every cell is ocean.
grid = SlabGrid.from_coords(atm_model.coords.horizontal)

# An exchanger is the only place where components exchange information.
# `default_exchangers` is the standard wiring written down once — here, the
# atmosphere's surface heat flux drives the ocean and the ocean's SST comes
# back as the atmosphere's boundary condition — filtered to whichever of the
# standard components (`atm`, `ocn`, `lnd`, `seaice`) are present.
components = {"atm": atm, "ocn": SlabOceanModel(grid)}
coupler = Coupler(
    components,
    default_exchangers(components),
    coupling_timestep=coupling_timestep,
    start_date=start_date,
)
print(repr(coupler))

# One run loop for every coupled run: integrate a chunk, write one file per
# component, check the atmosphere is still healthy, repeat. Every run default
# lives on `run_chunked` itself. Each file is named after the coupled step its
# chunk starts at, so this writes `atm-00000000.nc` and `atm-00000005.nc`
# (and the ocean's two) into `output/`.
result = run_chunked(
    coupler, total_time="10 days", chunk="5 days", output_dir="output"
)
print(result.steps_completed, "coupled steps;", len(result.paths), "files")
```

The closest shipped configuration, composed from Hydra config groups instead
of built by hand:

```bash
python -m jem.main +configuration=aquaplanet-slab coupled_run=short_run
```

It is not the identical run. `aquaplanet-slab` adds an SST-diagnosed slab sea
ice, runs SPEEDY with jax-gcm's coupled-calibrated parameters (the `Model(...)`
above runs SPEEDY's reference values; see the note under the named
configurations below), and `short_run` integrates 2 days where the script above
integrates 10. Both step the atmosphere at 30 minutes. To reproduce the
configuration from Python, load it with `jem.configurations`
([`docs/source/python_api.md`](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/python_api.md)).

See [`docs/source/getting_started.rst`](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/getting_started.rst) for
the overrides, and [`docs/source/python_api.md`](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/python_api.md)
for the complete construction (the declarative exchange table, parameters,
long runs and checkpoints).

## What is in the box

Components (`jem.components`; each a plain object satisfying the `Component`
protocol):

- `JCMComponent` — the JCM atmosphere (SPEEDY or ECHAM physics).
- `SlabOceanModel` — a mixed-layer ocean, free, relaxed to an SST
  climatology, or driven by a Q-flux.
- `SlabSeaiceModel` — sea ice diagnosed from the ocean's SST;
  `WintonSeaiceModel` — Winton's thermodynamic snow-and-ice model, with an
  energy budget and optional ice transport.
- `BucketLandModel` — a two-layer soil-water bucket under the atmosphere's own
  land (`land=bucket`); `SlabLandModel` — JEM's own land (`land=slab`):
  temperature, snow, the same soil-water bucket, vegetation and albedo, with
  the atmosphere's built-in land switched off. Without a land component
  (`land=none`, the default) the land is the atmosphere's own.
- `VerosComponent` — the Veros ocean GCM (optional dependency).
- `SlabAtmosphereModel` — an idealized atmosphere, for tests and examples with
  no climate in them.

Named configurations (`python -m jem.main +configuration=<name>`, or
`jem.configurations.load("<name>")` from Python): `aquaplanet-slab`,
`aquaplanet-slab-echam`, `aquaplanet-slab-mixed-grid`, `earth-slab`,
`earth-slab-echam`, `earth-slab-winton`, `veros-double-drake` and
`veros-earth`.
[Examples](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/examples.rst)
tabulates what each couples and its command.

Every named configuration takes its atmosphere whole from a jax-gcm
configuration bundle. The six SPEEDY ones (all but the two `-echam`) run
jax-gcm's parameters for SPEEDY calibrated for coupled use, at the 30-minute
atmosphere step they were calibrated at, from its `speedy-t31` bundle
(jax-gcm's `docs/source/design/speedy_retune.md`); the two ECHAM ones run its
`t63-echam-1m` bundle, and `configuration@atmosphere=<bundle>` swaps in
another. The
calibration was a fit of 29 values at T31 against observations (CERES, GPCP,
ERA5 and others) with *prescribed* SSTs, so that the top-of-atmosphere budget
and the surface fluxes handed to an ocean are credible; a coupled run is
therefore not guaranteed drift-free. A bare `python -m jem.main` composition
and a Python-built `jcm.model.Model()` run SPEEDY's reference values instead.
The calibrated atmosphere alone is `+configuration@atmosphere=speedy-t31`, and
from Python `jem.configurations.load("<name>")`.

Also:

- `jem.adjoint` — gradients of long, high-resolution runs with host-memory
  checkpoints ([design note](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/design/differentiating_long_runs.md)).
- `jem.plot` — the helpers the notebooks share: opening a run's output, area
  means, maps and animations (maps need the `plot` extra).
- `jem.accumulate` — in-scan reductions such as `monthly_mean`.

## Documentation

- [Getting started](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/getting_started.rst) — install, your first coupled run, the command line
- [Python API](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/python_api.md) — the complete direct-Python construction
- [Design notes](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/design.rst) — the coupling core, carry and clock, exchangers, chunked runs and checkpoints, configuration
- [Adding a component](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/adding_a_component.rst) — wrapping an external model to join a coupled run
- [Examples](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/examples.rst) — every named configuration with its command, and the example notebooks
- [Known limitations](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/issues.rst) — what 1.0 does not do, and the consequence of each

## Contributing

See [`docs/source/developers.rst`](https://github.com/climate-analytics-lab/jax-esm/blob/main/docs/source/developers.rst) for a
development install and the gates (`ruff`, `pytest`, `mypy`) that must pass
before a pull request, and `CLAUDE.md` for the project's conventions.

## License

MIT — see [LICENSE](https://github.com/climate-analytics-lab/jax-esm/blob/main/LICENSE).
