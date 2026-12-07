Getting started
===============


Install JEM
-----------


.. code-block:: bash

    pip install --pre jax-esm

This installs ``jem``, its ``jem`` command and the JAX-GCM it runs on (``jcm``
from PyPI). ``--pre`` is needed while 1.0 is a release candidate.

The example notebooks are in the repository, so running them needs a
checkout, which ``pip`` installs with ``jcm`` from PyPI as well. The Veros
configurations also need the jittable Veros fork, which is not on PyPI:

.. code-block:: bash

    # Install JEM from a checkout
    git clone https://github.com/climate-analytics-lab/jax-esm
    cd jax-esm
    pip install -e "."
    cd ..

    # Optional: the jittable Veros fork, only needed for the Veros
    # configurations (+configuration=veros-double-drake / veros-earth).
    # Check out the revision CI tests (the fork's `main` is a different
    # commit). Veros is used from the checkout, as in CI: install its pinned
    # requirements and put the checkout on PYTHONPATH.
    git clone https://github.com/meteorologytoday/veros-jittable.git
    cd veros-jittable
    git checkout 180366b73b0fc1938b3db8fbdb5426bc546905c6
    pip install -r requirements.txt
    export PYTHONPATH="$PWD:$PYTHONPATH"
    cd ..

Plotting the examples needs the plotting extras, which are JEM's own, so
install them from the JEM checkout: ``cd jax-esm && pip install -e ".[plot]"``.
Every block above returns to the parent directory it started in, so that
relative path is correct whether or not the optional Veros step was run.

JAX-ESM is developed and tested against **one** JAX-GCM release, 3.1.0,
recorded as ``JCM_SUPPORTED_REV`` in :mod:`jem.components.jcm.contract`
together with every JAX-GCM name JAX-ESM calls. ``pip`` may resolve ``jcm`` to
a later 3.x release. If a coupled run then fails with an ``AttributeError``
inside ``jcm``, install 3.1.0 itself (``pip install jcm==3.1.0``); from a
checkout, ``pytest tests/unit/test_jcm_contract.py`` reports exactly which
name moved.


Your first coupled run
-----------------------

.. code-block:: bash

    python -m jem.main +configuration=aquaplanet-slab coupled_run=short_run

This composes a coupled model from the shipped ``aquaplanet-slab``
configuration (the JCM atmosphere and JEM's slab ocean, coupled with
``default_exchangers`` -- :doc:`python_api`'s worked example plus the
SST-diagnosed sea ice) and integrates two coupled days --
``short_run`` is the shortest run that exercises the whole path, meant to
check a machine can run anything at all before committing to a real
integration. It writes into a fresh Hydra run directory,
``outputs/<date>/<time>/``: one file per component per chunk,
``atm-00000000.nc``, ``ocn-00000000.nc`` and ``seaice-00000000.nc``, plus a
``checkpoint/`` directory. About 50 seconds on a laptop CPU, mostly XLA
compilation.


The command line
-----------------

``python -m jem.main`` (or the ``jem`` console script) composes the model from
Hydra config groups: JAX-ESM's own groups (``ocean``, ``land``, ``seaice``,
``coupling``, ``regrid``, ``coupled_run``, ``configuration``) sit at the top
level, and **JAX-GCM's own groups re-rooted under** ``atmosphere``, so
anything that works in ``python -m jcm.main`` works here with the group's
package spelled out.

.. code-block:: bash

    # JAX-ESM's own help (not the atmosphere's): the config groups, how the
    # atmosphere's groups are re-rooted, and worked override examples. The
    # options of a group are the files in jem/config/<group>/
    python -m jem.main --help

    # compose the fully-resolved config and print it; run nothing
    python -m jem.main +configuration=earth-slab --cfg job

.. list-table::
   :header-rows: 1

   * - To do this
     - Write this
   * - Run a named coupled configuration
     - ``+configuration=earth-slab``
   * - Compose a whole jax-gcm bundle as the atmosphere
     - ``+configuration@atmosphere=speedy-t31``
   * - Swap the atmosphere of a named SPEEDY slab configuration for another
       jax-gcm bundle
     - ``+configuration=earth-slab configuration@atmosphere=<bundle>``; see
       below for what else has to change
   * - Change one atmosphere group
     - ``diffusion@atmosphere.diffusion=strong``
   * - Use ECHAM physics
     - ``+configuration=aquaplanet-slab-echam`` or
       ``+configuration=earth-slab-echam``: jax-gcm's ``t63-echam-1m``
       atmosphere, composed whole, over the slab ocean. Any other jax-gcm
       configuration bundle is one more override,
       ``configuration@atmosphere=t63-echam-2m``. ECHAM is more than a
       ``physics`` override -- it needs its own grid, initial state, step and
       sponge -- which is why the bundle is taken as a unit.
   * - Set one atmosphere key
     - ``atmosphere.run.time_step=15`` (minutes; it has to divide the
       coupling timestep)
   * - Start the atmosphere from ERA5 (or ``jw``, ``from_state``, ...)
     - ``init@atmosphere.init=era5 atmosphere.run.start_time=2022-12-24``
   * - Choose a surface component
     - ``ocean=slab_relax ocean.sst_clim_file='${jcm_data:bc/t30/clim/forcing.nc}'``
   * - Drop one
     - ``seaice=none``
   * - Evolve the soil water (the bucket land), keeping the atmosphere's own
       land temperature
     - ``land=bucket +land.soil_water_clim_file='${jcm_data:bc/t30/clim/forcing.nc}'``
   * - Evolve the land's temperature, snow and soil water in JEM's slab land
       (SPEEDY's own land is switched off by the same option)
     - ``+configuration=earth-slab land=slab``
   * - Use the thermodynamic Winton sea ice
     - ``+configuration=earth-slab-winton`` (or ``veros-earth``), or
       ``seaice=winton +ocean.params.clamp_at_freezing=true`` in another slab
       composition; a Veros ocean's clamp is ``+ocean.clamp_at_freezing=true``
       and its ice has to be on the ocean's grid, which ``veros-earth``
       does
   * - Set a component parameter
     - ``+ocean.params.relaxation_time=1e6``
   * - Override a physical constant, for every component
     - ``+atmosphere.constants.grav=9.7``
   * - Run the whole model (atmosphere and slab components) in float64
     - ``jax_enable_x64=true``. ``ocean=veros`` selects it itself, since
       Veros cannot run in float32; ``jax_enable_x64=false`` with it is
       refused. Left unset (the default) the model is float32. It is
       process-wide and applied before any component is built.
   * - Choose the run settings
     - ``coupled_run=short_run``, or ``coupled_run.total_time="90 days"``
   * - Run to a calendar end date instead of a duration
     - ``coupled_run.total_time=null coupled_run.end_time=2011-01-01``

Several things worth knowing:

- **Spell the** ``@atmosphere``. ``+configuration=speedy-t31`` without it
  asks for that jax-gcm bundle at the *root*, where there is no ``physics``
  group for it to override, and Hydra refuses it (``Could not override
  'physics'. Did you mean to override physics@atmosphere.physics?``). The
  atmosphere's groups always carry their package:
  ``<group>@atmosphere.<group>=<option>``.
- **The named SPEEDY configurations run jax-gcm's coupled-calibrated
  SPEEDY.** ``aquaplanet-slab``, ``aquaplanet-slab-mixed-grid``, ``earth-slab``
  and ``earth-slab-winton`` take their atmosphere whole from jax-gcm's
  ``speedy-t31`` configuration bundle: SPEEDY at T31L8 with 29 parameters
  calibrated for coupled use, at the 30-minute atmosphere step the calibration
  was made at (jax-gcm's ``docs/source/design/speedy_retune.md``). That
  calibration was a fit at T31 against observations (CERES, GPCP, ERA5 and
  others) with *prescribed* SSTs, so that the top-of-atmosphere budget and the
  surface fluxes handed to an ocean are credible; a coupled run, whose SST
  responds, is therefore not guaranteed drift-free. The bare
  ``python -m jem.main`` composition (``physics@atmosphere.physics=speedy`` at
  jax-gcm's default run step) and a Python-built ``jcm.model.Model()`` run
  SPEEDY's *reference* values instead. The calibrated atmosphere alone is
  ``+configuration@atmosphere=speedy-t31``, and from Python
  ``jem.configurations.load("<name>")``. The values live once, in jax-gcm; a
  JEM configuration file does not restate them.
- **Swapping the atmosphere of a named configuration** for another jax-gcm
  bundle is ``configuration@atmosphere=<bundle>`` (the configuration lists the
  bundle first in its defaults, which is what makes it overridable by name).
  The bundle's physics, grid and step arrive with it, and the configuration's
  own overrides (terrain, forcing, ocean, sea ice, land) still apply on top.
  What does not follow automatically: files tied to the old grid (the Earth
  configurations' T30 terrain and climatology are on the T31 grid, and the
  mixed-grid configuration's regridding weights are for T31), the surface
  components' constraints on the physics (the Winton ice and the bucket and slab lands
  need SPEEDY's flux tiles), and the parameter fit, which belongs to SPEEDY at
  T31.
- **The atmosphere has to have a surface.** A physics package is coupled
  through the surface fluxes it publishes: SPEEDY, the default, and ECHAM do,
  while ``physics@atmosphere.physics=held_suarez`` resolves none and is
  refused when the model is built.
- **The coupled run's own settings are** ``coupled_run``, **not** ``run``.
  ``atmosphere.run`` is the atmosphere's own run config, and a ``run`` group
  here would shadow jax-gcm's -- Hydra resolves a group option from the first
  search-path entry that has it, and jax-gcm's ``run/default.yaml`` and
  ``run/longrun.yaml`` would otherwise be picked up in its place.
  ``coupled_run/default.yaml`` is the complete schema, so every key is
  overridable without a ``+``.
- **Exactly one of** ``coupled_run.total_time`` **and** ``coupled_run.end_time``
  **is set.** ``total_time`` is a fixed duration ("years" and "months" are
  refused); ``end_time`` is an ISO date for a calendar target, and setting it
  needs ``coupled_run.total_time=null`` too.
- **The atmosphere's** ``init`` **group is jax-gcm's own.** ``isothermal``
  (the default, at rest), ``balanced_isothermal``, ``jw``, ``era5`` (the
  WeatherBench2 analysis at ``atmosphere.init.date``, or at the run's start
  date) and ``from_state`` (a saved state, with its physics carry) mean what
  they mean in ``python -m jcm.main``; ``jem.runners.build_initial_state``
  builds them with the same jax-gcm functions.
- **Single-quote a** ``${...}`` **resolver.** ``'${jcm_data:bc/t30/clim/forcing.nc}'``
  is a resolver Hydra expands when the config is composed; unquoted, the shell
  expands ``${...}`` to nothing first, so the override arrives empty.
- **A ``+`` prefixes a key that has no YAML entry to override**, such as
  ``+ocean.params.relaxation_time=1e6``: the component's physics defaults live
  on its Python class, not in a YAML file, so there is no key there for a
  plain override to find.
- **The exit status means what a scheduler thinks it means.** ``0`` when the
  run reached the time it was asked for, ``1`` when the health gate stopped it
  early (the output and checkpoint written so far are kept, and the reason is
  logged). So ``python -m jem.main ... && <post-processing>`` runs the
  post-processing only on a run that finished.

The YAML is wiring only -- ``_target_``, required input files, and the
non-default choices that define a named configuration. Every physics default
lives on the Python class that owns it, and every *run* default on
``jem.driver.run_chunked``.


The same run in Python
-----------------------

The configuration layer is a thin wiring layer over exactly the objects it
builds -- :doc:`python_api` gives the complete construction, in the order the
pieces above come from: the wrapper, the grid, the exchanger, the coupler and
the run loop.

``+configuration=<name>``'s Python equivalent is :func:`jem.configurations.load`
(issue #131) -- the *recipe door* onto the same
``jem/config/configuration/*.yaml`` this section's ``+configuration=`` composes,
built through the same ``jem.runners`` the CLI uses, with no Hydra visible to
the caller:

.. code-block:: python

    from jem import configurations, run_chunked

    exp = configurations.load("earth-slab")
    exp.coupler                                       # the built Coupler
    result = run_chunked(exp.coupler, **exp.run_kwargs)

``run_chunked(exp.coupler, **exp.run_kwargs)`` reproduces the CLI's build and
its ``coupled_run`` settings exactly, but NOT everything ``python -m
jem.main`` does around that build -- see :func:`jem.configurations.load`'s
own docstring for the precise, short list (a fresh ``output_dir`` of the
door's own rather than the CLI's Hydra-managed one, no logger-level change)
and for why a ``+atmosphere.constants.*`` override outlives the call that
applied it.

See :doc:`python_api`'s *Validated configurations from Python* section for
the escape hatch onto an override (a dotted key or a config-group selection
such as ``seaice="none"``) and why a notebook that runs a shipped
configuration should load it through this door rather than rebuilding it by
hand.


Long runs: checkpoints and resume
-----------------------------------

.. code-block:: bash

    python -m jem.main +configuration=earth-slab coupled_run=long_run

Checkpointing is on by default, into ``<output_dir>/checkpoint`` -- a relative
``checkpoint_path`` resolves against the run's own output directory, which
Hydra makes fresh each run. Point a second run at the first's output directory
(``coupled_run.output_dir=outputs/2026-09-16/11-04-02``) and it continues from
the coupled step the checkpoint holds, saying so in its log; an absolute
``coupled_run.checkpoint_path`` is used as given, and
``coupled_run.checkpoint_path=null`` turns checkpointing off.

To start an experiment from a state another run spun up -- often under a
different start date -- name that run's checkpoint directory:

.. code-block:: bash

    python -m jem.main +configuration=earth-slab \
        coupled_run.initial_condition=/scratch/spinup/checkpoint

The state is kept and the clock restarts at the atmosphere's ``start_time``.
The parameters and prescribed forcing (``q_flux`` climatologies, the
atmosphere's boundary conditions) are **this run's configuration, not the
spin-up's**, so a branch experiment that changes a parameter runs with it; the
log names every leaf whose value differs from the checkpoint's. A *resume*, in
contrast, continues with the checkpoint's parameters (it is the same run) and
logs one warning if the configuration has since changed -- to run with the
changed value, start a new run from that checkpoint with ``initial_condition``.
The experiment writes its own checkpoint, and repeating the same command
resumes *that* rather than starting again from the spun-up state: a complete
checkpoint at ``checkpoint_path`` takes precedence over ``initial_condition``,
and the log's first line says which one the run started from. See
:doc:`design/running` for the worked examples, ``checkpoint_interval``,
``subsample``, ``output_averages`` and the in-scan reductions in
``jem.accumulate``.


Where next
-----------

- :doc:`examples` -- the eight named configurations, each with the one command
  that runs it and what it couples, and the example notebooks.
- :doc:`issues` -- what 1.0 does not do yet, and the consequence of each.
- :doc:`adding_a_component` -- wrapping an external model to join a coupled
  run.
- :doc:`experimental` -- features still under development.
- :doc:`design/architecture` -- the coupling core, and a map of the design
  docs below.
- :doc:`design/carry_and_clock` -- the carry layout and the component
  contract.
- :doc:`design/exchange` -- the exchanger contract and the declarative
  exchange table.
- :doc:`design/running` -- the checkpoint format, for anyone debugging or
  extending the coupler.
