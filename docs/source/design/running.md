# Running a model

A `Coupler` produces functions, not runs. `jem.driver.run_chunked` is the one
loop that turns one into a run, and **every run default lives on its
signature** — the config group `coupled_run` (see {doc}`configuration`) names
the same keys and repeats none of the values.

```python
from jem import run_chunked

result = run_chunked(
    coupler,
    total_time="2190 days",       # a whole number of chunks
    chunk="30 days",
    output_dir="output",
    output_averages=True,         # one record per chunk: its 30-day-window mean
    checkpoint_path="checkpoint",
)
```

Per chunk it integrates, labels and writes the output, checkpoints, and
checks the state is still healthy:

```
carry = initial_carry or initial_condition or coupler.initialize()   # or the checkpoint's
for steps in batches:                # `steps` is the chunk, except that the first
    first_step = int(carry.step)     #   batch of an off-grid start and the last
                                     #   can be short
    trajectory = compiled[steps]     # one compiled trajectory per length
    carry, diagnostics = trajectory(carry)
    datasets = chunk_datasets(coupler, diagnostics, first_step=first_step)
    reduced  = postprocess_datasets(datasets, output_averages=…, subsample=…,
                                    first_step=first_step, steps=steps)
    paths += write_chunk(reduced, output_dir, first_step)
    ok, report = health_check(datasets, chunk_index, elapsed_days)   # UNreduced
    if ok or not bail_on_unhealthy:
        if due(int(carry.step)) or last chunk:      # see checkpoint_interval
            coupler.save_carry(carry, checkpoint_path)
```

It returns a `RunResult`: the `final_carry`, `steps_completed`
(`int(final_carry.step)` — the run's position on the clock, including
whatever a checkpoint restored, not the number of steps this call
integrated), `completed`, one `report` per chunk, every `path` written, and
the `accumulator` if the run was given a reduction.

## Chunking

A run's length is exactly one of `total_time`, a fixed duration — a string
such as `"30 days"` or a number of days, parsed by
`jcm.date.parse_duration_seconds` — and `end_time`, an absolute ISO
date/datetime, for which the length is `end_time - coupler.start_date` in
whole seconds. `end_time` is how a run is given a calendar target:
`parse_duration_seconds` rejects `"year"` and `"month"`, which are not fixed
lengths.

`chunk` is a fixed duration in the same forms. It and the run length must
both be whole multiples of the coupling timestep — a coupled step is the
smallest thing the loop can integrate. The run length need **not** be a
whole multiple of `chunk`: the last chunk is then shorter, at the cost of one
extra compiled trajectory. A calendar `end_time` rarely divides evenly —
2001-01-01 to 2011-01-01 is 3652 days, so 30-day chunks end with a 22-day
one. Everything is checked before anything is built or compiled, and each
message names the quantities involved.

**Chunks sit on a grid.** Chunk boundaries are the multiples of `chunk`
counted from step 0 of the run — the same grid `checkpoint_interval` and
`subsample` are counted on. A run that starts *off* it — extending a run whose
last chunk was short by giving a later `end_time`, or resuming a checkpoint
written under a different `chunk` — integrates a **short first chunk**, just
long enough to reach the next multiple, and every later chunk is a whole one
on the grid. Without that, the run's chunks would end at offsets from the
grid and none before the last could land on a multiple of the
`checkpoint_interval`, so the run would checkpoint only when it finished. The
cost is one more compiled trajectory, for the short chunk (which is the
same one as the short last chunk when they happen to be the same length). The
first file is named after the step the run resumed at, like every other file;
`chunk_index`, the counter the health check and the log line report, is the
grid chunk a batch lies in, so the short first piece of a chunk the earlier run
stopped inside carries that chunk's index.

## The health gate

`default_health_check` runs `jcm.diagnostics.check_health` on
`datasets["atm"]`, so a coupled run stops on the same evidence an uncoupled
atmosphere does, and `bail_on_unhealthy` (the default) stops at the first
chunk it rejects rather than spending a queue slot integrating a broken
state. The output written so far is kept and `RunResult.completed` is
False. A coupled model with **no** atmosphere gets `{"skipped": "no
atmosphere"}` — an abstention, not a pass: a gate for the surface
components would have to know each one's physical ranges, which is the
components' business. The run says so once, at WARNING, so a model that
registers its atmosphere under another name is told it has no gate rather than
reading a gate that never looked as one that passed; it supplies one with
`health_check=` (a function that looks the atmosphere up by its name).
`health_check=None` removes the gate entirely, silently and on purpose, and
`bail_on_unhealthy=False` logs and carries on, which is what a run studying
the instability itself wants.

The gate is given the chunk **as it was integrated** — every record — and
not the thinned or averaged datasets that were written. That distinction is
the difference between a working gate and one that cannot see:
`check_health` judges a chunk by its last record and by extremes, while
`output_averages=True` replaces the chunk with a mean that (xarray skips
NaNs) drops a NaN entirely and dilutes a finite extreme, and `subsample=n`
need not keep the last record at all. An atmosphere that blew up in the
last hours of a month would then be reported healthy and checkpointed. So
the loop labels the chunk once with `chunk_datasets`, hands *that* to the
gate, and applies `postprocess_datasets` only to the copy it writes. What
the gate can resolve is one **coupling step**: `JCMComponent` integrates
each coupling step with JCM's own `output_averages`, so the records being
judged are already step means — a NaN propagates through that mean, a
finite excursion shorter than a coupling step need not.

The gate also runs **before** the checkpoint, and a chunk it rejects is not
checkpointed (unless `bail_on_unhealthy=False`, where the run carries on and
so must stay resumable): there is only one checkpoint directory, overwritten
in place, so saving a rejected state would replace the last healthy restart
point with a broken one. Bailing instead leaves the restart point at the
last chunk that passed, so the run resumes by repeating the chunk that
failed — which is why that chunk's output files are overwritten on the
resume, with the warning `write_chunk` logs.

## Checkpoints and resume

**The clock is part of the checkpoint because it is part of the state.**
`CoupledCarry.time` — the carried `jax_datetime.Datetime` — and
`CoupledCarry.step` are saved beside every component's own carry; a
directory whose `carry.msgpack` does not hold them is refused rather than
resumed from a guess, since the run's position in the seasonal cycle would
otherwise be unrecoverable.

The format is jax-gcm's: `jem.checkpoint.save(carry, path)` flattens any
pytree to a list of typed arrays serialised with flax's **MessagePack**
codec (`flax.serialization.msgpack_serialize`, hence `carry.msgpack`); the
tree itself is never stored (which keeps the format small), but a manifest
of each leaf's path, shape and dtype is, plus the repr of the whole
`PyTreeDef`. `load(template, path)` rebuilds the tree from a *template*'s
treedef and checks every leaf against the manifest, so a checkpoint written
by a different grid or component composition fails naming the leaf, rather
than deserialising into something that only explodes later inside a
`lax.scan` — including the cases no single leaf can show by itself, such as
a component whose carry holds no arrays at all (renaming it would otherwise
load cleanly and resume a different composition). A **static**
(`pytree_node=False`) parameter that changed value is refused the same way:
JAX keeps it inside the `PyTreeDef`, so resuming with `forcing_method`
edited from `"none"` to `"qflux"` would otherwise silently run a different
model. A *differentiable* parameter is a leaf, so `Coupler.load_carry` restores it
from the checkpoint like any other leaf; what the *driver* does about a value
that differs from the configured one is the next section.

**Loading is all-or-nothing**: the template built from `initialize()`
supplies only the pytree *structure*, every leaf of the restored carry
`Coupler.load_carry` returns comes
from the checkpoint, and a component the checkpoint does not hold is a
`ValueError` rather than being quietly left at its initial state — which
would continue one part of the model from the saved step while another
restarted at the start date, a run that is neither a resume nor a cold
start.

**A resume and an `initial_condition` take different things from the
checkpoint.** A carry's `params` (the differentiable physical parameters) and
the prescribed part of its `forcing` are leaves like the state is, so
restoring "everything" would silently discard the values the run was
configured with. `run_chunked` therefore decides by what the checkpoint is for:

| | the run's own checkpoint (a **resume**) | `initial_condition` (a **new run** from a spun-up state) |
|---|---|---|
| state, derived, lagged (exchanger-written) forcing, the clock's step and time | checkpoint | checkpoint (clock reset onto this coupler's start date) |
| `params` of every component | checkpoint; a WARNING names each leaf that differs from the configured one | **configured** model's; INFO names each leaf that differs from the checkpoint's |
| prescribed `forcing` (fields no exchanger writes) | checkpoint; same WARNING | **configured** model's; same INFO |

A resume has to be the same run carried on (bit-identical to the
uninterrupted one), which is why it keeps the checkpoint's values and only
reports drift, once, with how to get the other behaviour: start a new run from
the checkpoint with `initial_condition`. A branch experiment (spin up, then
change a parameter and run from the spin-up) is an `initial_condition` run
and integrates with the parameter it was configured with.

"Prescribed forcing" is read from the coupling table: a field of
`carry["forcing"]` that no `jem.exchangers.Exchange` writes
(`jem.exchangers.exchanged_fields`) is configuration, such as the slab
ocean's `q_flux` climatology or the atmosphere's boundary conditions, and a
field an exchanger writes is the flux the component was last given, which is
state. Only the exchangers the workflow runs count, as they do when the
atmosphere's exchanged forcing is declared: one that is registered and left
out of `coupling.workflow` (an uncoupled comparison run) writes nothing, so
every `forcing` field of such a run is prescribed and is the configured
model's. Where the table cannot be read, the forcing is restored whole and the
log says why: a hand-written exchanger (an arbitrary function) that the
workflow runs hides which fields it writes, so every `forcing` of that coupler
(its `params` are still taken),
or a nested coupler that an outer table writes into; a component that
checkpoints itself (Veros) is restored whole, since its carry layout is its
own. A component that updates its own `forcing` inside `step` must keep that
field under `state`, or it would be mistaken for a prescribed one. A nested
`Coupler` is walked with its own components and table. Static
(`pytree_node=False`) parameters are refused on mismatch by the `PyTreeDef`
check either way. A parameter read only by `initialize` (an initial-condition
parameter such as the slab ocean's `initial_sst`) is a leaf like the others,
so a resume that changes it is reported even though the state it shaped is
already in the checkpoint.

**The coupler is what a driver checkpoints through**, in one call each way:

```python
model.save_carry(final_carry, checkpoint_dir / f"step_{int(final_carry.step):08d}")
carry = model.load_carry(saved)
```

Which components need writing by hand rather than pickling is a property of
the *components* — `VerosComponent` has to go through Veros' HDF5 restart
writer because a `VerosState` is not a pytree — and the coupler is the one
object that knows them all, deriving the savers/loaders itself from
`isinstance(component, SupportsCheckpoint)`. A `Coupler` implements
`SupportsCheckpoint` itself, so this **recurses**: an outer coupler sees a
nested coupler as a component that writes itself, hands it `directory /
<its registered name>`, and the inner coupler writes its own components and
its own `carry.msgpack` there.

**The carry file is the marker**, written last by renaming a flushed,
fsynced temporary over its final name: a directory without one is not a
checkpoint, `load_coupled_carry` refuses it, and
`latest_complete_checkpoint(root, pattern="step_*")` skips over it (with a
warning) in favour of the newest complete one.

**A save never destroys the checkpoint it replaces.** `run_chunked` rewrites
one checkpoint directory after every chunk, so the directory being
overwritten is the run's only restart point. The new checkpoint is therefore
written whole into a sibling directory, `<directory>.saving`, and swapped in
with two renames only once its carry file exists (the old one aside to
`<directory>.replaced`, the new one into place, then the old one deleted). A
save that fails -- a full disk, a killed job, an exception in a component's
`save_carry` -- leaves a complete checkpoint behind whenever it happens, and
the next save or load puts the newest one back at `<directory>`
(`jem.checkpoint.recover_interrupted_save`, logged at WARNING), so the
resubmitted command resumes from the last chunk that was checkpointed rather
than from the start date. Because the directory is replaced wholesale it has
to be the checkpoint's own: a save into a directory holding anything else
(a `checkpoint_path` pointed at the output directory, say) is refused.

`run_chunked` keeps a **single checkpoint directory**, rewritten after every
chunk the health gate accepts, rather than a directory of dated restart
points — that is what makes resuming a run the same command as starting it:
point at the path, and the run either starts from scratch or continues from
where it stopped. The cost is that only the newest state survives; a run
that wants a history of restart points keeps its own directory of them and
hands each one in as `initial_carry`. Checkpointing is **on by default**
(`checkpoint_path="checkpoint"`, resolved against `output_dir` when
relative — Hydra gives every run a fresh output directory, so resuming
means pointing a second run at the first's output directory).
`checkpoint_path=null` turns it off.

`checkpoint_interval` (`None` by default: after every chunk) saves less
often than every chunk, for a run whose chunks are short for one of the
*other* reasons a chunk exists — a health check every few days, an output
file per day. It must be a whole multiple of `chunk`, and is counted in
coupled steps from the **start of the run** rather than of the call, so a
run stopped and resumed checkpoints at the same points an uninterrupted one
does. The last chunk of a **completed** run is always checkpointed whatever
the interval says, and a run the health gate **stops** writes the last chunk
that *passed*, so what the interval risks is only a run that is *killed*
outright: that falls back to the last interval boundary and re-integrates
(and rewrites the output files of) the chunks after it on resume — safe
because a file is named after the coupled step its chunk starts at, so the
second pass writes the same names from the same starting state, provided
the resume keeps the same `chunk` (checked before compiling anything, with
a `ValueError` naming the files if a changed `chunk` would overwrite records
another chunk's file already holds).

`run_chunked` logs the provenance of the carry it is about to integrate, at
INFO, in one line before anything is compiled — "Starting from
`coupler.initialize()`", "Starting from the `initial_carry` argument",
"Starting from initial_condition ...", or
"Resumed from checkpoint ... at coupled step N" — because resuming a run is
the *same command* as starting one, so nothing else says which happened. A
checkpoint directory with no carry file in it is a WARNING (it is not what a
save leaves, interrupted or not, so something else emptied it and the run
starts over); a path with nothing at it is INFO
(what every first run into a fresh output directory sees).

**A spun-up state as the initial condition of a run with another start
date.** `initial_carry` must have this coupler's clock -- `time` equal to
`start_date + step * dt` -- exactly as a resumed checkpoint must
(`Coupler.require_consistent_clock`, applied by `load_carry` and by
`run_chunked` before anything is compiled). A carry from a run with a
different start date fails that check with a message naming both ways in, one
per interface:

- **Python:** `Coupler.restart_clock` returns the carry with the coupled clock
  at this coupler's `start_date` and `step` 0, and asks every component that
  keeps a clock of its own (JCM, Veros, a nested coupler) to reset it too; the
  result goes in as `initial_carry`.
- **A checkpoint directory, from Python or the command line:**
  `run_chunked(initial_condition=directory)`, which
  `coupled_run.initial_condition=directory` sets. The runner is generic --
  `build_run_kwargs` hands every `coupled_run` key to `run_chunked` -- so the
  key names a directory and nothing about which components the run has. The
  driver loads it with `coupler.load_carry(directory, check_clock=False)` and
  applies `restart_clock`, i.e. exactly the Python route, so the two cannot
  differ. It is an argument of `run_chunked` rather than a step of the
  runner because a checkpoint directory is the only form of state a command
  line can name, and every run knob lives on the one signature. Naming a
  directory that holds no carry file is a `ValueError`: the state was asked
  for by name, and quietly starting from `coupler.initialize()` would give an
  experiment that never saw the spin-up.

`initial_condition` and `initial_carry` are mutually exclusive. Only
`initial_condition` swaps in the configured parameters and prescribed forcing
(see *Checkpoints and resume*); an `initial_carry` is used exactly as given.

**Precedence with `checkpoint_path`.** A complete checkpoint at
`checkpoint_path` wins over `initial_condition` (and over `initial_carry`), and
the provenance line says the argument went unused. `initial_condition` is
where a run that has *not started* begins; once the run has written its own
checkpoint, that is the run, and starting from the spun-up state again would
discard what it integrated. So one command launches an experiment from a
spun-up state and, repeated, resumes it:

```bash
python -m jem.main +configuration=earth-slab \
    coupled_run.initial_condition=/scratch/spinup/checkpoint \
    coupled_run.output_dir=/scratch/experiment
```

Pointing `checkpoint_path` itself at the spun-up checkpoint is a resume, and is
refused under another start date. After the reset the seasonal cycle, the
output labels and file names, `checkpoint_interval` and `subsample` all count
from the new start; see *Reusing a state under another start date* in
{doc}`carry_and_clock` for what each component resets and why.

## Output files and reductions

**Output files.** One file per component per chunk,
`<output_dir>/<component>-<first step:08d>.nc`, named after the coupled
step the chunk starts at — unique however the run was chunked, since a
chunk *index* would collide across two runs chunked differently.
`write_chunk` warns when it overwrites an existing file (normally a rerun
into the same directory, or a resume that repeats a chunk).

**Provenance.** Matching jax-gcm's convention, `run_chunked` stamps
flat `jem_prov_*` global attributes (plus `jcm_prov_chunk_wall_seconds`
for downstream throughput readers) onto every chunk dataset it writes and
writes a `<component>-<first step:08d>.nc.provenance.json` sidecar beside
each `.nc` file. The sidecar carries the full composed Hydra config (when
run through `jem.runners.run`), git SHAs and dirty-tree fingerprints for
`jem`, `jcm`, `veros` and any other imported editable libraries (`jem`'s
tree is dirty when a *tracked* file differs from `HEAD`: an untracked file
is not code state, which is what lets a run write its output inside the
checkout without changing its own `run_hash`), the JAX
precision and device environment, resolved input files (with forced
content SHA-256 digests for warm-start initial conditions — both
`atmosphere.init.file` and `coupled_run.initial_condition`), run-shaping
facts merged from `jcm.provenance`, the coupled model's clock and workflow,
every component's effective parameter values, and a single `run_hash`. Set
`JEM_HASH_INPUTS=1` (or
`JCM_HASH_INPUTS=1`) to content-hash every recorded input file.

The parameters in the record are the ones the run integrates. The
atmosphere's are jax-gcm's own record, keyed `<term>.<variable>.<field>`.
Every other component's are read from the carry the run starts from
(`carry["params"]`) and keyed `<component>.<field>` — `ocn.relaxation_time`,
or `<coupler>/<component>.<field>` inside a nested coupler — with static
fields such as `forcing_method` included. Reading the carry, not the
component, is what makes the record right for parameters chosen after
construction (`Coupler.initialize({"ocn": params})`, an `initial_carry`) and
for a resumed run, which integrates its checkpoint's parameters whatever the
components were rebuilt with. A scalar is recorded as its value in the run's
precision, an array of up to 64 elements as its values with its shape and
dtype, and a larger one as its shape, dtype and SHA-256. The whole record is
in the sidecar and in the `run_hash`; the netCDF attributes carry its digest,
`jem_prov_params_sha`.

The coupled model is read from the `Coupler` the run integrates, for the
same reason. The record's `coupler` entry holds its `start_date`, its
`coupling_timestep_seconds`, the `workflow` a coupled step runs (in order,
a repeated element once per run) and its `components` by name: the class of
each, or the same entry again for a nested coupler, whose timestep is its
own. It is in the sidecar, in the `run_hash`, and in the netCDF attributes
as the JSON string `jem_prov_coupler`. `run_chunked` refuses a carry that is
not on its coupler's clock, or resets it (`initial_condition`), so the
coupler's clock is the one the run keeps, on a resume too.

An input file is recorded by the code that reads it, when the model is
built, and not by the runner that passed its path along. A slab component's
climatologies and static fields (`load_monthly_climatology`,
`load_static_field`), a SCRIP grid (`SlabGrid.from_scrip`) and the land
fraction laid over it, a regridding weight file (`ESMFRegridder`), the wind
stress rotation angles (`read_rotation_angles`) and the grid, mask,
bathymetry, initial state and climatology a Veros setup is built from are
all in the record, whether a configuration named them or a script built the
components in Python. Without `JEM_HASH_INPUTS=1` an input is identified by
its size and modification time, which is what goes into the `run_hash`. A
file is recorded once it has been read and accepted: one that was only
searched for a variable, or that a loader refused, is not an input.
jax-gcm records the atmosphere's own files the same way.

`jem.provenance.start_run(cfg)` is what begins a record and the only call
that empties one; `jem.runners.run` makes it before it builds the model. A
run built in Python needs no such call: `run_chunked` opens the record itself
(`jem.provenance.ensure_started`) and keeps everything recorded before it,
so a warm start named with `initial_condition` is in the sidecars and in the
`run_hash` either way. Such a record has no composed config. The record is
per process, so a script that makes several runs calls
`jem.provenance.start_run()` before it builds each model, or a later run's
record carries the earlier run's inputs and creation time.

Without a composed config, the record of a run built in Python holds its
code, its input files, its coupler's clock, workflow and component classes,
and the parameters in its carry, and nothing else the script chose. A grid
built from coordinates, the settings of a Veros setup, any other constructor
argument that is neither a carried parameter nor a file, what an exchanger
written in the script does, and the arguments of `run_chunked` itself (the
run length, the chunk, how the output is reduced) are not recorded, so two
such runs that differ only in one of those share a `run_hash`. A script that
wants its choices on record passes them as a config,
`jem.provenance.start_run(OmegaConf.create({...}))`, before it builds the
model; that config is stored in the sidecars and is part of the `run_hash`.
A named configuration run through `jem.main` records all of them in its
composed config.

One gap remains for a run built in Python with a JCM atmosphere:
`jcm.provenance.collect()` still empties jax-gcm's own registries the first
time it is called without a `start_run()`, so what the atmosphere recorded
while it was built (the `dated_input_persistence` fact, for one) is missing
from the sidecars. Calling `jem.provenance.start_run()` before building the
model avoids it, since that starts jax-gcm's record too
([jax-gcm#1236](https://github.com/climate-analytics-lab/jax-gcm/issues/1236)).

`subsample=n` keeps every *n*-th coupling step of the **run**, counting from
its start rather than from the chunk in hand, so an uninterrupted run, the
same run in different-length chunks, and a run resumed from a checkpoint
all write exactly the same records. A component the workflow runs `n`
times per coupled step, or a nested coupler's inner steps, contributes `n`
records per step and they are kept or dropped together, so components
recording at different rates stay on one cadence. A chunk that contains no
step on the stride gets **no file**, rather than an empty one or a record
the run's cadence does not call for.

`output_averages=True` replaces each chunk's records with their time mean,
labelled at the chunk's midpoint and carrying the CF `cell_methods = "time:
mean"`, with any `time_bounds` variable (JCM's output carries one; the other
components do not) replaced by the chunk's own outer bounds rather than
averaged as data — because the coupler's own output interval, absent this
flag, is one record per coupling step, so this is literally jcm's own
meaning of "averaged output" applied at the chunk granularity. The bins are
the chunks: a 30-day chunk gives 30-day-*window* means, whose boundaries
drift against the calendar months, not calendar monthly means — those come
from `jem.accumulate.monthly_mean` (below). In a coupled run the atmosphere's
per-step records are *already* step means
(`JCMComponent` integrates with `output_averages=True`), so averaging a
chunk of them is the chunk mean exactly, with no double counting.

**In-scan reductions.** Writing every step out and reducing on the host
means holding a chunk's diagnostics — for an atmosphere, the largest array
in the run — until the chunk ends. `generate_trajectory_function(iterations,
accumulate=(init, update))` avoids that: `update(accumulator, diagnostics,
time)` runs inside the `lax.scan` body and the scan returns nothing per
step, so the call becomes `(carry, accumulator=None) -> (carry,
accumulator)` and a chunked run threads the accumulator from one call to
the next with no per-step diagnostics ever materialising:

```python
from jem.accumulate import monthly_mean

monthly = monthly_mean(coupler)                       # 12 bins: a climatology
trajectory = coupler.generate_trajectory_function(365, accumulate=monthly)
carry, accumulator = trajectory(coupler.initialize())
means = monthly.finalize(accumulator)        # (12, …) per variable
```

`run_chunked(..., accumulate=monthly, health_check=None)` does the same
across chunks. An accumulated run writes **no files** (`output_averages` /
`subsample` do nothing and warn if set — there is nothing for
`chunk_datasets` to label), and cannot be given a `health_check` at all: the
combination is a `ValueError`, since a long accumulated run of an
atmosphere is exactly the run that most needs the gate, so losing it has to
be something the caller asked for. The **accumulator is not
checkpointed** — the checkpoint is the model's restart state, and mixing an
analysis product into it would make the format depend on which reduction a
run chose — so a resumed run starts a fresh accumulator covering only what
it integrates from that point (and warns when it does); a mean across a
restart boundary is built by finalizing each call's accumulator and
combining them, or by running the span in one call.

`monthly_mean(coupler)` bins into the twelve calendar months (a run longer
than a year composites its Januaries into bin 0);
`monthly_mean(coupler, total_time=...)` (or `end_time=...`, or `n_months=`)
instead gives one bin per calendar month the run passes through, sized by
counting the distinct Gregorian months the run's records touch — a run
length is the form to prefer, since a hand-counted `n_months` can under-size
the accumulator by one and silently wrap a run's last partial year into its
first. Each record is binned by its own interval **midpoint**
(`jcm.date.gregorian_ymd_from_days`), the same instant `TimeAxis.datetimes()`
labels it with, so `monthly.finalize(...)` and
`to_xarray(...).groupby("time.month").mean()` of the same run agree exactly.
`windowed_mean(coupler, window, n_windows=...)` is the same mechanism with a
calendar-agnostic binning rule instead: fixed-length windows measured in
whole coupling steps from the run's own start (a sub-seasonal forecast's
5-day or 7-day means), with `window` optionally a *sequence* of lengths the
accumulator cycles through (daily leads for a forecast's first week, then
pentads). Both wrap at the accumulator's size for a run that outlasts it.

The accumulator is an ordinary pytree in the scan carry, so a binned mean is
differentiable exactly like the trajectory it reduces — a calibration
against a monthly target varies a carried process parameter (see *Parameters*
in {doc}`carry_and_clock`) and differentiates through the reduction:

```python
monthly = monthly_mean(coupled)
trajectory = coupled.generate_trajectory_function(365, accumulate=monthly)
JULY = 6              # finalize()'s leading axis is January first

def loss(relaxation_time, target_july_sst):
    params = ocn.params.replace(relaxation_time=relaxation_time)
    _, accumulator = trajectory(coupled.initialize({"ocn": params}))
    july = monthly.finalize(accumulator)["ocn"]["state"].sea_surface_temperature[JULY]
    return jnp.mean((july - target_july_sst) ** 2)

gradient = jax.grad(loss)(relaxation_time, target_july_sst)
```

`tests/unit/test_accumulate.py` runs exactly this snippet — the gradient of
an accumulated July mean equals the gradient of the same quantity computed
from the stacked diagnostics, and one descent step reduces the loss — so it
cannot rot silently. For a long calibration, `remat=True` on the trajectory
trades recomputation for the memory the backward pass would otherwise need.
