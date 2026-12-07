"""The chunked run loop: the one driver a coupled model is run through.

A :class:`~jem.base.coupler.Coupler` produces *functions*, not runs. Turning
one into a run means deciding how far to integrate, how often to stop to write
output and a checkpoint, and what to do when the state has gone bad -- and
every example, notebook and experiment driver would otherwise decide it again,
slightly differently. :func:`run_chunked` is that loop,
written once:

    integrate a chunk -> label it -> write its (reduced) output ->
    check the state is still healthy -> checkpoint -> repeat

or, given an ``accumulate`` reduction, the same loop with the middle two steps
replaced by folding the chunk into an accumulator that crosses the chunk
boundaries -- see :func:`run_chunked`'s Notes for what an accumulated run
gives up in exchange (files, the health gate, and a checkpointed reduction).

**What a run starts from.** A resume (the run's own checkpoint) restores every
leaf, so it is bit-identical to the uninterrupted run, and logs one WARNING if
the configured parameters or prescribed forcing differ from the checkpoint's.
An ``initial_condition`` is a spun-up *state* that starts a new run, so
the parameters and prescribed forcing come from the configured model and the
rest from the checkpoint (``_adopt_configuration``).

**Every default a run has lives here**, on :func:`run_chunked`'s signature.
``jem/config/coupled_run/*.yaml`` names the same keys and :mod:`jem.runners`
passes them through, so a default can only be changed in one place.

Chunking rules
--------------
A run's length is exactly one of ``total_time``, a fixed duration -- a
``jcm.date.parse_duration_seconds`` string (``"30 days"``, ``"6 hours"``) or a
plain number of days -- and ``end_time``, an absolute ISO date/datetime, whose
length is ``end_time - coupler.start_date`` in whole seconds
(:func:`run_length_seconds`). ``end_time`` is how a run is given a calendar
target: a year is not a fixed number of seconds, so ``parse_duration_seconds``
refuses "10 years".

``chunk`` is a fixed duration in the same forms, and it and the run length
must both be whole multiples of the coupling timestep, because a coupled step
is the smallest thing this loop can integrate. The run length need not be a
whole multiple of ``chunk``: :func:`jem.checkpoint.remaining_batches` makes
the last batch short, at the cost of one extra compiled trajectory. A
calendar ``end_time`` rarely divides into chunks ("2001-01-01" to
"2011-01-01" is 3652 days). All of this is checked before anything is built
or compiled -- as is ``subsample``, which is otherwise not read until the
first chunk has already been integrated. ``chunk`` is then free to be chosen
for memory and restart granularity alone: neither what the files hold nor
when the checkpoints fall depends on it, because ``subsample`` counts coupled
steps from the start of the **run** (:mod:`jem.output`) and so does
``checkpoint_interval``.

**The chunks sit on a grid** of multiples of ``chunk`` counted from step 0 of
the run -- the grid ``checkpoint_interval`` and ``subsample`` are counted on
too. A run that starts off it -- a checkpoint written under another ``chunk``,
or at the end of an earlier run whose last chunk was short (a run extended to a
later ``end_time``) -- integrates a **short first chunk**, just long enough to
land on the next multiple of ``chunk``, so that every later chunk boundary is a
grid line: a checkpoint due at a multiple of the interval is not stepped over,
and the output files after the first line up with the ones an uninterrupted run
writes. (The first file is named after the step the run resumed at, like every
other.) ``chunk_index`` is the grid chunk a batch lies in, so the short first
piece of a chunk the earlier run stopped inside carries that chunk's index.

The trajectory is compiled once per batch length: once for ``chunk``, and once
more for each of the short first and short last batches a run has (they share
one compilation when they happen to be the same length).

Resuming
--------
``checkpoint_path`` is a **single directory**, rewritten after every chunk,
not a directory of dated checkpoints. That is what makes resuming a run the
same command as starting it: point at the path and the run either starts from
scratch (nothing there) or continues from where it stopped. The cost is that
only the newest state survives; a run that wants a history of restart points
keeps its own directory of them and passes each one in turn.

**Checkpointing is on by default**, because a run long enough to be worth
chunking is a run worth being able to restart, and a default of ``None`` made
losing a week of compute the consequence of forgetting one argument. A
*relative* ``checkpoint_path`` -- including the default ``"checkpoint"`` -- is
resolved against ``output_dir`` rather than against the working directory, so
each run gets its own restart directory (Hydra makes a fresh output directory
per run) and two runs launched from one shell cannot overwrite each other's.
Resuming is then pointing a second run at the first's output directory, which
is the same action that would otherwise overwrite its files -- so it is never
accidental, and the provenance line below says which happened. An absolute
path is used as given, for a run that checkpoints to scratch while writing
output elsewhere; ``None`` disables checkpointing entirely.

``checkpoint_interval`` spaces those saves out, for a run whose chunks are
short for one of the *other* reasons a chunk exists -- a health check every few
days, an output file per day -- and which does not want its restart state
rewritten that often. It is counted in coupled steps from the **start of the
run** rather than from the start of the call, so a resumed run checkpoints at
the same points an uninterrupted one does, and it must be a whole number of
chunks, because a chunk boundary is the only place this loop stops. It need not
divide the run length, since the last chunk is saved regardless, but the run
warns when it does not, because the last gap between saves is then shorter than
the interval. Two things survive it: the last chunk of a completed run is
always checkpointed, so a finished run leaves its final restart state; and a
run the health gate stops writes the last chunk that *passed* on the way out,
so bailing still leaves the restart point at the last healthy state. What it
gives up is a run that is **killed** -- a queue timeout, a node failure --
which falls back to the last interval boundary instead of the last chunk. The
chunks after it are then re-integrated on the resume and their output files
rewritten, which is safe because each file is named after the coupled step its
chunk starts at: the second pass writes the same names from the same starting
state.

That holds only while the resumed run keeps the earlier one's ``chunk``, which
nothing makes it do -- the chunk belongs to the run, not to the checkpoint. A
resume under a different chunk starts its files at different steps, so it would
write *beside* the killed run's leftovers rather than over them and leave the
directory holding two passes' records for overlapping simulated time. So a
resumed run checks, before anything is compiled, that every output file at or
after the step it restored is one this call really writes over
(:func:`_check_resumed_output_is_rewritable`): it starts where one of *this*
run's chunks does (the step it restored, or a multiple of ``chunk``) **and**
before the step this run stops at. Those it
rewrites -- or, for a chunk it keeps no record of (a ``subsample`` stride that
lands on none of that chunk's steps), removes, since this pass's output for
that name is nothing and leaving the earlier pass's file there would leave a
record this pass writes elsewhere standing twice. It says at INFO how many.
Anything else -- a file off the chunk grid, which would overlap this run's
output, or one at or past the end of this run, which nothing it writes reaches
-- it **refuses** with a ``ValueError`` naming the files, grouped by which of
the two they are, and the ways out:
resume with the chunk they were written under (and, for those past the end,
a run length that reaches them), remove them, or write into another
``output_dir``. Deleting them instead would be a driver destroying a
killed run's output on its own initiative, which is not its decision to take.

Because there is only ever one checkpoint, the health gate runs *before* it
is written and a chunk the gate rejects is not checkpointed at all: saving it
would overwrite the last healthy restart point with a broken state, and a
resume would then start from the broken one with nothing left to go back to.
A rejected run therefore resumes by repeating the chunk that failed, from the
last chunk that passed.

The overwrite is safe because :mod:`jem.checkpoint` publishes the carry file
-- which holds the coupled step counter -- last, after removing the previous
one: a save interrupted half way through leaves a directory with no carry
file, which this loop refuses to resume from (it warns and starts from
``initial_carry`` instead) rather than resuming from a mixture of two steps.

Where the starting state came from
----------------------------------
Because resuming a run is the *same command* as starting one, nothing in the
command distinguishes the two, and a run that was meant to resume and quietly
cold-started repeats simulated time that has already been paid for. So
:func:`run_chunked` states the provenance of the carry it is about to
integrate, at INFO, in exactly one line, before anything is compiled --
``coupler.initialize()``, the ``initial_carry`` argument, the
``initial_condition`` directory, or the run's own checkpoint, always with the
coupled step. A ``checkpoint_path`` that holds no
complete checkpoint says so on the line before, naming the failure and what
the run does instead -- for a run with no ``initial_carry``, in as many words,
that every component starts from its initial state rather than from a restart.
A checkpoint directory with no carry file in it is a WARNING, because no save
leaves one (:mod:`jem.checkpoint` swaps a whole new checkpoint in, so an
interrupted save leaves the old one) and the run is about to start over; a
path with nothing at it is INFO, because with
checkpointing on by default that is what every first run sees, and a warning
nobody can avoid is a warning nobody reads. Both name the path, so a mistyped
one is visible in the line the run always prints. :meth:`jem.base.coupler.Coupler.load_carry` completes the picture
by naming each component's own source -- the shared carry file or its own
``load_carry`` -- so no part of a resumed model's carry is unaccounted for.

Reusing a spun-up state as the initial condition of a run with a **different
start date** is supported, but explicitly. Such a carry's clock is not this
coupler's, and integrating it as it stands would label, name and checkpoint it
on the wrong dates, so ``initial_carry`` is refused -- with a message naming the
way in -- unless its clock is this coupler's
(:meth:`~jem.base.coupler.Coupler.require_consistent_clock`, the check
:meth:`~jem.base.coupler.Coupler.load_carry` applies to a checkpoint, so the two
ways in cannot disagree about what a consistent clock is).
There are two ways in, one per interface:

- Python: :meth:`~jem.base.coupler.Coupler.restart_clock` puts the coupled
  clock, and every component's own, back at this coupler's start date, and its
  result is passed as ``initial_carry``.
- A checkpoint directory, from Python or the command line: ``initial_condition``
  (``coupled_run.initial_condition=<directory>``) loads it with the clock check
  off, resets its clock exactly as ``restart_clock`` does, and starts from it.
  A directory is the form a spun-up state takes on disk, and it is the only
  form a command line can name.

``checkpoint_path`` and ``initial_condition`` may both be set, and that is
what lets one command serve a whole experiment: a **complete checkpoint at**
``checkpoint_path`` **wins**, and ``initial_condition`` is used only when there
is none. The first launch therefore starts from the spun-up state; the
experiment's own checkpoint then exists, so the same command resumes the
experiment rather than restarting it from the spun-up state and repeating
simulated time already paid for. The provenance line says which happened, and
which argument went unused.

``CoupledCarry.step`` restored from the checkpoint is the only source of truth
for how far the run has got. Nothing is derived from the chunk index or from a
file name -- and, for the same reason, each chunk's output files are named
after the coupled **step** they start at rather than after a chunk index: the
chunk length belongs to the run, not to the checkpoint, so two runs of the same
simulation with different chunks number their chunks differently while agreeing
exactly on the step. The chunk index survives as what it is, a counter for the
health check and the log line.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import numpy as np
import xarray as xr

from jem import provenance as _provenance
from jem.base.component import CoupledCarry, SupportsXarray
from jem.checkpoint import (
    CARRY_FILENAME,
    recover_interrupted_save,
    remaining_batches,
)
from jem.output import (
    check_subsample,
    chunk_datasets,
    output_file_step,
    postprocess_datasets,
    write_chunk,
)

if TYPE_CHECKING:  # pragma: no cover - only the type checker needs these
    from jem.base.coupler import Accumulator, Coupler

logger = logging.getLogger(__name__)

SECONDS_PER_DAY = 86400.0

#: Where a run checkpoints when ``checkpoint_path`` is left at its default.
#: Relative, so it lands inside ``output_dir`` -- see
#: :func:`_checkpoint_directory`.
DEFAULT_CHECKPOINT_PATH = "checkpoint"

#: The component name :func:`default_health_check` looks for. It is
#: :class:`~jem.components.jcm.component.JCMComponent`'s own ``name``, and the
#: name the default exchange table wires the atmosphere under.
ATMOSPHERE_NAME = "atm"

#: The signature of a health check, ``(datasets, chunk_index, elapsed_days) ->
#: (ok, report)``, where ``datasets`` is the chunk's
#: **unreduced** output -- every record it integrated, whatever
#: ``output_averages`` and ``subsample`` do to the files. ``ok`` False stops
#: the run when ``bail_on_unhealthy``; ``report`` is kept in
#: :attr:`RunResult.reports` whatever it says.
HealthCheck = Callable[[dict[str, xr.Dataset], int, float], tuple[bool, dict]]

#: The ``report["skipped"]`` value :func:`default_health_check` returns when
#: the chunk has no component named :data:`ATMOSPHERE_NAME`. :func:`run_chunked`
#: recognises a gate that ran and judged nothing by it.
_NOTHING_TO_CHECK = "no atmosphere"


@dataclasses.dataclass(frozen=True)
class RunResult:
    """What a chunked run produced, and whether it finished.

    Attributes
    ----------
    final_carry : jem.base.component.CoupledCarry
        The carry the last completed chunk returned. Hand it back as
        ``initial_carry`` to continue the run in the same process.
    steps_completed : int
        ``int(final_carry.step)``: coupled steps completed since the run's
        start date, **including** any restored from a checkpoint. It is the
        run's position on the clock, not the number of steps this call
        integrated.
    completed : bool
        False if the health gate stopped the run before its end. A run that
        had nothing left to do (a checkpoint already at the end)
        is completed with no chunks run.
    reports : list of dict
        One report per chunk, in order, exactly as the health check returned
        it. Empty when ``health_check`` is None.
    paths : list of pathlib.Path
        Every output file written, in the order they were written. Empty for
        an accumulated run, which writes none. It is one file per component
        per chunk except where a chunk had nothing to write: with
        ``subsample`` set, a chunk containing no coupled step on the stride
        is skipped rather than written as an empty file (see
        :func:`jem.output.write_chunk`), so ``paths`` is then shorter.
    accumulator : pytree or None
        What the run's ``accumulate`` reduction folded every coupled step
        into, threaded across the chunks; ``None`` when the run was not given
        one. Pass it to that reduction's ``finalize`` for the means. It is
        **not** checkpointed, so it holds only what *this* call integrated --
        see :func:`run_chunked`.

    """

    final_carry: CoupledCarry
    steps_completed: int
    completed: bool
    reports: list[dict]
    paths: list[Path]
    accumulator: Any = None


def default_health_check(
    datasets: Mapping[str, xr.Dataset], chunk_index: int, elapsed_days: float
) -> tuple[bool, dict]:
    """Run jax-gcm's blow-up diagnostics on the atmosphere's chunk of output.

    ``jcm.diagnostics.check_health`` inspects the last record of a dataset for
    the signatures of an atmosphere that has gone unstable (NaNs, temperatures
    and humidities outside anything physical). It is the atmosphere's own
    gate, applied to the atmosphere's own output, so a coupled run stops on
    the same evidence an uncoupled one does.

    Because it judges the chunk by its **last record and its extremes**, it
    must be given the chunk unreduced -- which is what
    :func:`run_chunked` passes it. A chunk mean skips NaNs and averages an
    extreme away, and a ``subsample`` stride need not keep the last record at
    all, so the same atmosphere blowing up in the last hours of a chunk would
    read as healthy in the reduced output that was written.

    The finest thing it can see is therefore one **coupling step**, not one
    model timestep: :class:`~jem.components.jcm.component.JCMComponent`
    integrates each coupling step with JCM's own ``output_averages``, so the
    records being stacked are already step means. A NaN still propagates
    through that mean, so a blow-up is caught; a finite excursion that is over
    within a coupling step is averaged with the rest of the step and can be
    missed. Coupling more often is what makes the gate look more closely.

    A coupled model with no component named :data:`ATMOSPHERE_NAME` -- a
    slab-only test, a spring, an ocean-only configuration, or an atmosphere
    registered under another name -- has nothing this can look at, so it is
    reported as skipped (``report["skipped"]``) and the run continues. That is
    a deliberate "no opinion", not a pass: a gate for the surface components
    would have to know each one's physical ranges, which is the components'
    business and is tracked separately. :func:`run_chunked` says once per run,
    at WARNING, that the gate found nothing to check, so a model whose
    atmosphere has another name is told its run is ungated rather than reading
    a gate that was never on as one that passed; ``health_check=`` is how it
    supplies a gate that knows its name.

    Parameters
    ----------
    datasets : Mapping[str, xarray.Dataset]
        The chunk's full, unreduced output, keyed by component name.
    chunk_index : int
        Which chunk this is, from zero; passed through to the report.
    elapsed_days : float
        Simulated days at the end of the chunk; passed through to the report.

    Returns
    -------
    tuple
        ``(ok, report)``.

    """
    if ATMOSPHERE_NAME not in datasets:
        return True, {
            "chunk": chunk_index,
            "elapsed_days": elapsed_days,
            "skipped": _NOTHING_TO_CHECK,
        }
    # Imported here rather than at module scope so that `import jem` does not
    # pull in jax-gcm (and with it dinosaur and the whole atmosphere) for the
    # sake of a function a slab-only run never calls.
    from jcm.diagnostics import check_health

    ok, report = check_health(datasets[ATMOSPHERE_NAME], chunk_index, elapsed_days)
    return bool(ok), dict(report)


def run_chunked(
    coupler: "Coupler",
    *,
    total_time: str | float | None = None,
    end_time: str | None = None,
    chunk: str | float = "30 days",
    initial_carry: CoupledCarry | None = None,
    initial_condition: Path | str | None = None,
    output_dir: Path | str = "outputs",
    output_averages: bool = False,
    subsample: int = 1,
    health_check: HealthCheck | None = default_health_check,
    bail_on_unhealthy: bool = True,
    checkpoint_path: Path | str | None = DEFAULT_CHECKPOINT_PATH,
    checkpoint_interval: str | float | None = None,
    accumulate: "Accumulator | None" = None,
) -> RunResult:
    """Integrate ``coupler`` for ``total_time`` or to ``end_time``, a chunk at a time.

    Parameters
    ----------
    coupler : jem.base.coupler.Coupler
        The coupled model. Its workflow, exchangers and clock are the run's;
        there is no second place to configure them.
    total_time : str or float, optional
        How far to integrate, as a ``jcm.date.parse_duration_seconds``
        string (``"90 days"``, ``"6 hours"``) or a number of days. Must be a
        whole multiple of the coupling timestep. Exactly one of ``total_time``
        and ``end_time`` must be given.
    end_time : str, optional
        How far to integrate, as an absolute ISO date/datetime
        (``"2011-01-01"``, ``"2011-01-01T06:00"``): the run length is
        ``end_time - coupler.start_date``, which must be a positive whole
        multiple of the coupling timestep. For a calendar target, which
        ``total_time`` cannot express.
    chunk : str or float
        Simulated time integrated between output files, checkpoints and
        health checks, in the same forms. Must be a whole multiple of the
        coupling timestep.
    initial_carry : jem.base.component.CoupledCarry, optional
        Where to start. Defaults to ``coupler.initialize()``. A complete
        checkpoint found at ``checkpoint_path`` takes precedence over it, and
        the run says so. Its clock must be this coupler's
        (:meth:`~jem.base.coupler.Coupler.require_consistent_clock`): to use
        a state from a run with another start date as this run's initial
        condition, pass it through
        :meth:`~jem.base.coupler.Coupler.restart_clock` first, which puts the
        coupled clock and every component's own clock at this coupler's
        ``start_date``. Mutually exclusive with ``initial_condition``.
    initial_condition : path-like, optional
        A checkpoint directory -- one written by
        :meth:`~jem.base.coupler.Coupler.save_carry`, or another run's
        ``checkpoint_path`` -- to use as the run's initial condition, whatever
        clock it was written under. It is loaded with the clock check off and
        passed through :meth:`~jem.base.coupler.Coupler.restart_clock`, so the
        run starts at this coupler's ``start_date`` and coupled step 0 with
        the checkpoint's physical state; it is what ``initial_carry`` is for a
        state that is on disk, and what
        ``coupled_run.initial_condition=<directory>`` sets from the command
        line. Like ``initial_carry`` it is used only when no complete
        checkpoint is found at ``checkpoint_path``, so the run's own
        checkpoint, once written, is what a repeated command resumes. **The
        checkpoint supplies the state, not the configuration:** every
        component's ``params`` and its prescribed ``forcing`` (the fields no
        exchanger writes) are the configured model's, and the log names the
        leaves whose value differs from the checkpoint's. A resume from the
        run's own checkpoint, in contrast, restores them from the checkpoint
        and warns when they differ from the configured ones. See
        :func:`_adopt_configuration`. A relative path is resolved against the working directory (it names
        something that already exists, unlike ``checkpoint_path``, which names
        where this run writes). Mutually exclusive with ``initial_carry``.
    output_dir : path-like
        Directory the chunk files are written into, created if absent.
    output_averages : bool
        Write each chunk's time mean instead of its individual records; see
        :mod:`jem.output` for what the averaging interval is. This reduces
        the *files* only; ``health_check`` still sees the whole chunk.
    subsample : int
        Keep every ``subsample``-th coupled step in the output -- again, in
        the files only. The stride counts coupled steps from the **start of
        the run** (the step a record covers, not its position in its chunk),
        so a chunked run and a resumed one keep exactly the records an
        uninterrupted run keeps, and the first step of the run is always
        kept. A component that records ``n`` times per coupled step keeps all
        ``n`` records of a kept step and none of a dropped one: the stride is
        in coupled steps, not in records. A chunk that contains no coupled
        step on the stride -- which a ``subsample`` longer than ``chunk`` can
        give, and so can a short first or last batch -- writes **no file**
        rather than an empty one, and removes an earlier pass's file at that
        name if one is there.
        ``paths`` is then one file per component per chunk except for the
        chunks that kept nothing.
    health_check : callable, optional
        ``(datasets, chunk_index, elapsed_days) -> (ok, report)``, run after
        each chunk has been written and **before** it is checkpointed.
        ``datasets`` is the
        chunk **as it was integrated** -- every record, unreduced -- and not
        the thinned or averaged form written to disk, so that a gate judging
        a chunk by its last record or its extremes sees them however the run
        is configured to write output. ``None`` disables the gate entirely,
        and no reports are collected.
    bail_on_unhealthy : bool
        Stop at the first chunk the health check rejects, returning a result
        with ``completed=False``. That chunk's output is kept but it is not
        checkpointed, so the restart point stays at the last chunk that
        passed. False logs the failure, checkpoints and carries on -- which
        is what a run studying the instability itself wants.
    checkpoint_path : path-like or None
        Directory holding the run's restart state, ``"checkpoint"`` by
        default -- **checkpointing is on**. The coupled carry is written
        there after every chunk the health gate accepts, and a run started
        with a complete checkpoint already there resumes from it. ``None``
        disables checkpointing entirely.

        A **relative** path is resolved against ``output_dir``, not against
        the working directory: each run's output directory is its own (Hydra
        makes a fresh one per run), so the default gives every run its own
        restart directory, and pointing a second run at the same
        ``output_dir`` is what resumes it -- the one action that resumes a run
        is the one that would otherwise overwrite its output. An **absolute**
        path is used exactly as given, which is how a run checkpoints to
        scratch while writing output somewhere else, and how a queue script
        makes its resubmit command identical to its submit command.

        Two consequences of the default worth knowing. ``output_dir``
        defaults to a *fixed* ``"outputs"`` for a plain Python caller, so
        calling this function twice from the same working directory **resumes
        the first call** rather than repeating it -- and a second call that
        asks for no more time than the first has nothing to integrate, which
        it warns about. And a run launched through Hydra gets a new output
        directory each time, so resuming one from the command line means
        naming the earlier run's ``output_dir``, or giving an absolute
        ``checkpoint_path``.
    checkpoint_interval : str or float, optional
        How often that checkpoint is written, in the same duration forms as
        ``chunk``. ``None``, the default, writes one after **every** chunk the
        health gate accepts. A value must be a whole multiple of ``chunk`` --
        a chunk boundary is the only place this loop stops, so an interval
        between two of them could only round to one of them -- and is counted
        in coupled steps from the **start of the run**, not from the start of
        this call, so a resumed run checkpoints at the same points an
        uninterrupted one does. It is what a run whose chunks are short for
        another reason (a health check every few days, an output file per day)
        uses to stop rewriting its restart state that often. Giving it with
        ``checkpoint_path=None`` is a ``ValueError`` rather than a setting
        silently ignored.

        The run length need *not* be a whole number of intervals -- that
        costs nothing, since the last chunk of a completed run is checkpointed
        anyway -- but the run warns when it is not, naming both durations,
        because the final gap between saves is then shorter than the interval
        asked for.

        Two guarantees survive the interval. The last chunk of a completed run
        is always checkpointed, whatever the interval, so a finished run leaves
        its final restart state. And if the health gate stops the run
        (``bail_on_unhealthy``) while the last accepted chunk is still unsaved,
        that chunk is checkpointed before this returns -- so bailing still
        leaves the restart point at the last healthy state, exactly as it does
        without an interval.

        What the interval does cost is a run that is *killed* rather than
        stopped -- a queue timeout, a node failure -- which resumes from the
        last interval boundary instead of the last chunk. The chunks after it
        are re-integrated and their output files **rewritten**:
        :func:`jem.output.write_chunk` warns as it overwrites each one, and
        this function says at INFO, before it starts, how many existing files
        the resume will write again. The rewrite lands on the same names only
        while the resumed run keeps the same ``chunk`` *and* runs at least as
        far as the killed one got; a resume that changes the chunk writes
        files starting at different steps, which would leave the killed run's
        beside the new ones holding records for the same simulated time, and
        one that stops earlier leaves that run's later files beyond its own
        end. Either is **refused** (``ValueError``, before anything is
        compiled), naming the files that would be left behind, which of the
        two they are, and the ways out. Files *earlier* than the restart point
        are the run's history and are never in question.
    accumulate : pair of callables, optional
        An **in-scan reduction** of the per-step diagnostics --
        :func:`jem.accumulate.monthly_mean` or
        :func:`jem.accumulate.windowed_mean`, or any ``(init, update)`` pair
        :meth:`~jem.base.coupler.Coupler.generate_trajectory_function` takes.
        Each chunk's trajectory is built with it and the accumulator is
        threaded from chunk to chunk, so the memory a run needs stops growing
        with ``chunk``: the reduction *is* the output. See the Notes for what
        that costs.

    Returns
    -------
    RunResult
        With ``accumulator`` set when ``accumulate`` was given, and
        ``paths`` empty.

    Raises
    ------
    ValueError
        If ``chunk``, ``checkpoint_interval`` or the run length is not a
        whole number of coupling steps, if not exactly one of ``total_time``
        and ``end_time`` is given, if ``end_time`` is not after the start
        date, ``checkpoint_interval`` is not a whole number of chunks or was given
        without a ``checkpoint_path``, or ``subsample`` is not a positive
        integer, or if ``accumulate`` is given with a ``health_check``, or if
        ``initial_carry`` is at a time this coupler's start date and timestep
        do not put its step at (its message names both ways in: ``restart_clock``
        and ``initial_condition``), if both ``initial_carry`` and
        ``initial_condition`` are given, or if ``initial_condition`` is used
        and holds no complete checkpoint. All of them are checked before
        anything is compiled or integrated. Also if
        the run resumes from a checkpoint and ``output_dir`` already holds
        output at or after the restored step that this run will not write
        again -- an earlier pass's files, off this run's chunk grid or past
        the step it stops at, which would otherwise be left overlapping the
        output this run is about to write or stranded beyond its end.

    Notes
    -----
    Each chunk's output files are named after the coupled step the chunk
    starts at (``<component>-<first step>.nc``), which is unique however the
    run is chunked -- so a run resumed with a different ``chunk`` writes new
    files rather than over the ones it already wrote. That is also why such a
    resume is refused when the directory already holds output at or after the
    restart point that this run will not write again -- off its chunk grid, so
    the two passes' files would overlap in simulated time, or past the step it
    stops at. See :mod:`jem.output`.

    **An accumulated run has no per-step diagnostics**, by construction: the
    scan returns the accumulator instead of stacking every step, which is the
    whole reason to use one. Three consequences, none of them hidden:

    - **No files are written.** ``chunk_datasets`` has nothing to label, so
      ``paths`` is empty and ``output_averages`` and ``subsample`` -- which
      reduce the files -- do nothing. The reduction is the output: take
      ``RunResult.accumulator`` to the reduction's own ``finalize``.
    - **The health gate cannot run**, so ``accumulate`` with a
      ``health_check`` is a ``ValueError`` rather than a gate quietly skipped.
      That is the safer of the two: the gate defaults to *on*, an atmosphere
      is exactly what a long accumulated run is for, and a warning in a log
      file is a poor way to find out weeks later that nothing was watching for
      a blow-up. Passing ``health_check=None`` makes giving up the gate a
      decision the caller took.
    - **The accumulator is not checkpointed**, and a resumed run therefore
      starts a fresh one and accumulates only what it integrates. The
      checkpoint is the *model's restart state*; the accumulator is an
      analysis product. Putting one in the other would make the checkpoint
      format depend on which reduction the run happened to choose -- a
      checkpoint only loadable by a run asking for the same means -- and would
      make a restart able to corrupt an analysis. A run that needs a mean
      across a restart boundary finalizes each call's accumulator and combines
      them, or runs the whole span in one call.

    """
    # Every argument that can be wrong on its own is checked here, before a
    # trajectory is compiled or a step integrated: `subsample` is not read
    # until the first chunk has already been written, and finding out then
    # that it was 0 would have cost a chunk of an atmosphere.
    check_subsample(subsample)
    if initial_carry is not None and initial_condition is not None:
        raise ValueError(
            "initial_carry and initial_condition both name where the run "
            "starts; give one. initial_carry is a carry already in memory, "
            "initial_condition a checkpoint directory."
        )
    steps_per_chunk = _whole_steps(chunk, coupler, "chunk")
    run_length = (
        f"total_time={total_time!r}" if end_time is None else f"end_time={end_time!r}"
    )
    total_steps = _steps(
        run_length_seconds(coupler, total_time, end_time), coupler, run_length
    )
    steps_per_checkpoint = _checkpoint_steps(
        checkpoint_interval, checkpoint_path, chunk, steps_per_chunk, coupler,
    )
    if accumulate is not None and health_check is not None:
        raise ValueError(
            "accumulate= reduces the per-step diagnostics inside the scan, so "
            "there are no per-step datasets for a health check to look at. "
            "Pass health_check=None to say that this run goes without the "
            "gate. It is refused rather than skipped because the gate is on "
            "by default and a long accumulated run of an atmosphere is "
            "exactly the run that needs it -- finding out from a log line, "
            "weeks later, that nothing was watching for a blow-up is not a "
            "trade anyone would make on purpose."
        )

    output_dir = Path(output_dir)
    checkpoint_dir = _checkpoint_directory(checkpoint_path, output_dir)

    # Open the provenance record here if nothing has (a run built in Python
    # calls no `start_run`), so that `created` is when the run began and not
    # when its first chunk was written.
    _provenance.ensure_started()
    # The coupler's clock and workflow are the run's, and for a run built in
    # Python the coupler is the only thing that states them. They are read
    # from the object and not from the carry because a carry on any other
    # clock is refused below (`require_consistent_clock`) or put on this one
    # (`restart_clock`), so the coupler's clock is the one the run keeps.
    _provenance.record_coupler(_coupler_record(coupler))
    if initial_condition is not None:
        # Hash the warm-start checkpoint BEFORE choosing between fresh start
        # and resume, so a resumed process after preemption records the same
        # donor digest and produces the same run_hash as its pre-preemption
        # chunks (matching jax-gcm#1112).
        _provenance.record_input(
            str(initial_condition),
            Path(initial_condition).resolve(),
            force_hash=True,
        )

    carry, provenance, resumed = _starting_carry(
        coupler, initial_carry, initial_condition, checkpoint_dir
    )
    # One line, always, whatever the run does next: a modeller reading a log
    # has to be able to see at a glance whether the state being integrated is
    # a restart or a cold start, and which. It is the first thing the run
    # says, before anything is compiled.
    logger.info("%s", provenance)
    # Read once, from the carry the run starts from, because that carry is
    # what the run integrates: it holds the parameters a script passed to
    # `Coupler.initialize` or put in an `initial_carry`, and on a resume the
    # checkpoint's, which stay in force whatever the components were rebuilt
    # with. No step changes them, so every chunk of the run shares the record.
    carried_params = _carried_params(coupler, carry)

    if resumed and accumulate is None and int(carry.step) < total_steps:
        # A resumed run is the one case where the output directory can already
        # hold files for simulated time this run is about to write again, and
        # under a rechunked resume rewriting them is not enough to keep the
        # directory consistent -- see
        # `_check_resumed_output_is_rewritable`, which refuses that resume
        # here, before a trajectory is built or a step integrated.
        #
        # Two conditions narrow it to the runs that can actually create an
        # overlap. An accumulated run writes no files at all. And a call with
        # nothing left to integrate (`carry.step` already at `total_steps`,
        # which is what makes `remaining_batches` empty below) writes none
        # either: the files past its restart point are a killed run's own
        # output, and this call is not the one superseding them, so it has no
        # business refusing to start over them.
        _check_resumed_output_is_rewritable(
            output_dir, _output_names(coupler), int(carry.step),
            steps_per_chunk, total_steps, chunk,
        )

    if accumulate is not None:
        logger.info(
            "Reducing each chunk inside the scan: no per-chunk files are "
            "written, and the reduction is returned on RunResult.accumulator."
        )
        if output_averages or subsample != 1:
            logger.warning(
                "output_averages=%r and subsample=%r reduce the output FILES, "
                "and an accumulated run writes none; they do nothing here.",
                output_averages, subsample,
            )
        if resumed:
            # This run's means really are partial, so this is the moment the
            # warning is about and the moment it can be acted on.
            logger.warning(
                "This run resumed from %s, and the accumulator is NOT part of "
                "a checkpoint -- that holds the model's restart state, not an "
                "analysis product. The reduction therefore starts empty and "
                "covers only the chunks this call integrates, not the ones "
                "the earlier run did.", checkpoint_dir,
            )
        elif checkpoint_dir is not None:
            # Nothing is wrong yet; say it once, at INFO, so that a later
            # resume is not a surprise. A warning here would fire on every
            # accumulated run and so be read by nobody.
            logger.info(
                "The accumulator is not part of the checkpoint written to %s: "
                "a run resumed from it will start a fresh reduction covering "
                "only what it integrates.", checkpoint_dir,
            )

    if steps_per_checkpoint is not None and total_steps % steps_per_checkpoint:
        # Not refused, unlike an interval that does not divide the CHUNK: this
        # one costs nothing, because a completed run always checkpoints its
        # last chunk. It is still worth saying, because the interval is what
        # someone sizing a requeue reasons with, and the last gap is shorter
        # than the one they asked for.
        logger.warning(
            "%s (%d coupled steps) is not a whole number of "
            "checkpoint_interval (%r, %d coupled steps), so the run's last "
            "checkpoint falls at the end of the run rather than on an interval "
            "boundary -- the final gap between saves is shorter than the "
            "interval. Nothing is lost by it: a completed run always "
            "checkpoints its last chunk.",
            run_length, total_steps, checkpoint_interval, steps_per_checkpoint,
        )

    # Cached by length: every batch but (at most) the first and the last is a
    # full chunk, so a run compiles one trajectory, plus one for each of a
    # short first batch (a run that starts off the chunk grid) and a short last
    # one -- the same one when they are the same length.
    trajectories: dict[int, Callable[..., tuple[CoupledCarry, Any]]] = {}

    reports: list[dict] = []
    paths: list[Path] = []
    # Seeded here rather than left as None for the first chunk to fill in.
    # `jax.jit` keys its cache on the argument treedefs, and None is a
    # different tree from the accumulator pytree -- passing None to the first
    # chunk and the real accumulator to the second would compile the whole
    # trajectory twice, which for an atmosphere is minutes. It also means an
    # accumulated run that had nothing to integrate still returns an
    # accumulator its reduction's `finalize` accepts (all bins empty, so all
    # NaN) rather than a None the caller has to special-case.
    accumulator: Any = None if accumulate is None else accumulate[0]()
    batches = remaining_batches(int(carry.step), total_steps, steps_per_chunk)
    if not batches:
        # WARNING, not INFO: the caller asked for a run and got none. With
        # checkpointing on by default, the usual way to reach this is calling
        # `run_chunked` twice with the same `output_dir` -- a re-run of a
        # script, or a notebook cell run again -- which resumes the first call
        # and finds it already finished. That is correct, and it is also not
        # what someone re-running a script to change something expects.
        logger.warning(
            "Nothing to integrate: the run starts at coupled step %d and asks "
            "for %d. %s", int(carry.step), total_steps, provenance,
        )

    # The last chunk the health gate accepted and the interval did NOT save, so
    # that a bail-out can still leave the restart point at the last healthy
    # state. Exactly one carry is held -- each accepted chunk replaces it -- so
    # the interval costs one carry of device memory, not a history of them.
    pending_carry: CoupledCarry | None = None
    warned_ungated = False
    for batch_index, steps in enumerate(batches):
        first_step = int(carry.step)
        # A counter for the health check and the log line only: the grid chunk
        # this batch lies in, `first_step // steps_per_chunk`. It is run-global,
        # so a resumed run carries on numbering rather than starting again at
        # 0. The short first batch of a run that resumed off the grid is the
        # rest of the chunk the earlier run stopped inside and so shares that
        # chunk's index; every other batch starts on the grid and has its own.
        # `first_step`, which names the output files, is what identifies a
        # chunk exactly.
        chunk_index = first_step // steps_per_chunk
        if steps not in trajectories:
            trajectories[steps] = coupler.generate_trajectory_function(
                steps, accumulate=accumulate
            )

        datasets: dict[str, xr.Dataset] | None = None
        if accumulate is None:
            chunk_t0 = time.perf_counter()
            carry, diagnostics = trajectories[steps](carry)
            # The chunk is labelled once, unreduced, and then reduced only for
            # the copy that is written: `output_averages` and `subsample` are
            # both lossy in the direction the health gate cares about (a time
            # mean skips NaNs and dilutes a finite extreme; a stride can drop
            # the last record entirely), so a gate handed the reduced output
            # would pass a state that went bad at the end of the chunk. See
            # :mod:`jem.output`.
            datasets = chunk_datasets(coupler, diagnostics, first_step=first_step)
            chunk_wall = time.perf_counter() - chunk_t0
            # `first_step` and `steps` place the chunk on the run's clock, so
            # the `subsample` stride counts coupled steps of the RUN: the
            # retained cadence is then the same however the run was chunked
            # and wherever it was resumed, instead of restarting at each
            # chunk's first record.
            reduced = postprocess_datasets(
                datasets, output_averages=output_averages, subsample=subsample,
                first_step=first_step, steps=steps,
            )
            # Stamp provenance attributes on shallow copies (never mutating
            # `datasets`, which is handed unreduced to the health gate) and
            # write a `<file>.provenance.json` sidecar beside every written
            # `.nc` file, matching jax-gcm's provenance convention. The
            # parameters are the atmosphere's, which jax-gcm records on its
            # own dataset under `<term>.<variable>.<field>`, and every other
            # component's, from the carry under `<component>.<field>`.
            chunk_params = {
                **(_provenance.read_params_from_datasets(datasets) or {}),
                **carried_params,
            }
            prov_attrs = _provenance.attrs(
                chunk_params, chunk_wall_seconds=chunk_wall
            )
            stamped = {
                name: ds.assign_attrs(prov_attrs)
                for name, ds in reduced.items()
            }
            # `write_chunk` skips a component whose reduced chunk holds no
            # record, so what it returns -- not `len(reduced)` -- is what was
            # written.
            chunk_paths = write_chunk(stamped, output_dir, first_step)
            for path in chunk_paths:
                _provenance.write_sidecar(path, chunk_params)
            paths.extend(chunk_paths)
            written = f"{len(chunk_paths)} file(s) written"
        else:
            # The accumulator crosses the chunk boundary untouched, which is
            # what lets one compiled trajectory of whatever length suits the
            # machine produce a reduction over bins of any other length.
            carry, accumulator = trajectories[steps](carry, accumulator)
            written = "reduced into the accumulator, no files written"

        elapsed_days = int(carry.step) * coupler.dt_seconds / SECONDS_PER_DAY
        logger.info(
            "Chunk %d: %d coupled steps run, at step %d, %.4g simulated days "
            "(model time %s); %s.",
            chunk_index, steps, int(carry.step), elapsed_days,
            carry.time.to_pydatetime().isoformat(), written,
        )

        # `datasets` is None exactly when `accumulate` is given, and that
        # pairing is refused before anything is compiled -- so the second
        # condition is never what decides this branch at run time. It is here
        # because the type checker cannot reach that argument check from here,
        # and an `assert` would be a claim in the shipped code rather than a
        # restatement of the guard.
        ok = True
        if health_check is not None and datasets is not None:
            ok, report = health_check(datasets, chunk_index, elapsed_days)
            reports.append(report)
            if report.get("skipped") == _NOTHING_TO_CHECK and not warned_ungated:
                # Once per run: the same sentence after every chunk would be
                # read by nobody, and the first is the one that can still be
                # acted on. WARNING because "passed" is not what happened --
                # nothing was looked at, which for an atmosphere registered
                # under another name means a blow-up would run to the end.
                warned_ungated = True
                logger.warning(
                    "The default health check found no component named %r in "
                    "the chunk's output (%s), so there is nothing for it to "
                    "check: this run has NO health gate, and a model that "
                    "blows up will keep integrating. If the atmosphere is "
                    "registered under another name, pass a health_check that "
                    "looks it up by that name (run_chunked(..., "
                    "health_check=...)); health_check=None says the run goes "
                    "ungated on purpose.",
                    ATMOSPHERE_NAME, ", ".join(sorted(datasets)) or "no components",
                )
            if ok:
                logger.debug(
                    "Chunk %d passed the health check: %s", chunk_index, report
                )
            else:
                logger.error(
                    "Chunk %d failed the health check at %.4g simulated days: %s",
                    chunk_index, elapsed_days, report,
                )
        stopping = not ok and bail_on_unhealthy

        # The gate runs before the checkpoint, and a chunk it rejects is not
        # checkpointed: `jem.checkpoint` keeps a SINGLE restart directory and
        # overwrites it, so saving a state the gate has just rejected would
        # replace the last good one with it and leave the run nothing to go
        # back to -- a resume would start from the broken state, fail again,
        # and have lost the chunk that was still healthy. Stopping instead
        # leaves the restart point at the last chunk that passed, so the run
        # resumes by repeating the chunk that failed. A run integrating an
        # unhealthy state deliberately (`bail_on_unhealthy=False`) does
        # checkpoint it: it is carrying on, and has to stay resumable.
        if checkpoint_dir is not None and not stopping:
            # `checkpoint_interval` is counted in coupled steps from the start
            # of the run -- `carry.step`, which a resumed run restored -- and
            # not from the start of this call, so an interrupted run
            # checkpoints at the same points an uninterrupted one does. The
            # last chunk of a completed run is saved whatever the interval
            # says: a finished run that left no final restart state would have
            # to be re-integrated to be continued.
            last_chunk = batch_index == len(batches) - 1
            if (
                steps_per_checkpoint is None
                or last_chunk
                or int(carry.step) % steps_per_checkpoint == 0
            ):
                coupler.save_carry(carry, checkpoint_dir)
                pending_carry = None
            else:
                pending_carry = carry
        if stopping:
            if checkpoint_dir is not None and pending_carry is not None:
                # The interval skipped the last accepted chunk and the run is
                # stopping here, so that chunk is the last healthy state there
                # will be: write it now rather than leave the restart point at
                # an older interval boundary and make the resume re-integrate
                # healthy chunks it has already paid for.
                coupler.save_carry(pending_carry, checkpoint_dir)
                logger.info(
                    "Checkpointed the last chunk the health gate accepted, at "
                    "coupled step %d: checkpoint_interval had skipped it, and "
                    "it is the state this run stops from.",
                    int(pending_carry.step),
                )
                pending_carry = None
            logger.error(
                "Stopping after %d coupled steps; the output written so far is "
                "kept, and the checkpoint still holds the last chunk that "
                "passed. Pass bail_on_unhealthy=False to integrate an "
                "unhealthy state anyway.", int(carry.step),
            )
            return RunResult(
                carry, int(carry.step), False, reports, paths, accumulator
            )

        # Every copy of the chunk is dropped before the next trajectory runs:
        # the stacked per-step `diagnostics` (device arrays, one record per
        # coupled step), the labelled `datasets` and their `reduced` copy
        # (host arrays). A month of an atmosphere is gigabytes in each, and
        # holding any of them while the next chunk is integrated and labelled
        # would keep two chunks alive at once for nothing. (An accumulated
        # run never built any of them.) They are dropped together because the
        # datasets can be views of the device buffers `diagnostics` holds, so
        # releasing only one of the names would free nothing.
        if datasets is not None:
            del datasets, reduced, diagnostics

    return RunResult(carry, int(carry.step), True, reports, paths, accumulator)


def run_length_seconds(
    coupler: "Coupler", total_time: str | float | None, end_time: str | None
) -> int:
    """Return a run's length in whole seconds, from exactly one of its two forms.

    ``total_time`` is parsed by ``jcm.date.parse_duration_seconds``;
    ``end_time`` is subtracted from ``coupler.start_date`` as datetimes rather
    than as float days, so a multi-year run's length is exact to the second.
    :mod:`jem.accumulate` sizes its accumulators with this too, so one sized
    with the same arguments as :func:`run_chunked` covers the run it
    integrates.
    """
    # Imported here rather than at module scope: see `default_health_check`.
    from jcm.date import parse_duration_seconds, to_datetime

    if (total_time is None) == (end_time is None):
        raise ValueError(
            "Give exactly one of total_time and end_time "
            f"(got total_time={total_time!r}, end_time={end_time!r})."
        )
    if end_time is None:
        return int(parse_duration_seconds(total_time))
    delta = to_datetime(end_time, name="end_time") - to_datetime(coupler.start_date)
    seconds = int(delta.days) * 86400 + int(delta.seconds)
    if seconds <= 0:
        raise ValueError(
            f"end_time={end_time!r} is not after the coupler's start_date "
            f"{coupler.start_date.to_pydatetime().isoformat()!r}."
        )
    return seconds


def _whole_steps(duration: str | float, coupler: "Coupler", what: str) -> int:
    """Return a fixed ``duration`` ("10 days", "6 hours") in whole coupled steps, or raise."""
    # Imported here rather than at module scope: see `default_health_check`.
    from jcm.date import parse_duration_seconds

    return _steps(parse_duration_seconds(duration), coupler, f"{what}={duration!r}")


def _steps(seconds: int, coupler: "Coupler", what: str) -> int:
    """Return ``seconds`` in whole coupled steps, or raise naming ``what``."""
    steps, remainder = divmod(seconds, int(coupler.dt_seconds))
    if remainder or steps < 1:
        raise ValueError(
            f"{what} is {seconds} s, which is not a whole number of "
            f"coupling steps of {coupler.dt_seconds:g} s "
            f"({coupler.coupling_timestep!r}). A run is integrated in whole "
            "coupled steps."
        )
    return int(steps)


def _checkpoint_steps(
    checkpoint_interval: str | float | None,
    checkpoint_path: Path | str | None,
    chunk: str | float,
    steps_per_chunk: int,
    coupler: "Coupler",
) -> int | None:
    """Return ``checkpoint_interval`` in coupled steps, or None for every chunk.

    Checked here, with the other durations, so that a run whose checkpointing
    is misconfigured says so before it compiles a trajectory rather than after
    it has integrated a chunk of an atmosphere.

    The one modulo test covers both halves of "a whole number of chunks, and at
    least one": an interval is a whole positive number of coupled steps
    (:func:`_whole_steps` refuses anything else), and a positive number smaller
    than ``steps_per_chunk`` can never be a multiple of it.
    """
    if checkpoint_interval is None:
        return None
    if checkpoint_path is None:
        # Refused rather than ignored: the two settings say opposite things
        # about a run, and a run that asked to checkpoint less often and got no
        # checkpoints at all would find out when it tried to resume.
        raise ValueError(
            f"checkpoint_interval={checkpoint_interval!r} was given with "
            "checkpoint_path=None, which switches checkpointing off entirely, "
            "so there would be no saves for the interval to space out. Give a "
            "checkpoint_path, or drop the interval."
        )
    steps = _whole_steps(checkpoint_interval, coupler, "checkpoint_interval")
    if steps % steps_per_chunk:
        raise ValueError(
            f"checkpoint_interval ({checkpoint_interval!r}, {steps} coupled "
            f"steps) is not a whole number of chunks of {chunk!r} "
            f"({steps_per_chunk} coupled steps): a checkpoint is only ever "
            "written where the run stops, which is a chunk boundary, so an "
            "interval between two of them -- or shorter than one chunk -- "
            "could only be rounded to one of them. Choose a multiple of the "
            "chunk, or None to checkpoint after every chunk."
        )
    return steps


def _checkpoint_directory(
    checkpoint_path: Path | str | None, output_dir: Path
) -> Path | None:
    """Return the directory the run checkpoints into, or None for no checkpoint.

    A **relative** ``checkpoint_path`` is resolved against ``output_dir``
    rather than against the working directory. That is what makes
    checkpointing safe to have on by default: every run's output directory is
    its own (Hydra makes a fresh one per run), so the default ``"checkpoint"``
    cannot have two runs writing over each other's restart state, and the one
    way to resume a run -- pointing a second run at the same ``output_dir`` --
    is the same action that would otherwise overwrite its output, which the
    provenance line then reports. Resolving against the working directory
    instead would give every run launched from the same shell the same
    checkpoint directory.

    An absolute path is used as given, for a run that checkpoints to scratch
    while writing its output elsewhere.

    The directory has to be the checkpoint's own. Every save replaces it
    wholesale (:func:`jem.checkpoint.save_coupled_carry`), so one that is, or
    contains, the output directory would take the run's output with it; that
    is refused here, before anything is integrated, rather than at the first
    save.
    """
    if checkpoint_path is None:
        return None
    path = Path(checkpoint_path)
    directory = path if path.is_absolute() else output_dir / path
    resolved, resolved_output = directory.resolve(), output_dir.resolve()
    if resolved == resolved_output or resolved in resolved_output.parents:
        raise ValueError(
            f"checkpoint_path {str(checkpoint_path)!r} resolves to {resolved}, "
            f"which is or contains the output directory {resolved_output}. A "
            "checkpoint directory is replaced wholesale at every save, so it "
            "must be a directory of its own -- a subdirectory of the output "
            "directory (the default, 'checkpoint') or somewhere else entirely."
        )
    return directory


def _output_names(coupler: "Coupler") -> list[str]:
    """Return every name this coupler's output files can be written under.

    :meth:`jem.base.coupler.Coupler.to_xarray` keys each dataset by the
    component that produced it, except for a component that is itself a
    coupler: that one returns a dataset per *its* components and they are
    flattened into the result under those inner names. So the names a file in
    ``output_dir`` can carry are this coupler's components with every nested
    coupler replaced, recursively, by the components inside it.

    A component that does not implement
    :class:`~jem.base.component.SupportsXarray` is left out, because
    ``to_xarray`` skips it and no file is ever written under its name. The
    same runtime-checkable predicate is used here as there, so the two cannot
    disagree: a name this run can never write is a name it must not reason
    about, or an unrelated file that happens to be called after such a
    component would refuse a perfectly good resume.

    This is used to decide which files in a directory are **this run's**, and
    it is therefore deliberately conservative in the one case it cannot
    enumerate: a component whose ``to_xarray`` returns a mapping under names
    of its own invention -- which nothing in this repository does but the
    contract allows, since ``_named_datasets`` takes any mapping -- is counted
    under its registered name only. The cost is that
    :func:`_check_resumed_output_is_rewritable` could miss an overlap in such
    a component's files; the alternative, matching on the file-name *shape*
    alone, would have a run refuse to start over files it never wrote and
    cannot reason about, which is the worse of the two.
    """
    # Imported here rather than at module scope because `jem.base.coupler`
    # imports this module's siblings; a function-scope import cannot become a
    # cycle whatever the package grows into.
    from jem.base.coupler import Coupler

    names: list[str] = []
    for name, component in coupler.components.items():
        if isinstance(component, Coupler):
            names.extend(_output_names(component))
        elif isinstance(component, SupportsXarray):
            names.append(name)
    return names


def _check_resumed_output_is_rewritable(
    output_dir: Path,
    names: Sequence[str],
    restored_step: int,
    steps_per_chunk: int,
    total_steps: int,
    chunk: str | float,
) -> list[Path]:
    """Refuse a resume that would leave output this run does not replace.

    A resumed run starts at the step its checkpoint holds, but the directory
    can already hold output for steps **after** it: the earlier run wrote each
    chunk before checkpointing it, so anything it integrated past its last save
    -- a ``checkpoint_interval`` that spaced the saves out, a chunk the health
    gate rejected, a kill between the write and the save -- is on disk with no
    checkpoint behind it. That is not by itself a problem, and with an interval
    it is the ordinary state of a killed run: a file is named after the coupled
    step its chunk starts at, so a resume that keeps the same ``chunk`` writes
    the same names from the same starting state and rewrites each of them
    identically.

    What breaks is a resume that *rechunks*. The chunk belongs to the run and
    not to the checkpoint, so a different one starts its files at different
    steps: a checkpoint at step 4 with one-day files at steps 4 and 5, resumed
    with two-day chunks, overwrites the step-4 file with the records for steps
    5-6 and leaves the step-5 file holding step 6 a second time. Nothing
    downstream can tell that duplicate from a real one, and no later chunk of
    this run will ever rewrite it.

    A file at or after the restart point is therefore acceptable only if this
    call really writes over it, which takes **both** halves of what the run is
    about to do:

    - it starts where one of this run's chunks does: at ``restored_step``
      itself, or on the chunk grid, a multiple of ``steps_per_chunk``
      (:func:`jem.checkpoint.remaining_batches` makes a run that starts off the
      grid integrate a short first chunk up to the next multiple, so every
      later chunk, the short last one included, starts on it); and
    - it starts **before** ``total_steps``, because that is where this run
      stops. A run resumed for less simulated time than an earlier, longer pass
      already wrote leaves that pass's files beyond its own end: on the grid or
      not, nothing this call writes replaces them, and the directory would
      afterwards be one run's output followed by another's.

    Everything else raises **before** a trajectory is compiled or a step
    integrated, with the files named and grouped by which of the two they fail
    -- an overlap in the middle of the run, or output past the end of it --
    since the remedy a modeller reaches for differs. The alternatives are both
    worse: silently writing the overlap is the bug this exists for, and
    deleting a file this run is not going to write is not a decision a driver
    should be taking.

    The files this call *does* write are another matter, and one of them is
    written by being removed: a chunk this run keeps no record of (a
    ``subsample`` stride landing on none of its coupled steps) has nothing to
    put at its name, so :func:`jem.output.write_chunk` unlinks whatever is
    there. That is the degenerate case of the rewrite this check has just
    declared -- a name this pass is responsible for, replaced with this pass's
    output for it -- and not a run deleting output it is not responsible for.

    Files *before* the restart point are the run's history -- this call does
    not integrate that simulated time and nothing about it changes -- and are
    ignored. So is any file this run did not write:
    :func:`jem.output.output_file_step` returns a step only for a name one of
    ``names`` would have been written under, so a reanalysis, another model's
    output or another coupler's files in the same directory neither block a
    run nor are touched by one.

    Parameters
    ----------
    output_dir : pathlib.Path
        The directory the run writes its chunks into.
    names : Sequence[str]
        The dataset names this run writes under, from :func:`_output_names`.
    restored_step : int
        The coupled step the run resumed from.
    steps_per_chunk : int
        This run's chunk, in coupled steps.
    total_steps : int
        The coupled step this run stops at; the first step it does not write.
    chunk : str or float
        The same chunk as the caller wrote it, for the message.

    Returns
    -------
    list[pathlib.Path]
        The existing files this run rewrites -- or removes, where it keeps no
        record for that chunk -- in name order; empty if there are none.

    Raises
    ------
    ValueError
        If any file at or after ``restored_step`` is one this run will not
        write again -- off its chunk grid, or at or beyond ``total_steps``.

    """
    if not output_dir.is_dir():
        return []
    existing: list[tuple[Path, int]] = sorted(
        (path, step)
        for path in output_dir.iterdir()
        if path.is_file()
        and (step := output_file_step(path, names)) is not None
        and step >= restored_step
    )
    # One pass, three lists: a directory of a long run holds thousands of
    # files, and every one of them is classified by two comparisons.
    rewritten: list[Path] = []
    overlapping: list[Path] = []
    past_the_end: list[Path] = []
    for path, step in existing:
        if step >= total_steps:
            past_the_end.append(path)
        elif step != restored_step and step % steps_per_chunk:
            overlapping.append(path)
        else:
            rewritten.append(path)

    if overlapping or past_the_end:
        reasons = []
        if overlapping:
            reasons.append(
                f"{', '.join(path.name for path in overlapping)} -- written by "
                "an earlier pass under a different chunk, so they would be "
                "left beside this run's output holding records for the same "
                "simulated time, a duplicate nothing reading the directory "
                "back could tell from a real one"
            )
        if past_the_end:
            reasons.append(
                f"{', '.join(path.name for path in past_the_end)} -- at or "
                f"past coupled step {total_steps}, where this run ends, so "
                "nothing it writes reaches them and they would be left beyond "
                "its output as an earlier, longer pass's"
            )
        raise ValueError(
            f"{output_dir} already holds output at or after coupled step "
            f"{restored_step}, which this run resumed from, that this run will "
            "never write again. A file is named after the coupled step its "
            f"chunk starts at, and this run writes chunks starting at "
            f"{restored_step} and then at every multiple of {steps_per_chunk} "
            f"coupled steps (chunk={chunk!r}) up to step {total_steps}. "
            + ". ".join(reasons)
            + ". Resume with the chunk those files were written under (and, "
            "for those past the end, a run length that reaches them), or "
            "remove them, or write this run into another output_dir. (The "
            f"output before step {restored_step} is the run's history and is "
            "not in question.)"
        )
    if rewritten:
        # INFO, not a warning: this is the ordinary state of a run killed
        # between an interval's saves, and `write_chunk` warns again as it
        # overwrites each file. Said once, before the run starts, because it
        # is also the evidence that the check above looked and was satisfied.
        logger.info(
            "%d existing output file(s) at or after coupled step %d start on "
            "this run's chunk boundaries and before it ends, so this run "
            "writes them again from the same state -- or removes them, where "
            "it keeps no record of that chunk: %s.",
            len(rewritten), restored_step,
            ", ".join(path.name for path in rewritten),
        )
    return rewritten


def _starting_carry(
    coupler: "Coupler",
    initial_carry: CoupledCarry | None,
    initial_condition: Path | str | None,
    checkpoint_dir: Path | None,
) -> tuple[CoupledCarry, str, bool]:
    """Return the starting carry, where it came from, and whether it was resumed.

    There are only four places a run's starting state can come from -- the
    run's own checkpoint, the ``initial_carry`` argument, the
    ``initial_condition`` directory, or ``coupler.initialize()`` -- and which
    one it was decides what the run *means*: a cold start where a restart was
    intended repeats simulated time that has already been paid for, and does
    it silently, because the command that resumes a run is the command that
    starts one. So the choice is made here, in one place, and handed back with
    the sentence :func:`run_chunked` logs, rather than each branch logging its
    own half of the story.

    The run's own checkpoint always wins over the other two, which are both
    "where to start a run that has not started yet": once the run has written
    a checkpoint, starting from ``initial_condition`` again would throw away
    what it integrated. That precedence is what lets one command be both the
    launch and the restart of an experiment begun from a spun-up state.

    A checkpoint directory with no carry file is not a checkpoint
    (:mod:`jem.checkpoint` publishes that file last, and it holds the clock),
    so it is stepped over rather than loaded -- loading it would mean
    resuming from component states written at a step this run cannot know.
    Either way -- a directory with no carry file, or a ``checkpoint_path``
    with nothing at it -- the message names the failure *and* what the run
    does instead,
    which is why it is composed here and not in :func:`_load_checkpoint`: a
    caller who also passed an ``initial_carry`` -- a spun-up state, say -- is
    not starting the model from scratch, and saying so would be false. The
    *level* comes from :func:`_load_checkpoint`, which is what distinguishes
    the two: a directory with no carry file is a WARNING, and a path with
    nothing at it is INFO, because with checkpointing on by default that is
    what every first run sees.
    """
    path = checkpoint_dir
    restored, failure, level = (
        (None, None, logging.INFO) if path is None else _load_checkpoint(coupler, path)
    )
    if restored is not None:
        # The restored carry is used as it is -- a resume is the same run
        # carried on -- but a configuration that has changed since the
        # checkpoint was written is said, once, rather than left to be
        # discovered in the numbers. See `_adopt_configuration`.
        _warn_configuration_drift(
            _adopt_configuration(coupler, restored)[1], str(path)
        )
        # A caller who passed a starting state as well gets told which one
        # won, because the argument they wrote is not the state that is being
        # integrated.
        unused = (
            "initial_carry argument" if initial_carry is not None
            else f"initial_condition {initial_condition}"
            if initial_condition is not None
            else None
        )
        ignored = "" if unused is None else f" The {unused} was not used."
        return restored, (
            f"Resumed from checkpoint {path} at coupled step "
            f"{int(restored.step)}.{ignored}"
        ), True

    if initial_carry is not None:
        # The same clock check a loaded checkpoint gets: a carry whose time is
        # not this coupler's start date plus `step` timesteps would be
        # integrated on one clock and labelled, named and checkpointed on
        # another. Only a carry that is actually used is checked -- one a
        # restored checkpoint has superseded is never integrated.
        coupler.require_consistent_clock(initial_carry, source="initial_carry")
        carry = initial_carry
        provenance = (
            "Starting from the initial_carry argument at coupled step "
            f"{int(carry.step)}."
        )
        # `initial_carry` may well be a spun-up state, so the consequence of
        # not resuming is only that this call starts where that carry is --
        # not that the model is back at its initial state.
        consequence = (
            "the run starts from the initial_carry argument at coupled step "
            f"{int(carry.step)} rather than from a restart"
        )
    elif initial_condition is not None:
        carry, provenance = _load_initial_condition(coupler, Path(initial_condition))
        consequence = (
            f"the run starts from initial_condition {initial_condition} at "
            f"coupled step {int(carry.step)} rather than from a restart"
        )
    else:
        carry = coupler.initialize()
        reason = (
            "no checkpoint was given"
            if path is None
            else f"{path} holds no complete checkpoint"
        )
        provenance = (
            f"Starting from coupler.initialize() at coupled step "
            f"{int(carry.step)} ({reason})."
        )
        consequence = (
            "every component starts from its initial state rather than from a "
            "restart, and the run begins again at the start date"
        )
    if failure is not None:
        logger.log(level, "%s Nothing is restored from it: %s.", failure, consequence)
    return carry, provenance, False


def _load_initial_condition(
    coupler: "Coupler", directory: Path
) -> tuple[CoupledCarry, str]:
    """Load ``directory`` as the initial condition of a run, and say so.

    The checkpoint is read with the clock check off and its clock reset onto
    this coupler's start date (:meth:`~jem.base.coupler.Coupler.restart_clock`),
    so the physical state is the checkpoint's and the time axis is the run's
    own. Its parameters and prescribed forcing are the *configured* model's, not
    the checkpoint's (:func:`_adopt_configuration`), and the log names the
    leaves whose values differ. Unlike a ``checkpoint_path`` with nothing at it, a missing or
    incomplete ``initial_condition`` is an error: the caller asked for this
    state by name, and starting the model from ``coupler.initialize()``
    instead would give an experiment that never saw the spin-up without
    saying so.

    Returns
    -------
    tuple[CoupledCarry, str]
        The reset carry (coupled step 0) and the provenance sentence.

    Raises
    ------
    ValueError
        If ``directory`` holds no carry file, or holds a different model's
        state (:meth:`~jem.base.coupler.Coupler.load_carry`).

    """
    recover_interrupted_save(directory)
    if not (directory / CARRY_FILENAME).exists():
        raise ValueError(
            f"initial_condition {directory} holds no {CARRY_FILENAME}, so it is "
            "not a complete checkpoint. It must be a directory written by "
            "Coupler.save_carry or by a run's checkpoint_path."
        )
    loaded = coupler.load_carry(directory, check_clock=False)
    # The checkpoint is a spun-up STATE, and this is a new run: its parameters
    # and prescribed forcing are the ones this run was configured with, not the
    # spin-up's (`_adopt_configuration`), or a branch experiment with a changed
    # parameter would silently integrate the old one.
    configured, report = _adopt_configuration(coupler, loaded)
    _report_configuration_taken(report, directory)
    carry = coupler.restart_clock(configured)
    return carry, (
        f"Starting from initial_condition {directory} at coupled step "
        f"{int(carry.step)} (its clock restarted from step {int(loaded.step)} "
        f"at {loaded.time.to_datetime64()})."
    )


def _load_checkpoint(
    coupler: "Coupler", checkpoint_path: Path
) -> tuple[CoupledCarry | None, str | None, int]:
    """Return the carry ``checkpoint_path`` holds, or None, why not, and how loudly.

    The reason comes back as a sentence rather than being logged here,
    because only :func:`_starting_carry` knows what the run will do
    *instead* -- and a message that named the failure without its consequence,
    or asserted a consequence that the caller's ``initial_carry`` makes false,
    would be worse than none. :meth:`jem.base.coupler.Coupler.load_carry` logs
    which component came from where, so nothing is said here about a load that
    worked. The carry is returned exactly as the checkpoint holds it, parameters
    included, because a resume continues the same run; :func:`_starting_carry`
    reports any that differ from the configured ones.

    The two ways of not resuming are not equally alarming, which is why the
    level comes back too. A directory with no carry file is not something a
    save leaves behind, interrupted or not (:mod:`jem.checkpoint` writes the
    new checkpoint beside the old one and swaps it in, and
    :func:`~jem.checkpoint.recover_interrupted_save` has already put back
    whatever an interrupted swap left), so the run is about to start over for
    a reason nobody chose: it is a **warning**. A path with
    nothing at it at all is what every first run sees, and since
    checkpointing is on by default into a fresh output directory, that is the
    common case: it is reported at INFO, alongside the provenance line, which
    names the path so a mistyped one is still visible.
    """
    # A save that died while swapping its new checkpoint in left a complete
    # one beside the path rather than at it; put it back before looking.
    recover_interrupted_save(checkpoint_path)
    if (checkpoint_path / CARRY_FILENAME).exists():
        return coupler.load_carry(checkpoint_path), None, logging.INFO
    if checkpoint_path.is_dir():
        return None, (
            f"{checkpoint_path} holds no {CARRY_FILENAME}, so it is not a "
            "complete checkpoint: no save into it ever finished, or its "
            "carry file was removed."
        ), logging.WARNING
    return None, (
        f"There is no checkpoint at {checkpoint_path}; a run asked to resume "
        "from it cannot. One will be written there after every chunk."
    ), logging.INFO


# -- what a restored carry takes from the configured model ---------------------
#
# `Coupler.load_carry` restores EVERY leaf from a checkpoint and uses
# `component.initialize()` only as the template. That is the right default for
# state, and wrong for configuration: a component's parameters
# (`carry["params"]`) and its prescribed forcing are leaves of the carry too,
# so a checkpoint would silently overrule the values the run was built with.
# What the run does about that depends on what the checkpoint is for, which only
# the driver knows:
#
# - `initial_condition` is a spun-up STATE that starts a NEW run, so the
#   configuration is the new run's: parameters and prescribed forcing come from
#   the configured components and only the rest comes from the checkpoint.
# - the run's own checkpoint is a RESUME. Everything stays restored, which is
#   what keeps a resume bit-identical to the uninterrupted run, and a
#   configuration that has drifted since the checkpoint was written is reported
#   rather than applied.


@dataclasses.dataclass(frozen=True)
class _ConfigurationLeaf:
    """One leaf of a component's configuration, as restored and as configured."""

    component: str
    section: str
    leaf: str
    restored: np.ndarray
    configured: np.ndarray

    @property
    def differs(self) -> bool:
        """Whether the configured value is not the restored one."""
        return not _same_values(self.restored, self.configured)

    def __str__(self) -> str:
        """Return ``component.section.leaf`` with both values."""
        # A key path renders as ".name" or "[index]"; a forcing field's leaf
        # starts with its bare name.
        separator = "" if self.leaf[:1] in (".", "[") else "."
        return (
            f"{self.component}.{self.section}{separator}{self.leaf}: checkpoint "
            f"{_summary(self.restored)}, configured {_summary(self.configured)}"
        )


@dataclasses.dataclass
class _ConfigurationReport:
    """What :func:`_adopt_configuration` looked at.

    Attributes
    ----------
    leaves : list of _ConfigurationLeaf
        Every parameter and every prescribed-forcing leaf compared.
    params_components : list of str
        The components whose ``params`` were compared.
    forcing_components : list of str
        The components whose prescribed forcing was compared.
    skipped : list of str
        ``"<component>: <reason>"`` for each part of the carry this could not
        classify, which is therefore left exactly as the checkpoint holds it.

    """

    leaves: list[_ConfigurationLeaf] = dataclasses.field(default_factory=list)
    params_components: list[str] = dataclasses.field(default_factory=list)
    forcing_components: list[str] = dataclasses.field(default_factory=list)
    skipped: list[str] = dataclasses.field(default_factory=list)

    @property
    def differing(self) -> list[_ConfigurationLeaf]:
        """The leaves whose configured value is not the restored one."""
        return [leaf for leaf in self.leaves if leaf.differs]


def _same_values(restored: np.ndarray, configured: np.ndarray) -> bool:
    """Return whether two leaves hold the same values (NaN equals NaN)."""
    # The configured leaf is cast to the restored leaf's dtype first: a
    # checkpoint stores float32 where the configuration holds the Python float
    # 0.1, and those are the same parameter, not a difference.
    configured = np.asarray(configured, dtype=restored.dtype)
    inexact = bool(np.issubdtype(restored.dtype, np.inexact))
    return bool(np.array_equal(restored, configured, equal_nan=inexact))


def _summary(value: np.ndarray) -> str:
    """Return a scalar as itself and an array as its shape and extremes."""
    if value.size == 1:
        return f"{value.reshape(()).item():.6g}"
    if np.issubdtype(value.dtype, np.number):
        return (
            f"array{value.shape} min={np.nanmin(value):.6g} "
            f"mean={np.nanmean(value):.6g} max={np.nanmax(value):.6g}"
        )
    return f"array{value.shape} dtype={value.dtype}"


def _named_leaves(tree: Any) -> list[tuple[str, np.ndarray]]:
    """Return ``(path, host array)`` for every leaf of ``tree``."""
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return [(jax.tree_util.keystr(path), np.asarray(leaf)) for path, leaf in flat]


def _coupler_record(coupler: "Coupler") -> dict[str, Any]:
    """Return what ``coupler`` itself decides about a run, as a provenance record.

    That is its clock (``start_date`` as an ISO datetime and
    ``coupling_timestep_seconds``), the flat ``workflow`` a coupled step runs,
    in order and with repeats, and its ``components`` by name: the qualified
    class of each, or this same record for a nested
    :class:`~jem.base.coupler.Coupler`, whose timestep is its own. A workflow
    names its exchangers and cannot say more: an exchanger is a function, and
    what it does is its code.
    """
    from jem.base.coupler import Coupler

    components: dict[str, Any] = {}
    for name, component in coupler.components.items():
        if isinstance(component, Coupler):
            components[name] = _coupler_record(component)
        else:
            kind = type(component)
            components[name] = f"{kind.__module__}.{kind.__qualname__}"
    return {
        "start_date": coupler.start_date.to_pydatetime().isoformat(),
        "coupling_timestep_seconds": coupler.dt_seconds,
        "workflow": list(coupler.workflow),
        "components": components,
    }


def _carried_params(
    coupler: "Coupler", carry: CoupledCarry, label: str = ""
) -> dict[str, Any]:
    """Return the parameters in ``carry`` as a provenance record, by dotted key.

    Every component whose carry is a dict with a ``"params"`` entry is in it,
    under ``<component>.<field>``, and a nested
    :class:`~jem.base.coupler.Coupler`'s components under
    ``<coupler>/<component>.<field>``. A component that keeps its parameters
    anywhere else is not: the JCM atmosphere's are in jax-gcm's own record,
    which the atmosphere's dataset carries, and Veros' are settings of its
    setup, which only a composed config records.
    """
    from jem.base.coupler import Coupler

    record: dict[str, Any] = {}
    for name, component in coupler.components.items():
        where = f"{label}{name}"
        component_carry = carry.components[name]
        if isinstance(component, Coupler):
            record.update(_carried_params(component, component_carry, f"{where}/"))
        elif isinstance(component_carry, dict) and "params" in component_carry:
            record.update(
                _provenance.describe_params(component_carry["params"], where)
            )
    return record


def _active_exchangers(coupler: "Coupler") -> dict[str, Any]:
    """Return the exchangers ``coupler``'s workflow runs, by name.

    Only these write anything. An exchanger that is registered but that the
    workflow never names -- ``coupling.workflow=[atm,ocn,seaice]``, the
    supported way to step every component uncoupled for comparison with a
    coupled run -- is as inert as one that was never built, which is how
    :func:`jem.runners.declare_exchanged_forcing` reads the table too. Counting
    it would make the fields it never writes look exchanged, and a hand-written
    one would make every ``forcing`` look unreadable.
    """
    return {
        name: exchanger for name, exchanger in coupler.exchangers.items()
        if name in coupler.workflow
    }


def _destination_components(exchangers: Mapping[str, Any]) -> set[str]:
    """Return the names of the components these coupling tables write into."""
    from jem.exchangers import Exchange

    return {
        spec.dst_parts[0]
        for exchanger in exchangers.values()
        if isinstance(exchanger, Exchange)
        for spec in exchanger.specs
    }


def _adopt_configuration(
    coupler: "Coupler", restored: CoupledCarry
) -> tuple[CoupledCarry, _ConfigurationReport]:
    """Return ``restored`` with its configuration leaves taken from ``coupler``.

    **What is configuration.** ``carry["params"]`` is, whole. In
    ``carry["forcing"]``, a field that no exchanger the workflow runs writes
    is a prescribed input (the slab ocean's ``q_flux`` climatology, the
    atmosphere's boundary conditions) and so is configuration in the same
    sense; a field an exchanger writes is lagged state -- the flux the
    component was last given -- and stays as restored. ``carry["state"]`` and
    ``carry["derived"]`` are never touched. The rule reads only the carry's
    sections, never a component's type, so it holds for any component whose
    carry follows the ``{"state", "forcing", "derived", "params"}`` layout; a
    carry with neither ``params`` nor ``forcing`` is not classified. A
    component that updates its own ``forcing`` inside ``step`` would have its
    evolving field mistaken for a prescribed one, so such a field belongs
    under ``state``.

    **What is left alone, and why it is said.** The classification of a
    ``forcing`` field rests on the coupling table, which only
    :class:`~jem.exchangers.Exchange` exchangers expose: a hand-written
    exchanger is an arbitrary function, so a field it writes would look
    prescribed and be wrongly reset. A coupler whose workflow runs one
    therefore has its ``forcing`` sections left as restored (its ``params``
    are still taken), and so does a nested coupler that an outer table writes
    into, since the outer table names the inner coupler and not its
    components. An exchanger the workflow never runs counts for nothing in
    either rule (:func:`_active_exchangers`): in an uncoupled run every
    ``forcing`` field is prescribed, so all of it is the configured model's. A
    component
    that checkpoints itself (:class:`~jem.base.component.SupportsCheckpoint`:
    Veros) holds a carry whose layout only it knows and is not built here at
    all -- ``initialize()`` of an ocean GCM is not a cheap template -- so it
    is restored whole. Each is listed in the report's ``skipped``.

    A nested :class:`~jem.base.coupler.Coupler` is walked with its own
    components and its own coupling table.

    Parameters
    ----------
    coupler : jem.base.coupler.Coupler
        The configured model whose components' ``initialize()`` is the
        configuration.
    restored : jem.base.component.CoupledCarry
        A carry read by ``coupler.load_carry``, whose structure is therefore
        the configured components'.

    Returns
    -------
    tuple
        The carry with configuration leaves replaced, and what was compared.
        The replaced leaves are the configured components' own, so the carry's
        structure, shapes and dtypes are exactly what a cold start gives.

    """
    return _adopt(coupler, restored, "", forcing_inspectable=True)


def _adopt(
    coupler: "Coupler", restored: CoupledCarry, label: str, *, forcing_inspectable: bool
) -> tuple[CoupledCarry, _ConfigurationReport]:
    """Walk ``coupler``'s components; see :func:`_adopt_configuration`."""
    # Imported here rather than at module scope, like `default_health_check`'s
    # jcm import: `jem.base.coupler` is only a type-checking import above.
    from jem.base.component import SupportsCheckpoint
    from jem.base.coupler import Coupler
    from jem.exchangers import Exchange, exchanged_fields

    report = _ConfigurationReport()
    active = _active_exchangers(coupler)
    uninspectable = sorted(
        name for name, exchanger in active.items()
        if not isinstance(exchanger, Exchange)
    )
    inspectable = forcing_inspectable and not uninspectable
    written_into = _destination_components(active)
    components: dict[str, Any] = {}
    for name, component in coupler.components.items():
        where = f"{label}{name}"
        carry = restored.components[name]
        if isinstance(component, Coupler):
            components[name], inner = _adopt(
                component, carry, f"{where}/",
                forcing_inspectable=inspectable and name not in written_into,
            )
            report.leaves += inner.leaves
            report.params_components += inner.params_components
            report.forcing_components += inner.forcing_components
            report.skipped += inner.skipped
            continue
        if isinstance(component, SupportsCheckpoint):
            report.skipped.append(
                f"{where}: checkpoints itself, so its carry layout is not the "
                "driver's to read and it is restored whole"
            )
            components[name] = carry
            continue
        if not isinstance(carry, dict) or not ({"params", "forcing"} & set(carry)):
            components[name] = carry
            continue
        configured = component.initialize()
        new = dict(carry)
        if "params" in carry:
            report.params_components.append(where)
            report.leaves += [
                _ConfigurationLeaf(where, "params", leaf, old, value)
                for (leaf, old), (_, value) in zip(
                    _named_leaves(carry["params"]), _named_leaves(configured["params"])
                )
            ]
            new["params"] = configured["params"]
        if "forcing" in carry:
            if inspectable:
                new["forcing"] = _adopt_forcing(
                    where, carry["forcing"], configured["forcing"],
                    set(exchanged_fields(active, name)), report,
                )
            else:
                report.skipped.append(
                    f"{where}: forcing restored whole, because "
                    + (
                        f"the exchangers {uninspectable!r} are not "
                        "jem.exchangers.Exchange, so the fields they write cannot "
                        "be told from prescribed ones"
                        if uninspectable
                        else "an outer coupling table writes into this coupler "
                        "and names it rather than its components"
                    )
                )
        components[name] = new
    return dataclasses.replace(restored, components=components), report


def _adopt_forcing(
    where: str, restored: Any, configured: Any, exchanged: set[str],
    report: _ConfigurationReport,
) -> Any:
    """Return ``restored`` with every field no exchanger writes taken from ``configured``."""
    if dataclasses.is_dataclass(restored):
        names = [field.name for field in dataclasses.fields(restored)]

        def get(tree: Any, key: str) -> Any:
            return getattr(tree, key)
    elif isinstance(restored, dict):
        names = list(restored)

        def get(tree: Any, key: str) -> Any:
            return tree[key]
    else:
        report.skipped.append(
            f"{where}: forcing is a {type(restored).__name__}, which has no "
            "named fields to tell exchanged from prescribed, so it is restored whole"
        )
        return restored
    prescribed = [name for name in names if name not in exchanged]
    if not prescribed:
        return restored
    report.forcing_components.append(where)
    for name in prescribed:
        report.leaves += [
            _ConfigurationLeaf(where, "forcing", f"{name}{leaf}", old, value)
            for (leaf, old), (_, value) in zip(
                _named_leaves(get(restored, name)), _named_leaves(get(configured, name))
            )
        ]
    taken = {name: get(configured, name) for name in prescribed}
    if isinstance(restored, dict):
        return {**restored, **taken}
    return dataclasses.replace(restored, **taken)


def _differing_lines(report: _ConfigurationReport) -> str:
    """Return one indented line per differing leaf."""
    return "\n".join(f"  {leaf}" for leaf in report.differing)


def _report_configuration_taken(
    report: _ConfigurationReport, directory: Path | str
) -> None:
    """Log, at INFO, what an ``initial_condition`` run took from its configuration."""
    if not (report.params_components or report.forcing_components):
        logger.info(
            "initial_condition %s: no component carries parameters or prescribed "
            "forcing, so the whole carry comes from it.", directory,
        )
    else:
        forcing = (
            f", and the prescribed forcing (fields no exchanger writes) of "
            f"{', '.join(report.forcing_components)}"
            if report.forcing_components
            else ""
        )
        outcome = (
            "Leaves whose configured value differs from the checkpoint's:\n"
            + _differing_lines(report)
            if report.differing
            else "None of them differs from the checkpoint's."
        )
        logger.info(
            "initial_condition %s: the parameters of %s%s come from this run's "
            "configuration, not from the checkpoint; the rest of the carry comes "
            "from the checkpoint. %s",
            directory, ", ".join(report.params_components) or "no component",
            forcing, outcome,
        )
    for note in report.skipped:
        logger.info("initial_condition %s: %s.", directory, note)


def _warn_configuration_drift(report: _ConfigurationReport, directory: Path | str) -> None:
    """Warn once if a resumed checkpoint holds configuration unlike the run's."""
    for note in report.skipped:
        logger.debug("Resume from %s: %s.", directory, note)
    if not report.differing:
        return
    logger.warning(
        "Resuming from %s: the checkpoint's parameters and prescribed forcing "
        "differ from this run's configuration at:\n%s\nThe run continues with "
        "the CHECKPOINT's values, because a resume is the same run carried on "
        "(and stays bit-identical to the uninterrupted one); the configured "
        "values are not used. To run with the configured values, start a new "
        "run from this state by passing it as initial_condition "
        "(coupled_run.initial_condition=%s) with a different output directory.",
        directory, _differing_lines(report), directory,
    )
