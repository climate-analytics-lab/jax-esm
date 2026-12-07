"""The JCM atmosphere as a JEM :class:`~jem.base.component.Component`.

:class:`JCMComponent` wraps a :class:`jcm.model.Model` rather than
monkey-patching methods onto it, so the atmosphere JEM drives is the same
object the user configured and nothing in JCM has to know JEM exists.

Three things this wrapper exists to get right:

**The physics carry is threaded.** JCM's operator-split integration keeps
cross-step physics state — sub-cycled radiation, prior-step TKE, the
tendencies a term hands to the next step — in a carry that
:meth:`jcm.model.Model.run_from_state_with_carry` takes in and hands back.
Dropping it between coupling steps resets that memory once per coupling
interval, which is a silent, systematic error in the coupled run. So it
lives in the component carry under ``"physics"`` and is passed straight
back in. Its pytree structure is identical before and after a step, which
is what lets the whole coupled step scan; it contains integer and boolean
leaves, so it must never be cast wholesale to a float dtype.

**The forcing an exchanger writes is a plain array.** With
``forcing=from_file`` jax-gcm builds the surface boundary conditions as
:class:`jcm.forcing.TimeSeries` leaves — three pytree leaves each — which
the model slices by date on every internal timestep. An exchanger writes a
single ``(ix, il)`` array into those same fields, so a carry that held a
time series on the way in holds a bare array on the way out: a change of
pytree structure that ``lax.scan`` cannot carry, and that the coupler
refuses. :meth:`~jem.components.jcm.component.JCMComponent.set_exchanged_forcing` names the fields the coupled model
supplies, and :meth:`~jem.components.jcm.component.JCMComponent.initialize` collapses exactly those to the
climatology at the run's start date. The carry's ``"forcing"`` section
therefore has, from ``initialize()`` onward, the structure an exchange
preserves; every field no component supplies keeps its time series and
goes on being sliced by jax-gcm, one step at a time.

**Nothing integrates at initialization.** :meth:`~jem.components.jcm.component.JCMComponent.initialize` builds the
initial pytrees with :meth:`jcm.model.Model.bootstrap_state` and a
structural template of the diagnostics dict. Running a whole coupling
interval just to discover the shape of the diagnostics to store would cost a
full model step per run and start the atmosphere one interval ahead of the
coupler's clock.

Every JCM *attribute* this wrapper touches is public at the pinned revision
(``jem.components.jcm.contract``): the whole surface exchange, wind included,
comes from the published ``diagnostics["surface_exchange"]`` struct (see
``jem.components.jcm.exchange_fields``), so nothing here reaches into a
physics package's private diagnostics. That is why the initial state comes
from ``bootstrap_state``'s return value and a stacked prediction is repaired
with ``ModelPredictions.with_context``: an adapter that reached into JCM's
internals would break on a JCM refactor that broke nothing else.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Iterable
from typing import Any

import jax
import jax.numpy as jnp
import jax_datetime as jdt
import jcm.constants as jcm_constants
import numpy as np
import tree_math
import xarray as xr
from jcm.date import DateData
from jcm.forcing import ForcingData, TimeSeries, default_forcing
from jcm.model import Model
from jcm.physics.surface.speedy_surface_flux import SEA_ICE_FREEZING_TEMPERATURE
from jcm.physics.surface.surface_exchange import SURFACE_EXCHANGE_KEY
from jcm.physics_interface import POST_PHYSICS_STATE_KEY
from jcm.predictions import ModelPredictions

from jem.base.component import (
    Carry,
    CouplingTime,
    Diagnostics,
    TimeAxis,
    role_attrs,
)
from jem.components.jcm import exchange_fields
from jem.components.slab.grid import in_working_precision

logger = logging.getLogger(__name__)

#: Fields of :class:`jcm.forcing.ForcingData` that a coupled run's exchangers
#: write -- the surface boundary conditions an uncoupled JCM run prescribes
#: and a coupled one receives from the surface components (see
#: :func:`jem.exchangers.default_exchanges`). Where one of these appears in
#: JCM's own output dataset it is tagged ``jem_role = "forcing"``, so the
#: atmosphere's output can be queried for its forcing the same way every
#: other component's can. The rest of JCM's variables are left untagged:
#: those names are JCM's, and the roles of its diagnostics are not JEM's to
#: assert.
#:
#: This is the *standard* set, and it is used for output tagging only. Which
#: of these a given run actually receives depends on which surface components
#: it was built with, so the set that decides the carry's structure is the one
#: passed to :meth:`JCMComponent.set_exchanged_forcing`.
FORCING_VARIABLE_NAMES = (
    "sea_surface_temperature",
    "sice_am",
    "sea_ice_temperature",
    "stl_am",
    "snowc_am",
    "soilw_am",
)


@tree_math.struct
class JCMDerived:
    """What the atmosphere publishes for the other components to read.

    ``physics`` is JCM's own per-step diagnostics dict, carried through
    opaquely so an exchanger can reach any field JCM computes without this
    module having to enumerate them; its keys depend on which physics terms
    the model was built with. The named fields are the surface exchange in
    JEM's conventions (see
    :class:`~jem.components.jcm.exchange_fields.SurfaceExchange`).

    The unprefixed fluxes are grid-cell means over land and sea; the
    ``sea_*`` ones are over the sea part of the cell alone, which is what an
    ocean takes (see :mod:`jem.components.jcm.exchange_fields`).
    ``land_evaporation`` is the evaporation over the land part, the land
    tile, which a land component's soil supplies, and ``land_total_heat_flux``
    is the net heat flux over that same part (positive upward, ``W m-2``),
    which a land component that integrates the land temperature takes as
    its forcing. The surface radiation, wind
    speed, normalised surface pressure, the air over the sea part and the
    precipitation by phase (``rainfall``, ``snowfall``) are what a sea ice
    that solves its own surface energy balance reads.
    ``sea_fraction`` is the sea part, ``1 - fmask`` of the atmosphere's terrain
    (the fraction SPEEDY's sea tile covers): a regridder weights the
    ``sea_*`` fields by it, so an ocean cell on another grid takes nothing
    from an atmosphere cell with no sea in it
    (:func:`jem.exchangers.regrid_weighted`).

    ``total_freshwater_flux`` is ``evaporation - precipitation`` and
    ``sea_total_freshwater_flux`` is ``sea_evaporation - precipitation``:
    positive upward, ``kg m-2 s-1``. They are stored rather than recomputed
    by each exchanger because that is the quantity an ocean takes, and one
    definition of the sign is safer than several.
    """

    physics: Any
    total_heat_flux: jnp.ndarray
    total_freshwater_flux: jnp.ndarray
    evaporation: jnp.ndarray
    precipitation: jnp.ndarray
    eastward_wind_stress: jnp.ndarray
    northward_wind_stress: jnp.ndarray
    u0: jnp.ndarray
    v0: jnp.ndarray
    sea_total_heat_flux: jnp.ndarray
    sea_total_freshwater_flux: jnp.ndarray
    sea_evaporation: jnp.ndarray
    sea_eastward_wind_stress: jnp.ndarray
    sea_northward_wind_stress: jnp.ndarray
    sea_fraction: jnp.ndarray
    land_evaporation: jnp.ndarray
    land_total_heat_flux: jnp.ndarray
    downward_shortwave_flux: jnp.ndarray
    downward_longwave_flux: jnp.ndarray
    wind_speed: jnp.ndarray
    normalized_surface_pressure: jnp.ndarray
    sea_air_temperature: jnp.ndarray
    sea_air_specific_humidity: jnp.ndarray
    rainfall: jnp.ndarray
    snowfall: jnp.ndarray

    @classmethod
    def zeros(cls, shape, physics, **overrides):
        """Zero-filled derived fields on a ``shape`` horizontal grid.

        Parameters
        ----------
        shape : tuple of int
            Horizontal nodal shape ``(ix, il)``.
        physics : Any
            Structural template for the opaque ``physics`` passthrough; it
            must have the pytree structure, shapes and dtypes a real step
            produces, or the coupled ``lax.scan`` rejects the carry after
            the first step.
        **overrides
            Named fields to use instead of zeros.

        """
        fields = {
            name: overrides.get(name, jnp.zeros(shape))
            for name in (
                "total_heat_flux",
                "total_freshwater_flux",
                "evaporation",
                "precipitation",
                "eastward_wind_stress",
                "northward_wind_stress",
                "u0",
                "v0",
                "sea_total_heat_flux",
                "sea_total_freshwater_flux",
                "sea_evaporation",
                "sea_eastward_wind_stress",
                "sea_northward_wind_stress",
                "sea_fraction",
                "land_evaporation",
                "land_total_heat_flux",
                "downward_shortwave_flux",
                "downward_longwave_flux",
                "wind_speed",
                "normalized_surface_pressure",
                "sea_air_temperature",
                "sea_air_specific_humidity",
                "rainfall",
                "snowfall",
            )
        }
        return cls(physics, **fields)


def _with_model_context(predictions: ModelPredictions,
                        model: Model) -> ModelPredictions:
    """Re-attach the coords/physics/dycore a pytree round-trip dropped.

    ``ModelPredictions`` is registered as a pytree whose only children are
    the raw prediction arrays, so everything JEM's ``lax.scan`` hands back
    has ``coords``, ``physics`` and ``dycore`` set to ``None`` and cannot
    serialize itself. ``ModelPredictions.with_context(model)`` is jax-gcm's
    own spelling of the repair; the model-bound form is used rather than the
    ``(coords, physics)`` one so that the dycore -- which owns the
    trajectory-to-Dataset conversion for non-separable grids -- comes along
    with them. The one-line wrapper earns its place by putting that reason
    next to JEM's ``lax.scan``, which is what creates the need.

    One visible consequence: the dataset's ``jcm_prov_params`` global
    attribute gains jax-gcm's ``parameters_rederived_from_live_context``
    note (and therefore a different ``jcm_prov_params_sha``). That is
    accurate and wanted. A coupled trajectory is traced once and scanned, so
    the parameters recorded here really are read from the live physics
    afterwards rather than captured at trace time, and a reader of a coupled
    atmosphere file should be told so rather than be shown a provenance
    record that claims more than it knows.
    """
    return predictions.with_context(model)


def _diagnostics_template(model: Model) -> Any:
    """Structural template matching one step's saved physics diagnostics.

    Built from ``Physics.get_empty_data(coords)``, minus the two entries that
    stay in the integration carry but are never saved: the ``_sampler_state``
    snapshot and the cloud schemes' post-physics anchor
    (``POST_PHYSICS_STATE_KEY``; jax-gcm strips both, as
    ``jcm.model._UNSAVED_CARRY_SLOTS``). That lets :meth:`JCMComponent.initialize` seed
    ``JCMDerived.physics`` with the exact structure, shapes and dtypes step 1
    will produce without integrating a step to find out.

    Only the **inexact** (float) leaves are cast to the default float dtype
    (float64 under ``jax_enable_x64``, else float32): JCM's averaged output
    path (``jcm.model._averaged_outer_step``) means every inexact leaf but
    keeps an integer or boolean diagnostic (a convection type flag, a
    cloud-top switch) at its own dtype, which ``get_empty_data`` already
    reports.

    A mismatch would surface as a ``lax.scan`` carry-structure error on the
    first coupled step, so it is checked directly by the component's tests
    rather than assumed.
    """
    template = model.physics.get_empty_data(model.coords)
    unsaved = {"_sampler_state", POST_PHYSICS_STATE_KEY}
    template = {k: v for k, v in template.items() if k not in unsaved}
    return jax.tree.map(
        lambda leaf: (
            jnp.zeros_like(leaf, dtype=float)
            if jnp.issubdtype(leaf.dtype, jnp.inexact)
            else jnp.zeros_like(leaf)
        ),
        template,
    )


def _forcing_field_names() -> frozenset[str]:
    """Return the field names of :class:`jcm.forcing.ForcingData`.

    Read from the struct rather than listed here, so a jax-gcm release that
    adds a boundary condition needs no change on this side for it to be
    nameable as an exchanged field.
    """
    return frozenset(field.name for field in dataclasses.fields(ForcingData))


def _collapse_exchanged_forcing(
    forcing: ForcingData,
    names: tuple[str, ...],
    date: jdt.Datetime,
) -> ForcingData:
    """Return ``forcing`` with the ``names`` fields taken at ``date``.

    The named fields are the ones a coupled run's exchangers overwrite every
    coupling step. Left as :class:`jcm.forcing.TimeSeries` leaves they would
    make the atmosphere's carry change pytree structure the first time an
    exchanger wrote a plain array into one, which ``lax.scan`` cannot carry;
    collapsed here they are the ``(ix, il)`` arrays an exchange writes, and
    the structure is the same before and after.

    The value they are collapsed *to* is the climatology at ``date``, which
    is what the atmosphere would have seen at that date in an uncoupled run.
    It survives only until the first exchange under the default workflow
    (``exchange`` runs before ``atm``), and is what the atmosphere integrates
    its first step on under a workflow that steps the atmosphere first.

    Only the named fields are taken from the slice: everything else --
    including :attr:`~jcm.forcing.ForcingData.solar`, which
    :meth:`~jcm.forcing.ForcingData.select` fills in as a by-product -- is
    left exactly as jax-gcm built it, because jax-gcm slices the forcing
    again on every internal timestep and is the right place for that to
    happen.

    Parameters
    ----------
    forcing : jcm.forcing.ForcingData
        The boundary conditions as jax-gcm built them.
    names : tuple of str
        Fields of ``ForcingData`` the coupled model supplies.
    date : jax_datetime.Datetime
        The run's start date.

    Returns
    -------
    jcm.forcing.ForcingData

    """
    if not names:
        return forcing
    at_date = forcing.select(DateData.set_date(date))
    values = {}
    for name in names:
        value = getattr(at_date, name)
        if value is None:
            value = _seed_absent_forcing(at_date, name)
        values[name] = value
    # ``tree_math.struct`` generates ``replace`` at runtime, so mypy cannot
    # see it on the struct.
    return forcing.replace(**values)  # type: ignore[no-any-return]


def _seed_absent_forcing(forcing: ForcingData, name: str) -> jnp.ndarray:
    """Seed an exchanged field that jax-gcm leaves ``None`` without a coupler.

    An optional field is ``None`` in an uncoupled run, and the carry needs an
    array there from the start, or its structure would change at the first
    exchange. The seed is what the atmosphere uses in the field's absence,
    so the first step is the uncoupled one: for the sea-ice temperature, the
    SST capped at SPEEDY's saline freezing point
    (``SEA_ICE_FREEZING_TEMPERATURE``, ``sstfr``).

    Raises
    ------
    ValueError
        For a field with no known stand-in.

    """
    if name == "sea_ice_temperature":
        return jnp.minimum(
            jnp.asarray(forcing.sea_surface_temperature),
            SEA_ICE_FREEZING_TEMPERATURE)
    raise ValueError(
        f"jcm.forcing.ForcingData.{name} is None in this atmosphere's forcing, "
        "and JAX-ESM has no stand-in to seed it with before the first exchange. "
        "Build the forcing with that field set."
    )


def _collapse_save_axis(leaf: jnp.ndarray) -> jnp.ndarray:
    """Merge a stacked leaf's ``(coupling step, save)`` axes into one time axis.

    Each coupled step runs JCM for exactly one save interval, so every
    *per-record* leaf the coupler stacks is ``(iterations, 1, ...)``; JCM's
    own serialization wants a single leading time axis.

    A leaf that was already scalar per step -- ``time_cell_method``, set once
    from the constant ``output_averages`` every ``JCMComponent.step`` passes
    -- gains only the coupler's own leading axis, so it comes back
    ``(iterations,)`` rather than ``(iterations, 1)``. It is collapsed to
    that first (and, being constant for the run, only distinct) value here,
    because ``ModelPredictions.time_labels``/``to_xarray`` read it with a
    bare ``bool(...)`` and reject an array of more than one element.
    """
    ndim = getattr(leaf, "ndim", 0)
    if ndim < 2:
        return leaf[0] if ndim == 1 else leaf
    return leaf.reshape((-1, *leaf.shape[2:]))


class JCMComponent:
    """The JCM atmosphere, driven one coupling timestep at a time.

    Satisfies :class:`~jem.base.component.Component`,
    :class:`~jem.base.component.SupportsBind`,
    :class:`~jem.base.component.SupportsXarray` and
    :class:`~jem.base.component.SupportsClockReset`.

    Parameters
    ----------
    model : jcm.model.Model
        A fully configured JCM model. Its ``start_time`` must match the
        coupler's; :meth:`bind` checks that.
    forcing : jcm.forcing.ForcingData, optional
        Boundary conditions for the atmosphere. Defaults to JCM's
        :func:`~jcm.forcing.default_forcing` (prescribed SSTs) on the
        model's grid. It lives in the carry, not on ``self``, because
        exchangers overwrite parts of it (the SST an ocean component
        computes) every coupling step.
    initial_state : jcm.physics_interface.PhysicsState, optional
        The atmosphere's initial condition, as
        :meth:`jcm.model.Model.bootstrap_state` takes it: a gridpoint
        ``PhysicsState`` (an ERA5 analysis from
        ``jcm.initial_states.era5_state``, a ``jw_state``...) or a
        dycore-native state (a warm start from
        ``jcm.initial_states.checkpoint_state``). Default ``None``: jax-gcm's
        own default, an isothermal atmosphere at rest. ``jem.runners.build_atmosphere`` sets it
        from the ``atmosphere.init`` config group.
    initial_physics_state : optional
        The cross-step physics carry to start from, for a warm start that
        restores a donor run's carry along with its state (what
        ``checkpoint_state`` returns as its second value). Default ``None``:
        a fresh carry, which is what every other initial condition means.
    exchanged_forcing : iterable of str, optional
        Names of ``forcing`` fields the coupled model supplies -- the ones
        an exchanger writes into ``atm.forcing`` every coupling step. They
        are collapsed to plain per-step arrays by :meth:`initialize` so the
        carry's structure survives the first exchange; see
        :meth:`set_exchanged_forcing`, which is how
        :func:`jem.runners.build_coupler` sets them from the coupling table
        once the exchangers are known. Empty by default: an atmosphere no
        exchanger writes to keeps every boundary condition exactly as
        jax-gcm built it.

    Attributes
    ----------
    name : str
        ``"atm"``.

    """

    name = "atm"

    def __init__(
        self,
        model: Model,
        *,
        forcing: ForcingData | None = None,
        exchanged_forcing: Iterable[str] = (),
        initial_state: Any = None,
        initial_physics_state: Any = None,
    ) -> None:
        """Wrap ``model``; see the class docstring for the parameters."""
        self.model = model
        self.initial_state = initial_state
        self.initial_physics_state = initial_physics_state
        self.forcing = (forcing if forcing is not None
                        else default_forcing(model.coords.horizontal))
        self._exchanged_forcing: tuple[str, ...] = ()
        self.set_exchanged_forcing(exchanged_forcing)
        # Horizontal nodal shape (ix, il); the leading axis of
        # ``coords.nodal_shape`` is the vertical.
        self.nodal_shape = tuple(model.coords.nodal_shape[1:])
        # Coupling interval in days, as a Python float. Static on purpose:
        # ``run_from_state_with_carry`` takes ``save_interval`` and
        # ``total_time`` as static arguments of a jit, so they cannot be
        # traced values. ``None`` until bind() has run.
        self._coupling_days: float | None = None

    @functools.cached_property
    def publishes_land_evaporation(self) -> bool:
        """Whether the physics publishes its evaporation over the land part.

        Read off the structural diagnostics template, so nothing is
        integrated. A land component needs it
        (:func:`jem.exchangers.default_exchanges` checks).
        """
        exchange = _diagnostics_template(self.model).get(SURFACE_EXCHANGE_KEY)
        return exchange is not None and exchange_fields.publishes_land_evaporation(
            exchange)

    @functools.cached_property
    def integrates_land_temperature(self) -> bool:
        """Whether the atmosphere's own physics evolves the land temperature.

        True when any term of the model's physics carries a ``land_model``
        other than ``"prescribed"``: SPEEDY's slab land (``"slab"``, the
        default of its surface-flux term) or ECHAM's SLIM (``"slim"``). The
        land temperature the atmosphere sees is then its own prognostic one,
        and a land component that also integrates a land temperature would
        be a second slab on the same surface, which
        :func:`jem.exchangers.check_land_coupling` refuses. Read off the
        physics' static term attributes, so nothing is integrated; False for
        a physics with no term that has a ``land_model`` at all.
        """
        terms = getattr(self.model.physics, "terms", ())
        return any(
            getattr(term, "land_model", "prescribed") != "prescribed"
            for term in terms)

    @functools.cached_property
    def publishes_sea_tiles(self) -> bool:
        """Whether the physics publishes its fluxes over the sea part.

        Read off the structural diagnostics template, like
        :attr:`publishes_land_evaporation`. A thermodynamic sea ice needs them
        (:func:`jem.exchangers.default_exchanges` checks).
        """
        exchange = _diagnostics_template(self.model).get(SURFACE_EXCHANGE_KEY)
        return exchange is not None and exchange_fields.publishes_sea_tiles(exchange)

    @property
    def sea_fraction(self) -> jnp.ndarray:
        """The sea part of each cell, ``1 - terrain.fmask``, on ``nodal_shape``.

        In the working precision of the process, whatever dtype the terrain
        holds its mask in. That dtype is jax-gcm's and the terrain file's (and
        what a file decodes to changes between xarray versions), while this
        field is a leaf of the carry and a factor in the sea tile's fluxes: a
        float32 mask kept as it is under ``jax_enable_x64`` would be the one
        single-precision leaf of a double-precision atmosphere.
        """
        fmask = in_working_precision(self.model.terrain.fmask)
        return 1.0 - fmask.reshape(self.nodal_shape)

    @property
    def exchanged_forcing(self) -> tuple[str, ...]:
        """Forcing fields the coupled model supplies, in the order declared."""
        return self._exchanged_forcing

    @property
    def time_varying_forcing(self) -> tuple[str, ...]:
        """Forcing fields jax-gcm built as time series, in ``ForcingData`` order.

        These are the fields that carry three pytree leaves rather than one,
        and so the ones that have to be named to
        :meth:`set_exchanged_forcing` if a coupler is going to write to them.
        A caller that cannot read its coupling off a table -- a hand-written
        exchanger -- uses this to check what it has to declare.

        Top-level fields only: a boundary condition jax-gcm keeps inside a
        mapping (prescribed emissions, oxidants) is not a field an exchange
        spec can address, so it is not reported here.

        Returns
        -------
        tuple[str, ...]

        """
        return tuple(
            field.name for field in dataclasses.fields(self.forcing)
            if isinstance(getattr(self.forcing, field.name), TimeSeries)
        )

    def set_exchanged_forcing(self, names: Iterable[str]) -> None:
        """Declare which forcing fields an exchanger writes every coupling step.

        A coupled atmosphere does not prescribe the surface it stands on --
        the surface components do -- so the fields named here stop being
        boundary conditions the atmosphere reads from a file and become
        per-step values it is handed. :meth:`~jem.components.jcm.component.JCMComponent.initialize` collapses them to
        the climatology at the run's start date, which is what gives the
        carry's ``"forcing"`` section the same pytree structure before and
        after an exchange. Fields that are *not* named keep whatever jax-gcm
        built them as: a :class:`jcm.forcing.TimeSeries` stays a time series
        and goes on being sliced per internal timestep, so an unexchanged
        climatology -- the land surface in a run without a land model -- still
        varies through the year.

        Which fields those are is a property of the coupled model, not of the
        atmosphere, which is why it is set from outside rather than assumed
        here: an aquaplanet with no land model must keep the file's land
        climatology, while :func:`jem.runners.build_coupler` derives the set
        from the coupling table it just built
        (:func:`jem.exchangers.exchanged_fields`).

        Call it before :meth:`initialize`; the carry is built there, so a
        later change does not reach a carry already made.

        Parameters
        ----------
        names : iterable of str
            Field names of :class:`jcm.forcing.ForcingData`. Duplicates
            are collapsed; an empty iterable clears the declaration.

        Raises
        ------
        ValueError
            If a name is not a field of ``ForcingData``. Raised here, while
            the model is being built, rather than as a ``TypeError`` from
            ``replace()`` inside the traced coupled step.

        """
        declared = tuple(dict.fromkeys(names))
        known = _forcing_field_names()
        unknown = [name for name in declared if name not in known]
        if unknown:
            raise ValueError(
                f"{type(self).__name__} {self.name!r}: exchanged_forcing names "
                f"{', '.join(repr(name) for name in unknown)}, which "
                "jcm.forcing.ForcingData does not have -- so no exchanger can "
                f"write to '{self.name}.forcing.<that name>' either. "
                f"ForcingData's fields are {sorted(known)!r}."
            )
        self._exchanged_forcing = declared

    def bind(
        self,
        *,
        coupling_timestep: jdt.Timedelta,
        start_date: jdt.Datetime,
    ) -> None:
        """Adopt the coupler's clock, or refuse if the model disagrees with it.

        Parameters
        ----------
        coupling_timestep : jax_datetime.Timedelta
            The coupled model's timestep. It must be an exact multiple of
            the model's own timestep, because JCM advances by whole
            timesteps and a coupling interval that is not a multiple of one
            would silently be rounded.
        start_date : jax_datetime.Datetime
            The run's start date; must equal ``model.start_time``.

        Raises
        ------
        ValueError
            If the timestep does not divide, or the start date differs. The
            message names both values: a mismatch here means the atmosphere
            would date its own forcing and output differently from every
            other component. Also if the component is already bound to a
            different coupling timestep (binding it again to the same clock
            is a no-op).

        """
        if start_date != self.model.start_time:
            raise ValueError(
                f"Start-date mismatch: the coupler starts at {start_date!r}"
                f" but {self.name!r} was built with"
                f" {self.model.start_time!r}. Rebuild the model with"
                " start_time=<coupler start date>."
            )
        model_seconds = int(self.model.dt_si.to_timedelta().total_seconds())
        model_timestep = jdt.to_timedelta(model_seconds, "second")
        # Whole seconds, as Python integers: a `jdt.Timedelta` is integer
        # backed, but dividing two of them gives a float32, in which most
        # sub-daily fractions of a day (one hour is 1/24) are inexact enough
        # for jax-gcm to refuse the interval as not a whole number of seconds.
        coupling_seconds = int(np.asarray(coupling_timestep.days)) * 86400 + int(
            np.asarray(coupling_timestep.seconds)
        )
        if coupling_seconds < model_seconds or coupling_seconds % model_seconds:
            raise ValueError(
                f"Coupling timestep {coupling_timestep!r} is not a whole"
                f" multiple of {self.name!r}'s model timestep"
                f" {model_timestep!r}."
            )
        coupling_days = coupling_seconds / 86400
        if self._coupling_days is not None and coupling_days != self._coupling_days:
            # One instance belongs to one coupled model: `step` advances the
            # atmosphere by `_coupling_days`, so a second coupler with another
            # timestep would silently desynchronise the first coupler's runs
            # from its own step counter.
            raise ValueError(
                f"{type(self).__name__} {self.name!r} is already bound to a "
                f"coupling timestep of {self._coupling_days:g} days and cannot "
                f"also be bound to {coupling_days:g} days. Build a separate "
                "instance per coupled model."
            )
        self._coupling_days = coupling_days

    def initialize(self) -> Carry:
        """Build the initial carry without integrating the model.

        The ``"forcing"`` entry is the boundary conditions this component was
        built with, with the fields :meth:`~jem.components.jcm.component.JCMComponent.set_exchanged_forcing` names
        collapsed to their value at the model's start date. That collapse is
        what fixes the carry's pytree structure: an exchanger writes a plain
        ``(ix, il)`` array into each of those fields every coupling step, and
        a ``lax.scan`` carry may not change structure between steps.

        Returns
        -------
        dict
            ``{"state": dycore state, "physics": cross-step physics carry,
            "time": jcm's own clock, "step": jcm's own step counter,
            "derived": JCMDerived, "forcing": ForcingData}``.

        """
        dycore_state, physics_carry = self.model.bootstrap_state(self.initial_state)
        if self.initial_physics_state is not None:
            physics_carry = self.initial_physics_state
        template = _diagnostics_template(self.model)
        exchange = template.get(SURFACE_EXCHANGE_KEY)
        if exchange is not None and not exchange_fields.publishes_sea_tiles(exchange):
            logger.warning(
                "%s: the atmosphere's physics publishes no sea-tile fluxes, so "
                "its sea_* fields are the grid-cell means and an ocean on a "
                "partly-land cell also receives the land part's flux "
                "(docs/source/design/exchange.md).", self.name)
        return {
            "state": dycore_state,
            "physics": physics_carry,
            "time": self.model.start_time,
            "step": jnp.int32(0),
            "derived": JCMDerived.zeros(
                self.nodal_shape, template, sea_fraction=self.sea_fraction,
                **self._initial_surface_state(dycore_state)),
            "forcing": _collapse_exchanged_forcing(
                self.forcing,
                self._exchanged_forcing,
                self.model.start_time,
            ),
        }

    def _initial_surface_state(self, dycore_state: Any) -> dict[str, jnp.ndarray]:
        """Return the state fields of ``derived`` before the first step.

        Under the standard workflow the exchange runs before the components,
        so on the first coupling step the other components are handed this
        seed. Its fluxes are zero: no flux has been computed. A state field
        of zero is no state at all, though -- a sea ice's bulk formula would
        see air at 0 K and 0 Pa -- so the state fields are the initial
        atmosphere's own, read off its dycore state: the lowest model level's
        temperature, humidity and wind speed and the surface pressure. The
        incident longwave is the black-body flux of that level, an optically
        thick near-surface sky; no sunlight has been computed, so the
        shortwave stays zero. From the first step on, every field is the one
        the physics published.
        """
        state = self.model.dycore.to_physics_state(dycore_state)

        def lowest(field: jnp.ndarray) -> jnp.ndarray:
            return jnp.asarray(field[-1]).reshape(self.nodal_shape)

        air_temperature = lowest(state.temperature)
        return {
            "sea_air_temperature": air_temperature,
            "sea_air_specific_humidity": lowest(state.specific_humidity),
            "wind_speed": jnp.hypot(lowest(state.u_wind), lowest(state.v_wind)),
            "normalized_surface_pressure": jnp.asarray(
                state.normalized_surface_pressure).reshape(self.nodal_shape),
            "downward_longwave_flux": jcm_constants.sbc * air_temperature**4,
        }

    def step(self, carry: Carry, time: CouplingTime) -> tuple[Carry, Diagnostics]:
        """Advance the atmosphere by one coupling timestep.

        Parameters
        ----------
        carry : dict
            The carry :meth:`initialize` produced, as last returned.
        time : jem.base.component.CouplingTime
            The coupler's clock for this step.

        Returns
        -------
        tuple
            The new carry and JCM's :class:`~jcm.predictions.ModelPredictions`
            for the interval. The predictions object is returned whole so
            the coupler can stack it and :meth:`to_xarray` can hand it back
            to JCM's own serialization.

        Raises
        ------
        RuntimeError
            If the component has not been bound to a coupler clock.

        """
        if self._coupling_days is None:
            raise RuntimeError(
                f"{type(self).__name__} {self.name!r} has no coupling"
                " timestep: register it with a Coupler (which calls bind())"
                " before stepping it."
            )
        self._report_clock_drift(carry["time"], time)

        run_state, predictions = self.model.run_from_state_with_carry(
            initial_state=carry["state"],
            forcing=carry["forcing"],
            save_interval=self._coupling_days,
            total_time=self._coupling_days,
            output_averages=True,
            initial_physics_state=carry["physics"],
            initial_time=carry["time"],
            initial_step=carry["step"],
        )
        # One coupling step is exactly one save interval, so the saved
        # trajectory has a length-1 leading axis; the derived fields are
        # per-step maps, not trajectories.
        diagnostics = jax.tree.map(lambda leaf: leaf[0], predictions.physics)
        exchange = exchange_fields.from_diagnostics(
            diagnostics, nodal_shape=self.nodal_shape)
        # ``tree_math.struct`` builds the dataclass at runtime, so mypy
        # cannot see the generated __init__ signature.
        derived = JCMDerived(  # type: ignore[call-arg]
            diagnostics,
            total_heat_flux=exchange.total_heat_flux,
            total_freshwater_flux=exchange.evaporation - exchange.precipitation,
            evaporation=exchange.evaporation,
            precipitation=exchange.precipitation,
            eastward_wind_stress=exchange.eastward_wind_stress,
            northward_wind_stress=exchange.northward_wind_stress,
            u0=exchange.u0,
            v0=exchange.v0,
            sea_total_heat_flux=exchange.sea_total_heat_flux,
            sea_total_freshwater_flux=(
                exchange.sea_evaporation - exchange.precipitation),
            sea_evaporation=exchange.sea_evaporation,
            sea_eastward_wind_stress=exchange.sea_eastward_wind_stress,
            sea_northward_wind_stress=exchange.sea_northward_wind_stress,
            sea_fraction=self.sea_fraction,
            land_evaporation=exchange.land_evaporation,
            land_total_heat_flux=exchange.land_total_heat_flux,
            downward_shortwave_flux=exchange.downward_shortwave_flux,
            downward_longwave_flux=exchange.downward_longwave_flux,
            wind_speed=exchange.wind_speed,
            normalized_surface_pressure=exchange.normalized_surface_pressure,
            sea_air_temperature=exchange.sea_air_temperature,
            sea_air_specific_humidity=exchange.sea_air_specific_humidity,
            rainfall=exchange.rainfall,
            snowfall=exchange.snowfall,
        )
        return (
            {
                "state": run_state.dynamics,
                "physics": run_state.physics,
                "time": run_state.time,
                "step": run_state.step,
                "derived": derived,
                "forcing": carry["forcing"],
            },
            predictions,
        )

    def restart_clock(self, carry: Carry) -> Carry:
        """Return ``carry`` with JCM's own clock back at the model's start time.

        (:class:`~jem.base.component.SupportsClockReset`.) A carry taken from
        a run with another start date holds that run's ``time`` and ``step``,
        which :meth:`step` would feed to JCM as ``initial_time`` and
        ``initial_step`` -- dating the forcing and the seasonal cycle by the
        old start and tripping the clock-drift check against the coupler's.

        This is jax-gcm's own convention for importing a state as an initial
        condition (``load_checkpoint(..., as_initial_condition=True)``): the
        exact clock goes back to the model's ``start_time`` and the step to 0
        -- the pair :meth:`initialize` builds, and the only pair
        :meth:`jcm.model.Model.restore_state` accepts, since JCM requires
        ``time == start_time + step * timestep`` -- and the dycore's native
        elapsed-seconds counter goes back to zero, as
        ``Model._at_fresh_clock`` does for a fresh run, so that no second
        clock keeps counting from the donor's offset. ``bind`` has already
        checked ``model.start_time`` against the coupler's start date, so
        "the model's start" is the coupler's.

        Everything else is kept: the dynamical state, the cross-step physics
        carry (radiation sub-cycle caches, prior-step TKE -- as jax-gcm's own
        initial-condition mode keeps it), the diagnostics other components
        read, and the forcing. A ``forcing`` field an exchanger supplies keeps
        the donor's last exchanged value until the first exchange overwrites
        it, which is what a carry that came from a running model holds; a
        time-varying boundary condition no exchanger supplies is a
        :class:`jcm.forcing.TimeSeries` that JCM slices by date every step, so
        it follows the new start date on its own.

        Parameters
        ----------
        carry : dict
            An atmosphere carry, from :meth:`initialize`, a step or a
            checkpoint.

        Returns
        -------
        dict
            A new carry with the same structure, shapes and dtypes.

        """
        dycore = self.model.dycore
        state = carry["state"]
        native_elapsed = dycore.sim_time(state)
        if native_elapsed is not None:
            state = dycore.with_sim_time(state, jnp.zeros_like(native_elapsed))
        return {
            **carry,
            "state": state,
            "time": self.model.start_time,
            "step": jnp.int32(0),
        }

    def to_xarray(self, diagnostics: Diagnostics, time: TimeAxis) -> xr.Dataset:
        """Serialize the stacked per-step predictions through JCM.

        Parameters
        ----------
        diagnostics : jcm.predictions.ModelPredictions
            The per-step predictions stacked by the coupler, so every leaf
            carries a ``(iterations, 1, ...)`` pair of leading axes.
        time : jem.base.component.TimeAxis
            The coupler's time axis, used to check the record count.

        Returns
        -------
        xarray.Dataset
            Whatever JCM's own ``ModelPredictions.to_xarray`` produces.

        Notes
        -----
        Every variable in the dataset is JCM's, named as JCM names it, so the
        ``forcing_`` prefix the other components use is deliberately not
        applied here -- renaming JCM's output would make a coupled run's
        atmosphere files disagree with an uncoupled run's. The variables that
        *are* recognisably the surface forcing an exchanger writes
        (:data:`FORCING_VARIABLE_NAMES`) are marked with the ``jem_role``
        attribute where they appear; everything else is left untagged rather
        than guessed at, because JCM owns those names and their meaning.

        The ``time`` coordinate and ``time_bounds`` are JCM's own: each
        averaged record labelled at its interval's **midpoint**
        (``datetime64[ms]``). ``TimeAxis.datetimes`` gives every other
        component the same labels, so their datasets merge with the
        atmosphere's on one time axis.

        """
        collapsed = jax.tree.map(_collapse_save_axis, diagnostics)
        predictions = _with_model_context(collapsed, self.model)
        n_records = int(jnp.shape(predictions.times)[0])
        if len(time) != n_records:
            raise ValueError(
                f"{self.name!r} produced {n_records} output records but the"
                f" coupler's time axis has {len(time)}; the diagnostics"
                " passed here are not the ones this run produced."
            )
        dataset: xr.Dataset = predictions.to_xarray()
        for name in FORCING_VARIABLE_NAMES:
            if name in dataset.variables:
                # A fresh dict: xarray keeps the one it is handed, and the
                # attrs on JCM's variable are JCM's to own.
                dataset[name].attrs = {
                    **dataset[name].attrs, **role_attrs("forcing")
                }
        return dataset

    def _report_clock_drift(self, carry_time: jdt.Datetime, time: CouplingTime) -> None:
        """Log at ERROR if the carry's own clock has left the coupler's.

        ``carry_time`` is JCM's own clock, threaded through the carry from
        its previous ``run_from_state_with_carry`` and fed back in as
        ``initial_time`` on the next step; it can only disagree with the
        coupler's if the carry did not come from this run: a checkpoint
        restored into a coupler with a different start date, or a carry
        threaded into the wrong component.

        Reported rather than raised, and through ``jax.debug.callback``
        rather than ``checkify``: the check runs inside the coupled
        ``lax.scan``, where a Python exception cannot fire on a traced value
        and where aborting the scan would throw away a run that may still be
        salvageable. The message is loud enough to find in a log.
        """
        name = self.name

        def _report(model_days, model_seconds, coupler_days, coupler_seconds) -> None:
            if int(model_days) != int(coupler_days) or int(model_seconds) != int(
                coupler_seconds
            ):
                logger.error(
                    "%s: model clock (day %d, %d s) disagrees with the"
                    " coupler's (day %d, %d s). The atmosphere will date its"
                    " forcing and output differently from the rest of the"
                    " coupled model.",
                    name, int(model_days), int(model_seconds),
                    int(coupler_days), int(coupler_seconds),
                )

        jax.debug.callback(
            _report,
            carry_time.delta.days, carry_time.delta.seconds,
            time.time.delta.days, time.time.delta.seconds,
        )
