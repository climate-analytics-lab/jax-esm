"""Tests for run provenance capture (:mod:`jem.provenance`)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
import pytest
import xarray as xr
from omegaconf import OmegaConf

import jem.data
from jem import Coupler, driver, provenance, run_chunked
from jem.components.slab import (
    SlabOceanModel,
    SlabSeaiceModel,
)
from jem.components.slab.base import (
    first_present_variable,
    load_monthly_climatology,
    load_static_field,
)
from jem.components.slab.grid import SlabGrid
from jem.components.slab.slab_ocean_model import SlabOceanParameters
from jem.exchangers import default_exchangers
from jem.fluxes import read_rotation_angles
from jem.output import write_chunk
from jem.utils.esmf_regrid import ESMFRegridder
from tests.unit.slab_test_utils import (
    LATITUDE_DEGREES,
    LONGITUDE_DEGREES,
    make_grid,
    monthly_ramp,
    write_climatology,
)

_DATA = Path(jem.data.__file__).parent
DISPLACED_POLE_SCRIP = str(_DATA / "DisplacedPoleGrid.SCRIP.nc")
DISPLACED_POLE_MASK = str(_DATA / "landsea_mask_fraction_DisplacedPoleGrid.nc")
DISPLACED_POLE_WEIGHTS = str(
    _DATA / "weight_algo-conserve_JCM_T31_to_DisplacedPoleGrid.nc")
ROTATED_SCRIP = str(_DATA / "RotatedGaussianLatLon.SCRIP.nc")


def _two_slabs(
    ocean_parameters: SlabOceanParameters | None = None,
    *,
    coupling_timestep: jdt.Timedelta = jdt.to_timedelta(1, "day"),
    start_date: str = "2000-01-01",
) -> Coupler:
    """Build a minimal ocean + seaice coupler with no atmosphere or external data."""
    grid = make_grid()
    components = {
        "ocn": SlabOceanModel(grid, ocean_parameters),
        "seaice": SlabSeaiceModel(grid),
    }
    return Coupler(
        components,
        default_exchangers(components),
        coupling_timestep=coupling_timestep,
        start_date=jdt.to_datetime(start_date),
    )


def _unstarted(monkeypatch) -> None:
    """Put the module in the state of a process in which nothing called ``start_run``."""
    monkeypatch.setattr(provenance, "_state", provenance._empty_state())


@pytest.fixture
def unstarted(monkeypatch):
    _unstarted(monkeypatch)


def test_probe_code_includes_jem():
    code = provenance.probe_code()
    assert "jem" in code
    assert "path" in code["jem"]
    assert "jax" in code and "version" in code["jax"]


def test_probe_environment_fields():
    env = provenance.probe_environment()
    for key in (
        "python",
        "hostname",
        "user",
        "jax_enable_x64",
        "platform",
        "device_kind",
        "device_count",
        "env",
    ):
        assert key in env


def test_describe_input_file_and_hashing(tmp_path, monkeypatch):
    f = tmp_path / "forcing.nc"
    f.write_bytes(b"hello provenance")

    monkeypatch.delenv("JEM_HASH_INPUTS", raising=False)
    monkeypatch.delenv("JCM_HASH_INPUTS", raising=False)
    d = provenance.describe_input(f)
    assert d["size"] == len(b"hello provenance")
    assert "mtime" in d
    assert "sha256" not in d

    expected = hashlib.sha256(b"hello provenance").hexdigest()
    assert provenance.describe_input(f, force_hash=True)["sha256"] == expected

    monkeypatch.setenv("JEM_HASH_INPUTS", "1")
    assert provenance.describe_input(f)["sha256"] == expected

    monkeypatch.delenv("JEM_HASH_INPUTS")
    monkeypatch.setenv("JCM_HASH_INPUTS", "1")
    assert provenance.describe_input(f)["sha256"] == expected


def test_describe_input_missing_file(tmp_path):
    d = provenance.describe_input(tmp_path / "does_not_exist.nc")
    assert d == {"missing": True}


def test_describe_input_checkpoint_directory(tmp_path):
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    (ckpt / "carry.msgpack").write_bytes(b"carry-bytes")
    sub = ckpt / "ocn"
    sub.mkdir()
    (sub / "state.bin").write_bytes(b"state-bytes")

    unhashed = provenance.describe_input(ckpt, force_hash=False)
    assert unhashed["kind"] == "directory"
    assert unhashed["files"] == 2
    assert unhashed["size"] == len(b"carry-bytes") + len(b"state-bytes")
    assert "sha256" not in unhashed

    hashed = provenance.describe_input(ckpt, force_hash=True)
    assert hashed["kind"] == "directory"
    assert hashed["files"] == 2
    # Must match the deterministic sorted (rel_path + NUL + bytes) sha256
    # convention used by jcm-monitor's dir_digest.
    h = hashlib.sha256()
    h.update(b"carry.msgpack\0" + b"carry-bytes")
    h.update(b"ocn/state.bin\0" + b"state-bytes")
    assert hashed["sha256"] == h.hexdigest()


def test_record_input_never_downgrades_existing_sha256(tmp_path, monkeypatch):
    monkeypatch.delenv("JEM_HASH_INPUTS", raising=False)
    monkeypatch.delenv("JCM_HASH_INPUTS", raising=False)
    f = tmp_path / "donor.nc"
    f.write_bytes(b"donor-state")

    provenance.start_run()
    provenance.record_input("hf://states/donor.nc", f, force_hash=True)
    provenance.record_input(f)  # unhashed re-record must keep the digest

    entry = provenance.collect()["inputs"][str(f)]
    assert entry["sha256"] == hashlib.sha256(b"donor-state").hexdigest()
    assert entry["requested"] == "hf://states/donor.nc"


def test_collect_run_hash_changes_with_inputs_and_params(tmp_path):
    provenance.start_run(OmegaConf.create({"coupled_run": {"total_time": "2 days"}}))
    prov0 = provenance.collect()
    assert "config_yaml" in prov0
    assert "total_time: 2 days" in prov0["config_yaml"]
    assert len(prov0["run_hash"]) == 12
    assert provenance.collect()["run_hash"] == prov0["run_hash"]

    prov_with_params = provenance.collect(params={"speedy.a": 1.0})
    assert prov_with_params["run_hash"] != prov0["run_hash"]
    assert prov_with_params["params"] == {"speedy.a": 1.0}

    f = tmp_path / "extra.nc"
    f.write_bytes(b"extra")
    provenance.record_input(f)
    assert provenance.collect()["run_hash"] != prov0["run_hash"]


def test_write_sidecar_and_attrs_agree_on_run_hash(tmp_path):
    provenance.start_run(OmegaConf.create({"a": 1}))
    provenance.record_fact("initial_condition", "era5:2000-01-01")
    params = {"term.alpha": 0.5}

    nc_path = tmp_path / "atm-00000000.nc"
    a = provenance.attrs(params, chunk_wall_seconds=12.34)
    sidecar = provenance.write_sidecar(nc_path, params)

    assert sidecar == tmp_path / "atm-00000000.nc.provenance.json"
    assert sidecar.is_file()
    data = json.loads(sidecar.read_text())

    assert a["jem_prov_run_hash"] == data["run_hash"]
    assert a["jem_prov_initial_condition"] == "era5:2000-01-01"
    assert a["jcm_prov_chunk_wall_seconds"] == 12.3
    assert a["jem_prov_chunk_wall_seconds"] == 12.3
    assert data["facts"]["initial_condition"] == "era5:2000-01-01"
    assert data["params"] == params
    assert "config_yaml" in data and "a: 1" in data["config_yaml"]


def test_run_chunked_writes_provenance_sidecars_and_attrs(tmp_path):
    provenance.start_run(OmegaConf.create({"coupled_run": {"total_time": "2 days"}}))
    result = run_chunked(
        _two_slabs(),
        total_time="2 days",
        chunk="2 days",
        output_dir=tmp_path,
        checkpoint_path=None,
    )
    assert result.completed
    assert len(result.paths) == 2

    for nc_path in result.paths:
        sidecar = provenance.sidecar_path(nc_path)
        assert sidecar.is_file()
        prov = json.loads(sidecar.read_text())
        assert "jem" in prov["code"]
        assert "environment" in prov
        assert "created" in prov
        assert len(prov["run_hash"]) == 12
        assert "total_time: 2 days" in prov["config_yaml"]

        with xr.open_dataset(nc_path) as ds:
            assert ds.attrs["jem_prov_run_hash"] == prov["run_hash"]
            assert "jcm_prov_chunk_wall_seconds" in ds.attrs
            assert "jem_prov_created" in ds.attrs
            assert "jem_prov_written" in ds.attrs


def test_run_chunked_warm_start_records_checkpoint_digest_across_resume(tmp_path):
    # Produce a spinup checkpoint first.
    spinup = tmp_path / "spinup"
    run_chunked(
        _two_slabs(),
        total_time="1 day",
        chunk="1 day",
        output_dir=spinup,
    )
    donor = spinup / "checkpoint"
    assert (donor / "carry.msgpack").is_file()

    # Run 1 day of a 2-day warm-started experiment, then resume for day 2.
    exp = tmp_path / "experiment"
    provenance.start_run()
    run_chunked(
        _two_slabs(),
        total_time="1 day",
        chunk="1 day",
        output_dir=exp,
        initial_condition=donor,
    )
    first_prov = json.loads((exp / "ocn-00000000.nc.provenance.json").read_text())

    # Simulate a fresh process resuming from exp/checkpoint.
    provenance.start_run()
    run_chunked(
        _two_slabs(),
        total_time="2 days",
        chunk="1 day",
        output_dir=exp,
        initial_condition=donor,
    )
    second_prov = json.loads((exp / "ocn-00000001.nc.provenance.json").read_text())

    donor_key = str(donor.resolve())
    assert donor_key in first_prov["inputs"]
    assert donor_key in second_prov["inputs"]
    assert "sha256" in first_prov["inputs"][donor_key]
    assert (
        first_prov["inputs"][donor_key]["sha256"]
        == second_prov["inputs"][donor_key]["sha256"]
    )
    assert first_prov["run_hash"] == second_prov["run_hash"]


def test_opening_the_record_keeps_what_was_recorded_before_it(tmp_path, unstarted):
    """A run that never calls ``start_run`` records its inputs before the first
    ``collect()``; opening the record there must not empty the registries.
    """
    grid = tmp_path / "grid.nc"
    grid.write_bytes(b"grid-data")
    provenance.record_input(str(grid))
    provenance.record_fact("initial_condition", "from a donor")
    opened = provenance._state["base"]["created"]

    prov = provenance.collect()
    assert str(grid) in prov["inputs"]
    assert prov["facts"]["initial_condition"] == "from a donor"
    # The record opened at the first thing recorded, and collect() kept it.
    assert prov["created"] == opened
    assert prov["config_yaml"] is None
    assert provenance.collect()["run_hash"] == prov["run_hash"]


def test_ensure_started_does_not_reopen_a_started_record(tmp_path):
    cfg = OmegaConf.create({"coupled_run": {"total_time": "2 days"}})
    provenance.start_run(cfg)
    grid = tmp_path / "grid.nc"
    grid.write_bytes(b"grid-data")
    provenance.record_input(str(grid))
    before = provenance.collect()

    provenance.ensure_started()
    after = provenance.collect()
    assert after["created"] == before["created"]
    assert after["config_yaml"] == before["config_yaml"]
    assert str(grid) in after["inputs"]
    assert after["run_hash"] == before["run_hash"]


def test_a_python_run_without_start_run_records_its_warm_start(tmp_path, monkeypatch):
    """The public ``run_chunked(..., initial_condition=donor)`` in a process
    that never called ``start_run``: the donor is in every sidecar, and two
    otherwise identical runs from different donors have different run hashes.
    """
    donors = {}
    for name, days in (("short", 1), ("long", 2)):
        run_chunked(
            _two_slabs(),
            total_time=f"{days} days",
            chunk="1 day",
            output_dir=tmp_path / f"spinup-{name}",
        )
        donors[name] = tmp_path / f"spinup-{name}" / "checkpoint"

    records = {}
    for name, donor in donors.items():
        _unstarted(monkeypatch)  # each experiment is its own fresh process
        exp = tmp_path / f"experiment-{name}"
        run_chunked(
            _two_slabs(),
            total_time="1 day",
            chunk="1 day",
            output_dir=exp,
            initial_condition=donor,
        )
        records[name] = json.loads(
            (exp / "ocn-00000000.nc.provenance.json").read_text()
        )
        with xr.open_dataset(exp / "ocn-00000000.nc") as ds:
            stamped_inputs = json.loads(ds.attrs["jem_prov_inputs"])
            assert ds.attrs["jem_prov_run_hash"] == records[name]["run_hash"]
        entry = records[name]["inputs"][str(donor.resolve())]
        assert "sha256" in entry
        assert stamped_inputs[str(donor.resolve())]["sha256"] == entry["sha256"]

    short, long = (records[name] for name in ("short", "long"))
    assert (
        short["inputs"][str(donors["short"].resolve())]["sha256"]
        != long["inputs"][str(donors["long"].resolve())]["sha256"]
    )
    assert short["run_hash"] != long["run_hash"]


def test_run_chunked_opens_the_record_before_the_first_chunk(
    tmp_path, monkeypatch, unstarted
):
    """``created`` is when the run began, so with ``written`` it brackets the
    first chunk; it is not the moment that chunk's attributes were collected.
    """
    open_at_first_stamp = []
    stamp = provenance.attrs

    def spy(*args, **kwargs):
        open_at_first_stamp.append(provenance._state["base"])
        return stamp(*args, **kwargs)

    monkeypatch.setattr(provenance, "attrs", spy)
    run_chunked(
        _two_slabs(),
        total_time="1 day",
        chunk="1 day",
        output_dir=tmp_path / "out",
    )
    prov = json.loads(
        (tmp_path / "out" / "ocn-00000000.nc.provenance.json").read_text()
    )
    assert open_at_first_stamp[0] is not None
    assert prov["created"] == open_at_first_stamp[0]["created"]


def test_write_chunk_removes_sidecar_when_removing_empty_dataset(tmp_path):
    ds = xr.Dataset(
        {"t": ("time", np.array([1.0, 2.0]))},
        coords={"time": np.array([0, 1])},
    )
    (nc_path,) = write_chunk({"ocn": ds}, tmp_path, 0)
    sidecar = provenance.write_sidecar(nc_path)
    assert sidecar.is_file()

    empty = ds.isel(time=slice(0, 0))
    written = write_chunk({"ocn": empty}, tmp_path, 0)
    assert written == []
    assert not nc_path.exists()
    assert not sidecar.exists()


def test_merges_jcm_provenance_when_jcm_is_imported(tmp_path):
    jcm_provenance = pytest.importorskip("jcm.provenance")

    jcm_input = tmp_path / "bc.nc"
    jcm_input.write_bytes(b"boundary-data")
    jem_input = tmp_path / "grid.nc"
    jem_input.write_bytes(b"grid-data")

    cfg = OmegaConf.create({"coupled_run": {"total_time": "1 day"}})
    jcm_provenance.start_run(cfg)
    provenance.start_run(cfg)
    jcm_provenance.record_input(str(jcm_input))
    jcm_provenance.record_fact("ozone_source", "prescribed:/x/ozone.nc")
    provenance.record_input(str(jem_input))
    provenance.record_fact("jem_only", "yes")

    prov = provenance.collect()
    assert "jem" in prov["code"]
    assert "jcm" in prov["code"]
    assert str(jcm_input) in prov["inputs"]
    assert str(jem_input) in prov["inputs"]
    assert prov["facts"]["ozone_source"] == "prescribed:/x/ozone.nc"
    assert prov["facts"]["jem_only"] == "yes"
    assert "data_mirror_revision" in prov["facts"]
    assert "ozone=prescribed:/x/ozone.nc" in provenance.summary()


def test_opening_the_record_leaves_jcm_provenance_as_it_is(tmp_path, unstarted):
    """An atmosphere built before the first ``collect()`` has already recorded
    its inputs in ``jcm.provenance``; opening JEM's record must not reset it.
    """
    jcm_provenance = pytest.importorskip("jcm.provenance")

    jcm_input = tmp_path / "bc.nc"
    jcm_input.write_bytes(b"boundary-data")
    cfg = OmegaConf.create({"atmosphere": {"layers": 8}})
    jcm_provenance.start_run(cfg)
    try:
        jcm_provenance.record_input(str(jcm_input))
        jcm_provenance.record_fact("ozone_source", "prescribed:/x/ozone.nc")
        jem_input = tmp_path / "grid.nc"
        jem_input.write_bytes(b"grid-data")
        provenance.record_input(str(jem_input))

        prov = provenance.collect()
        assert str(jcm_input) in prov["inputs"]
        assert str(jem_input) in prov["inputs"]
        assert prov["facts"]["ozone_source"] == "prescribed:/x/ozone.nc"
        assert jcm_provenance.collect()["config_yaml"] == OmegaConf.to_yaml(cfg)
    finally:
        jcm_provenance.start_run()


def test_importing_jem_provenance_does_not_import_components():
    """Importing jem and jem.provenance must not drag in jem.components."""
    source = (
        "import sys, jem, jem.provenance;"
        " assert 'jem.components.jcm.component' not in sys.modules,"
        " sorted(m for m in sys.modules if m.startswith('jem'))"
    )
    subprocess.run([sys.executable, "-c", source], check=True)


# --- every file a model is built from records itself where it is read -------


@pytest.fixture
def fresh_record(monkeypatch):
    """Give the test a record of its own, as `start_run()` gives a run."""
    _unstarted(monkeypatch)
    provenance.start_run()


def _recorded() -> dict:
    return provenance.collect()["inputs"]


def test_a_slab_climatology_is_a_recorded_input(tmp_path, fresh_record):
    """The shared loader records the file, so every slab component's
    climatology is in the record however the component was built.
    """
    path = write_climatology(tmp_path / "sst.nc", "sst", monthly_ramp())
    load_monthly_climatology(path, "sst", make_grid())
    assert _recorded()[path]["size"] == (tmp_path / "sst.nc").stat().st_size


def test_a_static_slab_field_is_a_recorded_input(tmp_path, fresh_record):
    path = str(tmp_path / "glacier.nc")
    xr.Dataset(
        {"glacier": (("lat", "lon"), monthly_ramp()[0] / monthly_ramp().max())},
        coords={"lat": LATITUDE_DEGREES, "lon": LONGITUDE_DEGREES},
    ).to_netcdf(path)
    load_static_field(path, "glacier", make_grid())
    assert path in _recorded()


def test_a_file_that_was_only_probed_or_was_refused_is_not_an_input(
    tmp_path, fresh_record
):
    """Looking for a variable reads nothing into the model, and a file the
    loader refuses never becomes part of a run.
    """
    path = write_climatology(tmp_path / "sst.nc", "sst", monthly_ramp())
    assert first_present_variable(path, ("icec",)) is None
    with pytest.raises(ValueError, match="has no variable"):
        load_monthly_climatology(path, "icec", make_grid())
    assert _recorded() == {}


def _relaxed_ocean(sst_file: str) -> Coupler:
    """Build, in Python, an ocean relaxed to ``sst_file`` and a sea ice."""
    grid = make_grid()
    components = {
        "ocn": SlabOceanModel(
            grid,
            SlabOceanParameters(forcing_method="relaxation"),
            sst_clim_file=sst_file,
        ),
        "seaice": SlabSeaiceModel(grid),
    }
    return Coupler(
        components,
        default_exchangers(components),
        coupling_timestep=jdt.to_timedelta(1, "day"),
        start_date=jdt.to_datetime("2000-01-01"),
    )


def test_replacing_a_climatologys_contents_changes_the_run_hash(tmp_path, monkeypatch):
    """Two Python runs that differ only in what is inside the SST file, at
    one path, are two experiments: the file is in every sidecar and in the
    stamped attributes, and the run hashes differ.
    """
    monkeypatch.setenv("JEM_HASH_INPUTS", "1")
    sst_file = tmp_path / "sst.nc"
    records = {}
    for name, offset in (("cold", 0.0), ("warm", 2.0)):
        _unstarted(monkeypatch)  # each experiment is its own fresh process
        write_climatology(sst_file, "sst", 280.0 + offset + 0.0 * monthly_ramp())
        exp = tmp_path / name
        run_chunked(
            _relaxed_ocean(str(sst_file)),
            total_time="1 day",
            chunk="1 day",
            output_dir=exp,
        )
        records[name] = json.loads(
            (exp / "ocn-00000000.nc.provenance.json").read_text()
        )
        with xr.open_dataset(exp / "ocn-00000000.nc") as ds:
            stamped = json.loads(ds.attrs["jem_prov_inputs"])
        assert stamped[str(sst_file)]["sha256"] == (
            records[name]["inputs"][str(sst_file)]["sha256"]
        )

    cold, warm = records["cold"], records["warm"]
    assert cold["inputs"].keys() == warm["inputs"].keys() == {str(sst_file)}
    assert cold["inputs"][str(sst_file)]["sha256"] != warm["inputs"][str(sst_file)]["sha256"]
    assert cold["run_hash"] != warm["run_hash"]


def test_a_scrip_grid_is_a_recorded_input(fresh_record):
    SlabGrid.from_scrip(DISPLACED_POLE_SCRIP)
    assert set(_recorded()) == {DISPLACED_POLE_SCRIP}


def test_the_runners_grid_records_its_grid_and_its_land_fraction(fresh_record):
    """`grid_file` and `land_fraction_file` are each recorded by what reads them."""
    from jem import runners

    node = OmegaConf.create(
        {"grid_file": DISPLACED_POLE_SCRIP, "land_fraction_file": DISPLACED_POLE_MASK}
    )
    runners.build_grid(node, atm=None)
    assert set(_recorded()) == {DISPLACED_POLE_SCRIP, DISPLACED_POLE_MASK}


def test_a_regridding_weight_file_is_a_recorded_input(fresh_record):
    ESMFRegridder(DISPLACED_POLE_WEIGHTS)
    assert set(_recorded()) == {DISPLACED_POLE_WEIGHTS}


def test_a_wind_stress_rotation_file_is_a_recorded_input(fresh_record):
    read_rotation_angles(ROTATED_SCRIP)
    assert set(_recorded()) == {ROTATED_SCRIP}


def test_a_rotation_file_without_angles_is_not_an_input(fresh_record):
    with pytest.raises(KeyError, match="grid_cos_angle"):
        read_rotation_angles(DISPLACED_POLE_SCRIP)
    assert _recorded() == {}


# --- the parameters a run integrates are in its record ----------------------


def _first_ocean_record(directory: Path) -> tuple[dict, dict]:
    """Return the sidecar and the stamped attributes of the ocean's first chunk."""
    sidecar = json.loads((directory / "ocn-00000000.nc.provenance.json").read_text())
    with xr.open_dataset(directory / "ocn-00000000.nc") as ds:
        return sidecar, dict(ds.attrs)


def test_describe_params_names_every_field_static_ones_included():
    record = provenance.describe_params(
        SlabOceanParameters(relaxation_time=30 * 86400.0, forcing_method="relaxation"),
        "ocn",
    )
    assert set(record) == {
        "ocn.relaxation_time",
        "ocn.mixed_layer_depth_min",
        "ocn.mixed_layer_depth_max",
        "ocn.initial_sst",
        "ocn.forcing_method",
        "ocn.clamp_at_freezing",
    }
    assert record["ocn.relaxation_time"] == 30 * 86400.0
    assert record["ocn.forcing_method"] == "relaxation"
    assert record["ocn.clamp_at_freezing"] is False
    json.dumps(record)  # every value is one a sidecar can hold


def test_a_parameter_reads_the_same_as_a_python_float_and_as_an_array():
    """0.1 is not a float32, so this is the case a float32 run would split on."""
    as_float = provenance.describe_params(SlabOceanParameters(initial_sst=0.1), "ocn")
    as_array = provenance.describe_params(
        SlabOceanParameters(initial_sst=jnp.asarray(0.1)), "ocn"
    )
    assert as_float == as_array


def test_an_array_parameter_is_recorded_by_value_when_small_and_by_digest_when_large():
    profile = np.arange(6.0).reshape(2, 3)
    small = provenance.describe_params({"profile": profile}, "land")["land.profile"]
    assert small["shape"] == [2, 3]
    assert small["values"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    # The same bytes in another shape are another parameter.
    turned = provenance.describe_params({"profile": profile.reshape(3, 2)}, "land")
    assert turned["land.profile"] != small

    field = np.zeros((8, 16))
    large = provenance.describe_params({"field": field}, "land")["land.field"]
    assert "values" not in large and large["shape"] == [8, 16]
    field[3, 5] = 1.0e-3
    changed = provenance.describe_params({"field": field}, "land")["land.field"]
    assert changed["sha256"] != large["sha256"]


def test_a_parameter_that_is_not_a_value_is_named_without_its_address():
    record = provenance.describe_params({"closure": object()}, "land")
    assert record == {"land.closure": "<object object>"}


def test_the_carried_record_is_the_same_before_and_after_the_run_steps():
    """A resume reads the parameters from a carry that has been through a scan."""
    coupler = _two_slabs(SlabOceanParameters(initial_sst=280.1))
    cold = coupler.initialize()
    stepped, _ = coupler.generate_trajectory_function(2)(cold)
    record = driver._carried_params(coupler, cold)
    assert record == driver._carried_params(coupler, stepped)
    assert {key.split(".")[0] for key in record} == {"ocn", "seaice"}


def test_a_nested_couplers_parameters_are_named_under_it():
    inner = _two_slabs()
    outer = Coupler(
        {"slabs": inner},
        {},
        coupling_timestep=jdt.to_timedelta(1, "day"),
        start_date=jdt.to_datetime("2000-01-01"),
    )
    record = driver._carried_params(outer, outer.initialize())
    assert "slabs/ocn.relaxation_time" in record
    assert all(key.startswith("slabs/") for key in record)


@pytest.mark.parametrize(
    "changed", [{"initial_sst": 290.0}, {"relaxation_time": 30 * 86400.0}]
)
def test_changing_a_slab_parameter_in_python_changes_the_run_hash(
    tmp_path, monkeypatch, changed
):
    """Two runs built in Python that differ in one slab parameter are two
    experiments: the parameter is in every sidecar, and the run hashes and the
    stamped parameter digests differ.
    """
    sidecars, stamped = {}, {}
    for name, parameters in (
        ("default", SlabOceanParameters()),
        ("changed", SlabOceanParameters(**changed)),
    ):
        _unstarted(monkeypatch)  # each experiment is its own fresh process
        run_chunked(
            _two_slabs(parameters),
            total_time="1 day",
            chunk="1 day",
            output_dir=tmp_path / name,
            checkpoint_path=None,
        )
        sidecars[name], stamped[name] = _first_ocean_record(tmp_path / name)
        assert stamped[name]["jem_prov_run_hash"] == sidecars[name]["run_hash"]
        seaice = json.loads(
            (tmp_path / name / "seaice-00000000.nc.provenance.json").read_text()
        )
        assert seaice["params"] == sidecars[name]["params"]

    ((field, value),) = changed.items()
    assert sidecars["changed"]["params"][f"ocn.{field}"] == value
    assert sidecars["default"]["params"][f"ocn.{field}"] != value
    assert sidecars["default"]["run_hash"] != sidecars["changed"]["run_hash"]
    assert (
        stamped["default"]["jem_prov_params_sha"]
        != stamped["changed"]["jem_prov_params_sha"]
    )


def test_the_record_holds_the_parameters_in_the_carry_the_run_was_given(
    tmp_path, fresh_record
):
    """`Coupler.initialize` can be handed parameters the component was not built with."""
    coupler = _two_slabs()
    carry = coupler.initialize({"ocn": SlabOceanParameters(initial_sst=290.0)})
    run_chunked(
        coupler,
        total_time="1 day",
        chunk="1 day",
        output_dir=tmp_path,
        initial_carry=carry,
        checkpoint_path=None,
    )
    sidecar, _ = _first_ocean_record(tmp_path)
    assert sidecar["params"]["ocn.initial_sst"] == 290.0


def test_a_resumed_run_records_the_parameters_of_its_checkpoint(tmp_path, monkeypatch):
    """A resume integrates the checkpoint's parameters, so those are its record's.

    The components the resuming process builds have drifted from the ones the
    run began with, and the run is still the one experiment: the second chunk
    has the first chunk's parameters and its run hash.
    """
    began_with = SlabOceanParameters(relaxation_time=30 * 86400.0)
    _unstarted(monkeypatch)
    run_chunked(
        _two_slabs(began_with), total_time="1 day", chunk="1 day", output_dir=tmp_path
    )
    first, _ = _first_ocean_record(tmp_path)

    _unstarted(monkeypatch)
    run_chunked(
        _two_slabs(SlabOceanParameters()),
        total_time="2 days",
        chunk="1 day",
        output_dir=tmp_path,
    )
    second = json.loads((tmp_path / "ocn-00000001.nc.provenance.json").read_text())

    assert second["params"]["ocn.relaxation_time"] == 30 * 86400.0
    assert second["params"] == first["params"]
    assert second["run_hash"] == first["run_hash"]


def test_the_atmospheres_parameters_and_the_carried_ones_share_the_record(
    tmp_path, monkeypatch, fresh_record
):
    """What jax-gcm stamped on the atmosphere's dataset is kept beside the slabs'."""
    monkeypatch.setattr(
        provenance,
        "read_params_from_datasets",
        lambda datasets: {"speedy_convection.params.psmin": 0.8},
    )
    run_chunked(
        _two_slabs(),
        total_time="1 day",
        chunk="1 day",
        output_dir=tmp_path,
        checkpoint_path=None,
    )
    sidecar, _ = _first_ocean_record(tmp_path)
    assert sidecar["params"]["speedy_convection.params.psmin"] == 0.8
    assert "ocn.relaxation_time" in sidecar["params"]


# --- the coupled model a run integrates is in its record --------------------


def test_the_coupler_record_holds_its_clock_its_workflow_and_its_components():
    coupler = _two_slabs(coupling_timestep=jdt.to_timedelta(6, "hour"))
    record = driver._coupler_record(coupler)
    assert record["start_date"] == "2000-01-01T00:00:00"
    assert record["coupling_timestep_seconds"] == 6 * 3600.0
    assert record["workflow"] == list(coupler.workflow)
    assert set(record["components"]) == {"ocn", "seaice"}
    assert record["components"]["ocn"].endswith(".SlabOceanModel")
    json.dumps(record)  # it goes in a sidecar and a netCDF attribute


def test_a_repeated_workflow_element_is_recorded_once_per_run():
    """How often a component runs sets its own timestep, so the repeats are kept."""
    grid = make_grid()
    components = {"ocn": SlabOceanModel(grid), "seaice": SlabSeaiceModel(grid)}
    exchangers = default_exchangers(components)
    workflow = [*exchangers, "ocn", "ocn", "seaice"]
    coupler = Coupler(
        components,
        exchangers,
        coupling_timestep=jdt.to_timedelta(1, "day"),
        start_date=jdt.to_datetime("2000-01-01"),
        workflow=workflow,
    )
    assert driver._coupler_record(coupler)["workflow"] == workflow


def test_a_nested_coupler_is_recorded_with_its_own_timestep():
    inner = _two_slabs(coupling_timestep=jdt.to_timedelta(6, "hour"))
    outer = Coupler(
        {"slabs": inner},
        {},
        coupling_timestep=jdt.to_timedelta(1, "day"),
        start_date=jdt.to_datetime("2000-01-01"),
    )
    record = driver._coupler_record(outer)
    assert record["coupling_timestep_seconds"] == 86400.0
    assert record["components"]["slabs"] == driver._coupler_record(inner)
    assert record["components"]["slabs"]["coupling_timestep_seconds"] == 6 * 3600.0


@pytest.mark.parametrize(
    ("changed", "key", "value"),
    [
        (
            {"coupling_timestep": jdt.to_timedelta(12, "hour")},
            "coupling_timestep_seconds",
            12 * 3600.0,
        ),
        ({"start_date": "2000-07-01"}, "start_date", "2000-07-01T00:00:00"),
    ],
)
def test_changing_the_couplers_clock_in_python_changes_the_run_hash(
    tmp_path, monkeypatch, changed, key, value
):
    """Two runs built in Python that differ only in the coupler's clock are two
    experiments: the clock is in every sidecar and every file's attributes,
    and the run hashes differ.
    """
    sidecars, stamped = {}, {}
    for name, clock in (("default", {}), ("changed", changed)):
        _unstarted(monkeypatch)  # each experiment is its own fresh process
        provenance.start_run()
        run_chunked(
            _two_slabs(**clock),
            total_time="1 day",
            chunk="1 day",
            output_dir=tmp_path / name,
            checkpoint_path=None,
        )
        sidecars[name], stamped[name] = _first_ocean_record(tmp_path / name)
        assert stamped[name]["jem_prov_run_hash"] == sidecars[name]["run_hash"]
        assert json.loads(stamped[name]["jem_prov_coupler"]) == sidecars[name]["coupler"]
        seaice = json.loads(
            (tmp_path / name / "seaice-00000000.nc.provenance.json").read_text()
        )
        assert seaice["coupler"] == sidecars[name]["coupler"]

    assert sidecars["changed"]["coupler"][key] == value
    assert sidecars["default"]["coupler"][key] != value
    assert sidecars["default"]["params"] == sidecars["changed"]["params"]
    assert sidecars["default"]["run_hash"] != sidecars["changed"]["run_hash"]


def test_a_second_run_in_one_process_records_its_own_coupler(tmp_path, fresh_record):
    """The record describes one model: the later run's replaces the earlier one's."""
    for name, hours in (("first", 24), ("second", 12)):
        run_chunked(
            _two_slabs(coupling_timestep=jdt.to_timedelta(hours, "hour")),
            total_time="1 day",
            chunk="1 day",
            output_dir=tmp_path / name,
            checkpoint_path=None,
        )
    second, _ = _first_ocean_record(tmp_path / "second")
    assert second["coupler"]["coupling_timestep_seconds"] == 12 * 3600.0


def test_start_run_forgets_the_coupler_of_the_run_before(fresh_record):
    provenance.record_coupler({"start_date": "2000-01-01T00:00:00"})
    assert "coupler" in provenance.collect()
    provenance.start_run()
    assert "coupler" not in provenance.collect()
    assert "jem_prov_coupler" not in provenance.attrs()


# --- a run's own output does not change the code it is recorded as ----------


def _git(repository: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repository), "-c", "user.name=test",
         "-c", "user.email=test@example.invalid", *args],
        check=True, capture_output=True,
    )


@pytest.fixture
def clean_checkout(tmp_path, monkeypatch) -> Path:
    """Make a committed, clean git checkout of a package the record probes."""
    repository = tmp_path / "checkout"
    (repository / "package").mkdir(parents=True)
    (repository / "package" / "__init__.py").write_text("value = 1\n")
    _git(repository, "init", "--quiet")
    _git(repository, "add", "--all")
    _git(repository, "commit", "--quiet", "--message", "initial")
    monkeypatch.setitem(
        sys.modules,
        "package",
        types.SimpleNamespace(__file__=str(repository / "package" / "__init__.py")),
    )
    monkeypatch.setattr(provenance, "_EDITABLE_LIBS", ("package",))
    _unstarted(monkeypatch)
    provenance.start_run()
    return repository


def test_sidecars_written_inside_a_clean_checkout_keep_one_run_hash(clean_checkout):
    """The first sidecar is an untracked file in the tree the next one probes."""
    output = clean_checkout / "output"
    params = {"ocn.relaxation_time": 5184000.0}
    stamped = provenance.attrs(params)
    sidecars = [
        json.loads(provenance.write_sidecar(output / name, params).read_text())
        for name in ("ocn-00000000.nc", "seaice-00000000.nc", "ocn-00000001.nc")
    ]
    assert {record["run_hash"] for record in sidecars} == {stamped["jem_prov_run_hash"]}
    assert [record["code"]["package"]["dirty"] for record in sidecars] == [False] * 3
    assert all("dirty_diff_sha" not in record["code"]["package"] for record in sidecars)


def test_a_change_to_a_tracked_file_is_still_a_different_code_state(clean_checkout):
    clean = provenance.collect()
    (clean_checkout / "package" / "__init__.py").write_text("value = 2\n")
    edited = provenance.collect()
    assert edited["code"]["package"]["dirty"] is True
    assert "dirty_diff_sha" in edited["code"]["package"]
    assert edited["run_hash"] != clean["run_hash"]

    # Staging the change does not make the tree clean again.
    _git(clean_checkout, "add", "--all")
    staged = provenance.collect()
    assert staged["code"]["package"] == edited["code"]["package"]
    assert staged["run_hash"] == edited["run_hash"]
