"""The mapped MSv4 -> MSv2 writer: what it writes, refuses and publishes.

Partitions are built by hand (``msv4factory``) and results are read with
python-casacore, so neither exporter nor arcae vouches for itself. Round trips
through xradio and xarray-ms are at the end and in ``test_msv4.py``.
"""

import errno
import logging
import os

import numpy as np
import pytest
from msfactory import make_ms
from msv4factory import T0, edit, make_partition, pad, write_set

from msutils import _msv4convert
from msutils._msv4plan import build_plan
from msutils._tables import open_table
from msutils.convert import to_msv2

for module in ("arcae", "xarray", "zarr"):
    pytest.importorskip(module, reason=f"{module} not installed (msutils[materialize])")


MJD = 40587 * 86400


def column(path, name, table=""):
    with open_table(path + table) as tab:
        return tab.getcol(name)


def convert(tmp_path, *, options=None, **partitions):
    source = write_set(tmp_path / "in.zarr", **partitions)
    out = str(tmp_path / "out.ms")
    to_msv2(source, out, **(options or {}))
    return out


# --------------------------------------------------------------------------
# what is written


def test_main_rows_hold_the_grid_in_time_then_baseline_order(tmp_path):
    part = make_partition()
    out = convert(tmp_path, p0=part)

    ds = part.ds
    shape = (9, 4, 4)
    np.testing.assert_array_equal(column(out, "DATA"), ds.VISIBILITY.values.reshape(shape))
    np.testing.assert_array_equal(column(out, "FLAG"), ds.FLAG.values.reshape(shape))
    np.testing.assert_array_equal(column(out, "WEIGHT_SPECTRUM"), ds.WEIGHT.values.reshape(shape))
    np.testing.assert_array_equal(column(out, "UVW"), ds.UVW.values.reshape(9, 3))
    np.testing.assert_array_equal(column(out, "TIME"), np.repeat(T0 + MJD + 8.0 * np.arange(3), 3))
    np.testing.assert_array_equal(column(out, "TIME_CENTROID"), column(out, "TIME"))
    np.testing.assert_array_equal(column(out, "ANTENNA1"), [0, 0, 1] * 3)
    np.testing.assert_array_equal(column(out, "ANTENNA2"), [1, 2, 2] * 3)
    assert set(column(out, "INTERVAL")) == set(column(out, "EXPOSURE")) == {8.0}
    weight = ds.WEIGHT.values.reshape(shape).mean(axis=1, dtype=float)
    np.testing.assert_allclose(column(out, "WEIGHT"), weight, rtol=1e-6)
    np.testing.assert_allclose(column(out, "SIGMA"), weight**-0.5, rtol=1e-6)
    np.testing.assert_allclose(
        column(out, "TIME_RANGE", "::OBSERVATION"), [[T0 + MJD - 4, T0 + MJD + 20]]
    )


@pytest.mark.parametrize("rowchunk", [1, 2, 100])
def test_rowchunk_does_not_change_the_result(tmp_path, rowchunk):
    part = make_partition()
    out = convert(tmp_path, options={"rowchunk": rowchunk}, p0=part)
    np.testing.assert_array_equal(column(out, "DATA"), part.ds.VISIBILITY.values.reshape(9, 4, 4))


def test_bulk_columns_are_tiled(tmp_path):
    out = convert(tmp_path, p0=make_partition())
    with open_table(out) as tab:
        for name in ("DATA", "FLAG", "WEIGHT_SPECTRUM", "UVW", "WEIGHT", "SIGMA"):
            assert tab.getdminfo(name)["TYPE"] == "TiledColumnStMan", name


def test_corrected_and_model_groups_become_their_columns(tmp_path):
    part = make_partition(groups=("base", "corrected", "model"))
    out = convert(tmp_path, p0=part)
    for name, variable in (
        ("DATA", "VISIBILITY"),
        ("CORRECTED_DATA", "VISIBILITY_CORRECTED"),
        ("MODEL_DATA", "VISIBILITY_MODEL"),
    ):
        np.testing.assert_array_equal(column(out, name), part.ds[variable].values.reshape(9, 4, 4))


def test_each_field_keeps_its_own_phase_centre(tmp_path):
    """Several fields in one partition used to share the first one's centre."""
    fields = (("A", (0.1, -0.5)), ("B", (1.2, 0.3)), ("C", (2.0, 0.9)))
    out = convert(tmp_path, p0=make_partition(fields=fields, field_of_time=["C", "A", "B"]))
    centres = column(out, "PHASE_DIR", "::FIELD")[column(out, "FIELD_ID"), 0]
    np.testing.assert_array_equal(
        centres, np.repeat([fields[2][1], fields[0][1], fields[1][1]], 3, axis=0)
    )


def test_fields_sharing_a_name_but_not_a_direction_stay_separate(tmp_path):
    out = convert(
        tmp_path,
        p0=make_partition(fields=(("A", (0.1, -0.5)),)),
        p1=make_partition(fields=(("A", (0.2, -0.5)),), start=T0 + 100),
    )
    assert column(out, "NAME", "::FIELD") == ["A", "A"]
    centres = column(out, "PHASE_DIR", "::FIELD")[column(out, "FIELD_ID"), 0, 0]
    np.testing.assert_array_equal(centres, [0.1] * 9 + [0.2] * 9)


def test_equal_metadata_is_shared_between_partitions(tmp_path):
    out = convert(tmp_path, p0=make_partition(), p1=make_partition(start=T0 + 100, scan="2"))
    tables = ("ANTENNA", "FIELD", "SPECTRAL_WINDOW", "POLARIZATION", "DATA_DESCRIPTION")
    rows = {}
    for name in (*tables, "OBSERVATION", "PROCESSOR", "STATE", "FEED"):
        with open_table(f"{out}::{name}") as tab:
            rows[name] = tab.nrows()
    assert rows.pop("ANTENNA") == rows.pop("FEED") == 3
    assert set(rows.values()) == {1}
    assert sorted(set(column(out, "SCAN_NUMBER"))) == [1, 2]


def test_observation_processor_and_state_ids_follow_the_partition(tmp_path):
    """These used to be merged into ID 0."""
    out = convert(
        tmp_path,
        p0=make_partition(),
        p1=make_partition(
            start=T0 + 100, project="P2", processor="OTHER", intents=("CALIBRATE_PHASE", "X")
        ),
    )
    for name in ("OBSERVATION_ID", "PROCESSOR_ID", "STATE_ID"):
        np.testing.assert_array_equal(column(out, name), [0] * 9 + [1] * 9)
    assert column(out, "PROJECT", "::OBSERVATION") == ["P1", "P2"]
    assert column(out, "TYPE", "::PROCESSOR") == ["CORRELATOR", "OTHER"]
    assert column(out, "OBS_MODE", "::STATE") == ["OBSERVE_TARGET", "CALIBRATE_PHASE,X"]
    np.testing.assert_array_equal(
        np.diff(column(out, "TIME_RANGE", "::OBSERVATION"), axis=1), [[24.0], [24.0]]
    )


def test_spectral_windows_of_different_shapes(tmp_path):
    wide = make_partition()
    narrow = make_partition(
        frequency=(2e9, 1.9e9), channel_width=-1e8, spw="SPW1", labels=("XX", "YY")
    )
    out = convert(tmp_path, p0=wide, p1=narrow)
    ddid = column(out, "DATA_DESC_ID")
    np.testing.assert_array_equal(ddid, [0] * 9 + [1] * 9)
    with open_table(out) as tab:
        assert tab.getdminfo("DATA")["TYPE"] == "TiledShapeStMan"
        np.testing.assert_array_equal(
            tab.getcol("DATA", 9, 9), narrow.ds.VISIBILITY.values.reshape(9, 2, 2)
        )
    with open_table(out + "::SPECTRAL_WINDOW") as tab:
        # Negative for a descending window; the sign used to be lost.
        np.testing.assert_array_equal(tab.getcell("CHAN_WIDTH", 1), [-1e8, -1e8])
        assert tab.getcell("TOTAL_BANDWIDTH", 1) == 2e8
    with open_table(out + "::POLARIZATION") as tab:
        np.testing.assert_array_equal(tab.getcell("CORR_TYPE", 1), [9, 12])
        np.testing.assert_array_equal(tab.getcell("CORR_PRODUCT", 1), [[0, 0], [1, 1]])


def test_uneven_channel_widths(tmp_path):
    widths = [1e8, 2e8, 1e8, 1e8]
    part = edit(make_partition(channel_width=float("nan")), CHANNEL_WIDTH=("frequency", widths))
    out = convert(tmp_path, p0=part)
    np.testing.assert_array_equal(column(out, "CHAN_WIDTH", "::SPECTRAL_WINDOW"), [widths])


def test_receptor_order_and_angle_come_from_the_feeds(tmp_path):
    part = make_partition(labels=("RR", "LL"), receptors=("R", "L"), angle=0.7)
    out = convert(tmp_path, p0=part)
    np.testing.assert_array_equal(column(out, "CORR_PRODUCT", "::POLARIZATION"), [[[0, 0], [1, 1]]])
    np.testing.assert_array_equal(column(out, "RECEPTOR_ANGLE", "::FEED"), np.full((3, 2), 0.7))
    assert column(out, "POLARIZATION_TYPE", "::FEED")["array"] == ["R", "L"] * 3


def test_antenna_order_survives_partitions_with_missing_antennas(tmp_path):
    """Alphabetical or first-seen order would reverse stored baselines."""
    out = convert(
        tmp_path,
        p0=make_partition(antennas=("W2", "A0")),
        p1=make_partition(antennas=("W2", "N9", "A0"), start=T0 + 100),
    )
    assert column(out, "NAME", "::ANTENNA") == ["W2", "N9", "A0"]
    assert np.all(column(out, "ANTENNA1") < column(out, "ANTENNA2"))


def test_contradictory_antenna_orders_still_convert(tmp_path):
    out = convert(
        tmp_path,
        p0=make_partition(antennas=("a", "b")),
        p1=make_partition(antennas=("b", "a"), start=T0 + 100),
    )
    names = np.asarray(column(out, "NAME", "::ANTENNA"))
    assert names[column(out, "ANTENNA1")].tolist() == ["a"] * 3 + ["b"] * 3


def test_partitions_are_numbered_in_observing_order(tmp_path):
    out = convert(
        tmp_path,
        obs_10=make_partition(spw="SPW10", frequency=(3e9,)),
        obs_9=make_partition(spw="SPW9", frequency=(2e9,)),
        obs_1=make_partition(spw="late", start=T0 + 100),
    )
    assert column(out, "NAME", "::SPECTRAL_WINDOW") == ["SPW9", "SPW10", "late"]


def test_measure_frames_label_their_columns(tmp_path):
    part = make_partition(direction_frame="galactic", source="Vela")
    part.ds.time.attrs["scale"] = "tai"
    part.ds.UVW.attrs["frame"] = "icrs"
    part.ds.frequency.attrs["observer"] = "gcrs"
    out = convert(tmp_path, p0=part)

    def reference(table, name):
        with open_table(out + table) as tab:
            return tab.getcolkeywords(name)["MEASINFO"]["Ref"]

    for name in ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR"):
        assert reference("::FIELD", name) == "GALACTIC"
    assert reference("::SOURCE", "DIRECTION") == "GALACTIC"
    assert reference("", "TIME") == reference("", "TIME_CENTROID") == "TAI"
    assert reference("", "UVW") == "ICRS"
    assert column(out, "MEAS_FREQ_REF", "::SPECTRAL_WINDOW").tolist() == [4]
    assert column(out, "NAME", "::SOURCE") == ["Vela"]
    assert column(out, "SOURCE_ID", "::FIELD").tolist() == [0]


def test_no_source_table_for_placeholder_sources(tmp_path):
    out = convert(tmp_path, p0=make_partition(source="Unknown"))
    assert not os.path.exists(os.path.join(out, "SOURCE"))
    assert column(out, "SOURCE_ID", "::FIELD").tolist() == [-1]


def test_weight_spectrum_is_optional(tmp_path):
    out = convert(tmp_path, options={"weight_spectrum": False}, p0=make_partition())
    with open_table(out) as tab:
        assert "WEIGHT_SPECTRUM" not in tab.colnames()


def test_flagged_nan_weights_do_not_spread_into_weight(tmp_path):
    part = make_partition()
    weight, flag = part.ds.WEIGHT.values.copy(), part.ds.FLAG.values.copy()
    weight[0, 0, 0], flag[0, 0, 0] = np.nan, True
    weight[0, 1], flag[0, 1] = np.nan, True
    out = convert(
        tmp_path,
        p0=edit(part, WEIGHT=(part.ds.WEIGHT.dims, weight), FLAG=(part.ds.FLAG.dims, flag)),
    )
    np.testing.assert_allclose(column(out, "WEIGHT")[0], weight[0, 0, 1:].mean(axis=0), rtol=1e-6)
    assert not column(out, "WEIGHT")[1].any()
    assert not column(out, "SIGMA")[1].any()


@pytest.mark.parametrize("flagged", [True, False], ids=["xarray-ms", "xradio"])
@pytest.mark.parametrize("rowchunk", [1, None])
def test_padding_is_not_written_as_rows(tmp_path, caplog, flagged, rowchunk):
    # A scattered gap, and one whole time so that a chunk can be empty.
    part = pad(make_partition(), (0, 1), (2, 0), (2, 1), (2, 2), flagged=flagged)
    with caplog.at_level(logging.INFO, logger="msutils"):
        out = convert(tmp_path, options={"rowchunk": rowchunk}, p0=part)

    kept = [0, 2, 3, 4, 5]
    ds = part.ds
    np.testing.assert_array_equal(column(out, "ANTENNA1"), [0, 1, 0, 0, 1])
    np.testing.assert_array_equal(column(out, "ANTENNA2"), [1, 2, 1, 2, 2])
    np.testing.assert_array_equal(column(out, "TIME") - MJD - T0, [0, 0, 8, 8, 8])
    for name, variable in (("DATA", "VISIBILITY"), ("FLAG", "FLAG"), ("WEIGHT_SPECTRUM", "WEIGHT")):
        values = ds[variable].values.reshape(9, 4, 4)[kept]
        np.testing.assert_array_equal(column(out, name), values)
    np.testing.assert_array_equal(column(out, "UVW"), ds.UVW.values.reshape(9, 3)[kept])
    assert "wrote 5 rows; 4 of 9 samples are padding" in caplog.text


def test_padding_is_recognised_after_its_visibilities_were_filled_in(tmp_path):
    """A model predicted on the MSv4 grid has no gaps, and adds no rows."""
    part = pad(make_partition(groups=("base", "model")), (1, 1))
    filled = part.ds.VISIBILITY_MODEL.fillna(1.0).astype(np.complex64)
    out = convert(tmp_path, p0=edit(part, VISIBILITY_MODEL=filled))
    assert len(column(out, "TIME")) == 8


@pytest.mark.parametrize("finite", ["UVW", "TIME_CENTROID", "EFFECTIVE_INTEGRATION_TIME"])
def test_a_real_row_with_nan_values_is_kept(tmp_path, finite):
    """Padding is NaN in all three; a row missing only some of them is real."""
    part = pad(make_partition(), (1, 1))
    values = part.ds[finite].values.copy()
    values[1, 1] = 5.0
    out = convert(tmp_path, p0=edit(part, **{finite: (part.ds[finite].dims, values)}))
    uvw = column(out, "UVW")
    assert len(uvw) == 9
    assert np.isfinite(uvw[4]).all() == (finite == "UVW")


def test_omitted_content_is_named_in_a_warning(tmp_path, caplog):
    part = make_partition()
    part = edit(part, TRUE_DATA=part.ds.VISIBILITY)
    part["weather_xds"] = part["antenna_xds"].copy()
    with caplog.at_level(logging.WARNING, logger="msutils"):
        convert(tmp_path, p0=part)
    assert "not carried to MSv2: TRUE_DATA, weather_xds" in caplog.text


# --------------------------------------------------------------------------
# what is refused


def _nan_uvw(part):
    """NaN UVW with no TIME_CENTROID or exposure to say whether it is padding."""
    uvw = part.ds.UVW.values.copy()
    uvw[1, 2] = np.nan
    return edit(part, UVW=(part.ds.UVW.dims, uvw, part.ds.UVW.attrs))


def _own_flags(part):
    part = edit(part, FLAG_CORRECTED=part.ds.FLAG)
    part.attrs["data_groups"]["corrected"]["flag"] = "FLAG_CORRECTED"
    return part


def _unknown_interval(part):
    """How xarray-ms exports a partition whose rows have several intervals."""
    part.ds.time.attrs["integration_time"]["data"] = float("nan")
    return part


def _own_field_frame(part):
    """Same numbers, different frame."""
    direction = part["field_and_source_corrected_xds"].ds.FIELD_PHASE_CENTER_DIRECTION
    direction.attrs["frame"] = "icrs"
    return part


def _attrs(part, **attrs):
    part.attrs.update(attrs)
    return part


REFUSED = {
    "unknown data group": (lambda: make_partition(groups=("base", "other")), "data groups"),
    "separate flags": (lambda: _own_flags(make_partition(groups=("base", "corrected"))), "its own"),
    "separate field frame": (
        lambda: _own_field_frame(make_partition(groups=("base", "corrected"))),
        "its own field",
    ),
    "double precision": (
        lambda: edit(p := make_partition(), VISIBILITY=p.ds.VISIBILITY.astype(np.complex128)),
        "losslessly",
    ),
    "single dish": (lambda: _attrs(make_partition(), type="spectrum"), "correlated-interferometer"),
    "mixed integration times": (lambda: _unknown_interval(make_partition()), "integration_time"),
    "text scan name": (lambda: make_partition(scan="first"), "not an integer"),
    "Stokes": (lambda: make_partition(labels=("I", "Q")), "feed-receptor"),
    "unknown frame": (lambda: make_partition(direction_frame="cirs"), "direction frame"),
    "ambiguous gaps": (lambda: _nan_uvw(make_partition()), "cannot be told"),
    "only padding": (
        lambda: pad(make_partition(ntime=1), (0, 0), (0, 1), (0, 2)),
        "only padding",
    ),
    "unflagged NaN weight": (
        lambda: edit(p := make_partition(), WEIGHT=p.ds.WEIGHT * np.nan, FLAG=p.ds.FLAG & False),
        "weights",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_refusals_leave_the_destination_untouched(tmp_path, case):
    build, message = REFUSED[case]
    source = write_set(tmp_path / "in.zarr", p0=build())
    destination = tmp_path / "existing.ms"
    destination.mkdir()
    (destination / "keep").write_text("original")

    with pytest.raises(ValueError, match=message):
        to_msv2(source, str(destination), overwrite=True)

    assert (destination / "keep").read_text() == "original"
    assert sorted(os.listdir(tmp_path)) == ["existing.ms", "in.zarr"]


@pytest.mark.parametrize(
    ("first", "second", "message"),
    [
        ({}, {"direction_frame": "icrs"}, "different FIELD::PHASE_DIR frames"),
        ({"groups": ("base", "corrected")}, {}, "needs a value in every row"),
        ({}, {"angle": 0.5}, "different feeds"),
    ],
)
def test_partitions_one_msv2_cannot_hold_together(tmp_path, first, second, message):
    with pytest.raises(ValueError, match=message):
        convert(tmp_path, p0=make_partition(**first), p1=make_partition(start=T0 + 100, **second))


def test_mapped_mode_names_the_extra_it_needs(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def without_arcae(name, *args, **kwargs):
        if name.split(".")[0] == "arcae":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    source = write_set(tmp_path / "in.zarr", p0=make_partition())
    monkeypatch.setattr(builtins, "__import__", without_arcae)
    with pytest.raises(ImportError, match=r"msutils\[materialize\]"):
        to_msv2(source, str(tmp_path / "out.ms"))


# --------------------------------------------------------------------------
# publishing


@pytest.fixture
def unsupported_rename(monkeypatch, request):
    """``True`` runs a test as if on a filesystem without renameat2 flags."""
    if request.param:
        monkeypatch.setattr(_msv4convert, "_renameat2", lambda *args: False)


both_renames = pytest.mark.parametrize(
    "unsupported_rename", [False, True], indirect=True, ids=["renameat2", "plain rename"]
)


@both_renames
def test_overwrite_replaces_the_whole_table(tmp_path, unsupported_rename):
    source = write_set(tmp_path / "in.zarr", p0=make_partition())
    destination = tmp_path / "out.ms"
    destination.mkdir()
    (destination / "stale").write_text("old")

    with pytest.raises(FileExistsError, match="overwrite=True"):
        to_msv2(source, str(destination))
    info = to_msv2(source, str(destination), overwrite=True)

    assert info.path == str(destination) and info.nrows == 9
    assert not (destination / "stale").exists()
    assert sorted(os.listdir(tmp_path)) == ["in.zarr", "out.ms"]


@both_renames
def test_a_table_that_appears_meanwhile_is_not_replaced(tmp_path, monkeypatch, unsupported_rename):
    source = write_set(tmp_path / "in.zarr", p0=make_partition())
    destination = tmp_path / "out.ms"
    verify = _msv4convert._verify_main

    def verify_while_another_process_writes(*args):
        verify(*args)
        destination.mkdir()
        (destination / "theirs").write_text("x")

    monkeypatch.setattr(_msv4convert, "_verify_main", verify_while_another_process_writes)
    with pytest.raises(FileExistsError):
        to_msv2(source, str(destination))
    assert os.listdir(destination) == ["theirs"]


@both_renames
@pytest.mark.parametrize("theirs", [[], ["theirs"]], ids=["empty", "filled"])
def test_a_table_that_appears_at_the_last_moment_is_not_replaced(
    tmp_path, monkeypatch, unsupported_rename, theirs
):
    """Even between the last existence check and the rename."""
    stage, destination = tmp_path / "stage" / "candidate.ms", tmp_path / "out.ms"
    stage.mkdir(parents=True)
    renameat2 = _msv4convert._renameat2

    def another_process_writes_first(*args):
        destination.mkdir()
        for name in theirs:
            (destination / name).write_text("x")
        return renameat2(*args)

    monkeypatch.setattr(_msv4convert, "_renameat2", another_process_writes_first)
    with pytest.raises(FileExistsError):
        _msv4convert._publish(stage, destination, overwrite=False)
    assert os.listdir(destination) == theirs
    assert stage.exists()


@pytest.fixture
def replaced(tmp_path, monkeypatch):
    """``(stage, destination)`` where publishing over an old table fails."""
    stage, destination = tmp_path / "stage" / "candidate.ms", tmp_path / "out.ms"
    stage.mkdir(parents=True)
    destination.mkdir()
    (destination / "old").write_text("x")
    monkeypatch.setattr(_msv4convert, "_renameat2", lambda *args: False)
    return stage, destination


def test_failed_plain_rename_restores_the_old_table(tmp_path, monkeypatch, replaced):
    stage, destination = replaced
    rename = os.rename

    def fail_to_publish(source, target):
        if source == stage:
            raise OSError(errno.EIO, "broken")
        rename(source, target)

    monkeypatch.setattr(os, "rename", fail_to_publish)
    with pytest.raises(OSError, match="broken"):
        _msv4convert._publish(stage, destination, overwrite=True)
    assert os.listdir(destination) == ["old"]
    assert sorted(os.listdir(tmp_path)) == ["out.ms", "stage"]


def test_old_table_is_kept_when_it_cannot_be_put_back(tmp_path, monkeypatch, replaced):
    """Another process takes the path while the old table is moved aside."""
    stage, destination = replaced
    rename = os.rename

    def another_process_takes_the_path(source, target):
        rename(source, target)
        if source == destination:
            destination.mkdir()
            (destination / "theirs").write_text("x")

    monkeypatch.setattr(os, "rename", another_process_takes_the_path)
    with pytest.raises(RuntimeError, match="the original is at") as failure:
        _msv4convert._publish(stage, destination, overwrite=True)
    assert os.listdir(destination) == ["theirs"]
    kept = str(failure.value).rsplit(" ", 1)[-1]
    assert os.listdir(kept) == ["old"]


def test_default_chunks_allow_for_every_visibility_column(monkeypatch):
    part = make_partition(groups=("base", "corrected", "model"), ntime=12)
    plan = build_plan([part], ["p0"]).partitions[0]
    # 3 baselines x 4 channels x 4 correlations x 8 bytes x 3 columns.
    monkeypatch.setattr(_msv4convert, "_MAX_CHUNK_BYTES", 2 * 3 * 4 * 4 * 8 * 3)
    rows = [len(chunk["TIME"]) for chunk in _msv4convert._chunks(plan, True, None)]
    assert rows == [2 * 3] * 6


def test_rows_that_do_not_read_back_are_not_published(tmp_path, monkeypatch):
    source = write_set(tmp_path / "in.zarr", p0=make_partition())
    write = _msv4convert._write_main

    def write_then_damage(plan, stage, *args):
        written = write(plan, stage, *args)
        with open_table(str(stage), readonly=False) as tab:
            uvw = tab.getcell("UVW", 4)
            tab.putcell("UVW", 4, uvw + 1)
        return written

    monkeypatch.setattr(_msv4convert, "_write_main", write_then_damage)
    with pytest.raises(RuntimeError, match="column UVW rows 0-8 do not read back"):
        to_msv2(source, str(tmp_path / "out.ms"))
    assert os.listdir(tmp_path) == ["in.zarr"]


# --------------------------------------------------------------------------
# round trips through both exporters


def _export_xarray_ms(ms, out):
    pytest.importorskip("xarray_ms", reason="xarray-ms not installed (msutils[xarray-ms])")
    import xarray

    # One partition per spectral window, so each holds several fields.
    tree = xarray.open_datatree(ms, engine="xarray-ms:msv2", partition_schema=["DATA_DESC_ID"])
    tree.to_zarr(out, consolidated=False)
    tree.close()


def _export_xradio(ms, out):
    pytest.importorskip("xradio", reason="xradio not installed (msutils[convert])")
    from msutils.convert import to_msv4

    to_msv4(ms, out)


@pytest.mark.parametrize("missing", [[], [3, 40, 41, 100]], ids=["complete", "missing rows"])
@pytest.mark.parametrize("export", [_export_xarray_ms, _export_xradio])
def test_round_trip(tmp_path, export, missing):
    original = make_ms(tmp_path / "in.ms", add_weight_spectrum=True)
    with open_table(original, readonly=False) as tab:
        tab.removerows(missing)
    source = str(tmp_path / "state.zarr")
    export(original, source)
    restored = str(tmp_path / "out.ms")
    to_msv2(source, restored)

    def rows(path):
        keys = [column(path, n) for n in ("ANTENNA2", "ANTENNA1", "DATA_DESC_ID", "TIME")]
        order = np.lexsort(keys)
        centre = column(path, "PHASE_DIR", "::FIELD")[column(path, "FIELD_ID"), 0]
        names = ("TIME", "SCAN_NUMBER", "UVW", "DATA", "FLAG", "WEIGHT", "WEIGHT_SPECTRUM")
        return {"centre": centre[order], **{n: column(path, n)[order] for n in names}}

    before, after = rows(original), rows(restored)
    assert len(before["TIME"]) == 216 - len(missing)
    for name in before:
        np.testing.assert_array_equal(after[name], before[name], err_msg=name)
