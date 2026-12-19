"""Exact-native reconstruction using independent casacore read-back.

Tests that need no optional stack (native_logical_id, the capture refusals it
shares, the metadata codecs) run on the bare install; bundle tests need zarr
(``msutils[msv4]``) and restoration tests arcae (``msutils[exact-native]``).
"""

import json
import os
import shutil
import subprocess
import sys
import warnings

import msfactory
import numpy as np
import pytest
from casacore.tables import (
    makearrcoldesc,
    makescacoldesc,
    maketabdesc,
    table,
    tabledefinehypercolumn,
)
from click.testing import CliRunner
from msfactory import make_ms

from msutils import _native_preservation as native
from msutils._native_preservation import (
    NativePreservationIds,
    NativePreservationRefusal,
    _decode,
    _encode,
    _manager_identity,
    _native_tree_id,
    capture_native_preservation,
    materialize_exact_native,
    native_logical_id,
    plan_reconstruction,
    verify_native_preservation,
)
from msutils.cli import cli
from msutils.convert import to_msv2
from msutils.logical import _ArrayHasher


@pytest.fixture
def zarr_lib():
    return pytest.importorskip("zarr", reason="exact-native bundles need msutils[msv4]")


@pytest.fixture
def arcae():
    return pytest.importorskip(
        "arcae", reason="exact-native restoration needs msutils[exact-native]"
    )


def test_manager_identity_excludes_only_standard_stman_index_length():
    source = {
        "*1": {
            "TYPE": "StandardStMan",
            "NAME": "StandardStMan",
            "COLUMNS": ["DATA"],
            "SPEC": {"BUCKETSIZE": 4228, "IndexLength": 394},
        }
    }
    reconstructed = {
        "*1": {
            "TYPE": "StandardStMan",
            "NAME": "StandardStMan",
            "COLUMNS": ["DATA"],
            "SPEC": {"BUCKETSIZE": 4228, "IndexLength": 134},
        }
    }
    assert _manager_identity(source) == _manager_identity(reconstructed)
    for manager in (source["*1"], reconstructed["*1"]):
        manager["SEQNR"] = 0
    reconstructed["*1"]["SEQNR"] = 1
    assert _manager_identity(source) != _manager_identity(reconstructed)
    for model in (native.NATIVE_MODEL_V2, native.NATIVE_MODEL_V3):
        assert _manager_identity(source, model) == _manager_identity(reconstructed, model)
    reconstructed["*1"]["SEQNR"] = 0
    reconstructed["*1"]["SPEC"]["BUCKETSIZE"] = 8192
    assert _manager_identity(source) != _manager_identity(reconstructed)
    assert source["*1"]["SPEC"]["IndexLength"] == 394


def _ms(tmp_path, *, ntime=1, set_category=True, name="source.ms"):
    source = tmp_path / name
    make_ms(
        source, nant=2, ntime=ntime, nspw=1, nfield=1, nscan_per_field=1, add_weight_spectrum=True
    )
    if set_category:
        with table(str(source), readonly=False, ack=False) as tab:
            tab.putcolkeyword("FLAG_CATEGORY", "CATEGORY", np.asarray(["test"]))
    return source


def _source(tmp_path, *, ntime=1, set_category=True):
    import zarr

    source = _ms(tmp_path, ntime=ntime, set_category=set_category)
    state = tmp_path / "state.zarr"
    group = zarr.group(str(state))
    group.create_array("VISIBILITY", data=np.zeros((1, 1, 1, 1), dtype=np.complex64))
    return source, state


def _manifest(bundle):
    return json.loads((bundle / "manifest.json").read_text())


def _write_manifest(bundle, manifest):
    (bundle / "manifest.json").write_text(json.dumps(manifest))


def _refusal(code, fn, *args, **kwargs):
    with pytest.raises(NativePreservationRefusal) as exc:
        fn(*args, **kwargs)
    assert exc.value.code == code, exc.value
    return exc.value


# --------------------------------------------------------------------------
# Profile refusals (shared by capture and native_logical_id; base install)


def _add_variable(source, cells):
    with table(str(source), readonly=False, ack=False) as tab:
        tab.addcols(makearrcoldesc("CUSTOM_VARIABLE", 0.0, ndim=1, valuetype="float"))
        for row, value in cells.items():
            tab.putcell("CUSTOM_VARIABLE", row, np.asarray(value, dtype=np.float32))


PROFILE_CASES = {
    "mixed-definedness": (2, {0: [1.0, 2.0]}, 1),
    "ragged-cell": (2, {0: [1.0, 2.0], 1: [3.0]}, 1),
    "six-row-mixed": (6, {row: np.arange(row + 1) for row in range(5)}, 5),
}


@pytest.mark.parametrize("case", sorted(PROFILE_CASES))
def test_native_logical_id_shares_the_capture_refusals(tmp_path, case):
    ntime, cells, row = PROFILE_CASES[case]
    source = _ms(tmp_path, ntime=ntime)
    _add_variable(source, cells)
    refusal = _refusal(
        case.replace("six-row-mixed", "mixed-definedness"), native_logical_id, source
    )
    assert (refusal.table, refusal.column, refusal.row) == ("MAIN", "CUSTOM_VARIABLE", row)


def test_native_logical_id_accepts_a_uniform_variable_column(tmp_path, monkeypatch):
    """A non-FixedShape column whose cells all share one shape is accepted.

    getcolshapestring reports one shape string per row for such a column, so
    _cell_shape takes its full per-row scan (a FixedShape column reports a
    single string and skips it); a small _SHAPE_ROWS forces several batches.
    The dtype-matrix restoration test covers the same path with the optional
    stacks -- this pins it on the base install.
    """
    monkeypatch.setattr(native, "_SHAPE_ROWS", 3)
    source = _ms(tmp_path, ntime=8)
    with table(str(source), ack=False) as tab:
        cells = {row: [1.0, 2.0, 3.0] for row in range(tab.nrows())}
    _add_variable(source, cells)
    identity = native_logical_id(source)
    assert identity == native_logical_id(source)
    assert identity.startswith("msutils-logical-hash/v1:")


def _add_complete_row(tab):
    """Append a row, defining every cell that is defined in row 0.

    A new row leaves variable-shape cells undefined, which the profile would
    refuse as mixed definedness rather than hash.
    """
    tab.addrows(1)
    for column in tab.colnames():
        if tab.iscelldefined(column, 0) and not tab.iscelldefined(column, 1):
            tab.putcell(column, 1, tab.getcell(column, 0))


def test_native_logical_id_is_deterministic_and_content_sensitive(tmp_path):
    base = _ms(tmp_path)
    identity = native_logical_id(base)
    assert identity == native_logical_id(base)
    assert identity.startswith("msutils-logical-hash/v1:")
    copy = tmp_path / "copy.ms"
    shutil.copytree(base, copy)
    assert native_logical_id(copy) == identity
    edits = {
        "cell": lambda tab: tab.putcell("TIME", 0, tab.getcell("TIME", 0) + 1e-6),
        "keyword": lambda tab: tab.putkeyword("SHINOBI_FIXTURE", "x"),
        "column-keyword": lambda tab: tab.putcolkeyword("DATA", "QuantumUnits", np.asarray(["Jy"])),
        "row": _add_complete_row,
    }
    seen = {identity}
    for name, edit in edits.items():
        variant = tmp_path / f"{name}.ms"
        shutil.copytree(base, variant)
        with table(str(variant), readonly=False, ack=False) as tab:
            edit(tab)
        changed = native_logical_id(variant)
        assert changed not in seen, name
        seen.add(changed)


def test_native_logical_id_needs_no_optional_stack(tmp_path):
    source = _ms(tmp_path)
    code = (
        "import sys, msutils;"
        "print(msutils.native_logical_id(sys.argv[1]));"
        "print(','.join(m for m in ('arcae', 'zarr', 'xarray', 'dask', 'daskms') if m in sys.modules))"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    result = subprocess.run(
        [sys.executable, "-c", code, str(source)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    identity, loaded = result.stdout.splitlines()
    assert identity == native_logical_id(source)
    assert loaded == ""


def test_native_tree_id_ignores_only_index_length(tmp_path):
    source = _ms(tmp_path)
    paths = native._closure(source)
    with native._read_locked(paths) as handles:
        tables = native._read_native(handles, paths, source, None, None)
    base = _native_tree_id(tables)

    def with_spec(key, value):
        doctored = json.loads(json.dumps(tables))
        managers = _decode(doctored[0]["managers"])
        standard = next(m for m in managers.values() if m["TYPE"] == "StandardStMan")
        assert key in standard["SPEC"]
        standard["SPEC"][key] = value
        doctored[0]["managers"] = _encode(managers)
        return _native_tree_id(doctored)

    assert with_spec("IndexLength", 12345) == base
    assert with_spec("BUCKETSIZE", 12345) != base


def test_unsupported_value_type_is_refused_before_reading(tmp_path, monkeypatch):
    # python-casacore cannot create a ushort column at all, so the unsupported
    # type is simulated by narrowing the supported map.
    source = _ms(tmp_path)
    monkeypatch.setattr(
        native, "_VALUE_TYPES", {k: v for k, v in native._VALUE_TYPES.items() if k != "double"}
    )
    refusal = _refusal("column-type", native_logical_id, source)
    assert (refusal.table, refusal.column) == ("MAIN", "UVW")


@pytest.mark.parametrize("name", ["__X", "data"])
def test_reserved_and_case_colliding_names_are_refused(tmp_path, name):
    source = _ms(tmp_path)
    with table(str(source), readonly=False, ack=False) as tab:
        tab.addcols(makescacoldesc(name, 0.0))
    refusal = _refusal("unsupported-name", native_logical_id, source)
    assert (refusal.table, refusal.column) == ("MAIN", name)


def test_metadata_dict_cannot_impersonate_a_codec_tag():
    value = {"kind": "float", "hex": "0x1.0p+0"}
    assert _decode(_encode(value)) == value


@pytest.mark.parametrize(
    "envelope",
    [
        {"$type": "array", "dtype": "<f8", "shape": [2**40], "base64": ""},
        {"$type": "array", "dtype": "<f8", "shape": [0, 2**40], "base64": ""},
        {"$type": "array", "dtype": "O", "shape": [1], "base64": "AAAAAA=="},
        {"$type": "array", "dtype": "<f8", "shape": [2], "base64": "AAAAAA=="},
        {"$type": "array", "dtype": "<f8", "shape": [1], "base64": "AAAAAA=="},
        {"$type": "text-array", "dtype": "<U100000000", "shape": [1], "items": ["x"]},
        {"$type": "text-array", "dtype": "<U4", "shape": [2], "items": ["x"]},
    ],
)
def test_metadata_decoder_refuses_unbounded_or_malformed_arrays(envelope):
    with pytest.raises(NativePreservationRefusal):
        _decode(envelope)


# --------------------------------------------------------------------------
# Capture


def test_capture_refuses_mixed_undefinedness_without_a_bundle(zarr_lib, tmp_path):
    source, state = _source(tmp_path, ntime=2)
    _add_variable(source, {0: [1.0, 2.0]})
    bundle = tmp_path / "bundle"
    refusal = _refusal("mixed-definedness", capture_native_preservation, source, state, bundle)
    assert (refusal.table, refusal.column, refusal.row) == ("MAIN", "CUSTOM_VARIABLE", 1)
    assert not bundle.exists()


def test_six_row_custom_variable_refuses_without_target(zarr_lib, tmp_path):
    source, state = _source(tmp_path, ntime=6)
    _add_variable(source, {row: np.arange(row + 1) for row in range(5)})
    refusal = _refusal(
        "mixed-definedness", capture_native_preservation, source, state, tmp_path / "bundle"
    )
    assert (refusal.column, refusal.row) == ("CUSTOM_VARIABLE", 5)
    assert not (tmp_path / "bundle").exists()


def test_ordinary_capture_completes_with_user_locks(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    bundle = tmp_path / "bundle"
    command = [
        sys.executable,
        "-c",
        "from msutils import capture_native_preservation; import sys; capture_native_preservation(*sys.argv[1:])",
        str(source),
        str(state),
        str(bundle),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
    assert plan_reconstruction(state, bundle).tables[0]["id"] == "MAIN"


@pytest.mark.parametrize("kind", ["column", "keyword", "reference"])
def test_capture_refuses_names_outside_planner_profile(zarr_lib, tmp_path, kind):
    source, state = _source(tmp_path)
    with table(str(source), readonly=False, ack=False) as tab:
        if kind == "column":
            tab.addcols(makearrcoldesc("A-B", 0.0, ndim=1, valuetype="float"))
        elif kind == "keyword":
            tab.putkeyword("K-X", "ordinary")
        else:
            tab.putkeyword("A-B", tab.getkeyword("ANTENNA"))
    bundle = tmp_path / "bundle"
    with pytest.raises(NativePreservationRefusal, match="unsupported-name"):
        capture_native_preservation(source, state, bundle)
    assert not bundle.exists()


def test_capture_refuses_chunk_above_ceiling(zarr_lib, tmp_path, monkeypatch):
    source, state = _source(tmp_path)
    monkeypatch.setattr(native, "_MAX_CHUNK_BYTES", 1)
    bundle = tmp_path / "bundle"
    refusal = _refusal("chunk-size", capture_native_preservation, source, state, bundle)
    assert (refusal.table, refusal.column, refusal.row) == ("MAIN", "UVW", 0)
    assert not bundle.exists()


@pytest.mark.parametrize(
    ("ceiling", "value", "column"),
    [("_MAX_CHUNK_BYTES", 1, "UVW"), ("_MAX_STRING_CHUNK_ELEMENTS", 0, "TYPE")],
)
def test_payload_ceilings_do_not_limit_native_identity(
    zarr_lib, tmp_path, monkeypatch, ceiling, value, column
):
    """The chunk ceilings bound what a payload stores, not what an MS may
    contain: capture refuses, native_logical_id still identifies the MS."""
    source, state = _source(tmp_path)
    identity = native_logical_id(source)
    monkeypatch.setattr(native, ceiling, value)
    refusal = _refusal("chunk-size", capture_native_preservation, source, state, tmp_path / "b")
    assert refusal.column == column
    monkeypatch.setattr(native, "_READ_BYTES", 1)  # one row per identity read
    assert native_logical_id(source) == identity


@pytest.mark.parametrize("block_rows", [0, -1, True, 1.5])
def test_capture_validates_block_rows(zarr_lib, tmp_path, block_rows):
    source, state = _source(tmp_path)
    with pytest.raises(ValueError, match="block_rows"):
        capture_native_preservation(source, state, tmp_path / "bundle", block_rows=block_rows)


def test_auto_chunking_targets_a_decoded_size(monkeypatch):
    assert native._chunk_rows("float64", (), 10**9, None, "MAIN", "TIME") == 8 * 1024 * 1024
    assert native._chunk_rows("complex64", (32768, 4), 10**9, None, "MAIN", "DATA") == 64
    assert native._chunk_rows("float64", (), 5, None, "MAIN", "TIME") == 5
    assert native._chunk_rows("string", (), 10**6, None, "T", "NAME") == 4096
    assert native._chunk_rows("float64", (), 100, 7, "MAIN", "TIME") == 7
    monkeypatch.setattr(native, "_MAX_STRING_CHUNK_ELEMENTS", 10)
    with pytest.raises(NativePreservationRefusal, match="chunk-size"):
        native._chunk_rows("string", (4,), 100, 3, "T", "NAME")


def test_capture_refuses_source_change_during_read(zarr_lib, tmp_path, monkeypatch):
    source, state = _source(tmp_path)
    original = native._capture_table
    changed = False

    def changing_capture(*args):
        nonlocal changed
        result = original(*args)
        if not changed:
            (source / "external-mutation").write_text("changed while reading")
            changed = True
        return result

    monkeypatch.setattr(native, "_capture_table", changing_capture)
    with pytest.raises(NativePreservationRefusal, match="source-changed"):
        capture_native_preservation(source, state, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_capture_preserves_native_typed_empty_keyword(zarr_lib, arcae, tmp_path):
    source, state = _source(tmp_path, set_category=False)
    with table(str(source), readonly=False, ack=False) as tab:
        tab.putcolkeyword("DATA", "EMPTY_NUMERIC", np.empty((0,), dtype=np.float64))
    with table(str(source / "HISTORY"), readonly=False, ack=False) as tab:
        assert tab.nrows() == 0
        tab.putcolkeyword("MESSAGE", "EMPTY_TEXT", np.empty((0,), dtype="U1"))
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    assert manifest["profile"] == native.PROFILE_V2
    assert manifest["native_model"] == native.NATIVE_MODEL_V2
    desc = _decode(manifest["tables"][0]["descriptor"])
    assert desc["FLAG_CATEGORY"]["keywords"]["CATEGORY"].dtype.kind == "U"
    assert desc["FLAG_CATEGORY"]["keywords"]["CATEGORY"].shape == (0,)
    assert desc["DATA"]["keywords"]["EMPTY_NUMERIC"].dtype == np.float64
    history = next(item for item in manifest["tables"] if item["id"] == "HISTORY")
    assert _decode(history["descriptor"])["MESSAGE"]["keywords"]["EMPTY_TEXT"].shape == (0,)
    ids = verify_native_preservation(state, bundle)
    assert ids.profile == native.PROFILE_V2
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    assert native_logical_id(target) == ids.native_logical_id


@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.int16,
        np.int32,
        np.uint32,
        np.int64,
        np.float32,
        np.float64,
        np.complex64,
        np.complex128,
    ],
)
def test_native_empty_numeric_keyword_dtype_is_preserved(zarr_lib, arcae, tmp_path, dtype):
    source, state = _source(tmp_path)
    with table(str(source), readonly=False, ack=False) as tab:
        tab.putcolkeyword("DATA", "EMPTY_NATIVE_TYPE", np.empty((0,), dtype=dtype))
        native_value = tab.getcolkeyword("DATA", "EMPTY_NATIVE_TYPE")
        assert isinstance(native_value, np.ndarray)
        assert native_value.dtype == np.dtype(dtype)
        assert native_value.shape == (0,)
        # This independent TaQL result documents why its descriptor cannot
        # override the dtype already present in python-casacore's ndarray.
        with native._tables.query("SELECT DATA::EMPTY_NATIVE_TYPE AS V FROM $1", [tab]) as result:
            assert isinstance(result.getcoldesc("V")["valueType"], str)
    source_id = native_logical_id(source)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    assert manifest["profile"] == native.PROFILE_V2
    preserved = _decode(manifest["tables"][0]["descriptor"])["DATA"]["keywords"][
        "EMPTY_NATIVE_TYPE"
    ]
    assert preserved.dtype == np.dtype(dtype) and preserved.shape == (0,)
    assert verify_native_preservation(state, bundle).native_logical_id == source_id
    source.rename(tmp_path / "source-hidden.ms")
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    with table(str(target), ack=False) as tab:
        restored = tab.getcolkeyword("DATA", "EMPTY_NATIVE_TYPE")
        assert isinstance(restored, np.ndarray)
        assert restored.dtype == np.dtype(dtype) and restored.shape == (0,)
    assert native_logical_id(target) == source_id


def test_empty_numeric_keyword_dtype_changes_native_id(tmp_path):
    source = _ms(tmp_path)
    other = tmp_path / "other.ms"
    shutil.copytree(source, other)
    with table(str(source), readonly=False, ack=False) as tab:
        tab.putcolkeyword("DATA", "EMPTY_NATIVE_TYPE", np.empty((0,), dtype=np.float32))
    with table(str(other), readonly=False, ack=False) as tab:
        tab.putcolkeyword("DATA", "EMPTY_NATIVE_TYPE", np.empty((0,), dtype=np.float64))
    assert native_logical_id(source) != native_logical_id(other)


@pytest.mark.parametrize("value_type,dtype", [("double", np.float64), ("string", "U1")])
def test_defined_zero_length_cell_restores_and_differs_from_undefined(
    zarr_lib, arcae, tmp_path, value_type, dtype
):
    source, state = _source(tmp_path, set_category=False)
    with table(str(source), readonly=False, ack=False) as tab:
        tab.addcols(
            makearrcoldesc(
                "EMPTY", "" if value_type == "string" else 0.0, ndim=1, valuetype=value_type
            )
        )
        tab.putcell("EMPTY", 0, np.empty((0,), dtype=dtype))
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    column = next(c for c in _manifest(bundle)["tables"][0]["columns"] if c["name"] == "EMPTY")
    assert column["defined"] and column["shape"] == [0]
    source_id = native_logical_id(source)
    source.rename(tmp_path / "source-hidden.ms")
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    with table(str(target), ack=False) as tab:
        assert tab.iscelldefined("EMPTY", 0)
        cell = tab.getcell("EMPTY", 0)
        assert (tuple(cell["shape"]) if isinstance(cell, dict) else np.asarray(cell).shape) == (0,)
    assert source_id == native_logical_id(target)


def test_v2_bundle_rejects_mismatched_profile_and_model(zarr_lib, tmp_path):
    source, state = _source(tmp_path, set_category=False)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    assert manifest["profile"] == native.PROFILE_V2
    for profile, model in (
        (native.PROFILE, native.NATIVE_MODEL_V2),
        (native.PROFILE_V2, native.NATIVE_MODEL),
        (native.PROFILE, native.NATIVE_MODEL),
        (native.PROFILE_V2, native.NATIVE_MODEL_V3),
        (native.PROFILE_V3, native.NATIVE_MODEL_V2),
        (native.PROFILE_V3, native.NATIVE_MODEL_V3),
    ):
        changed = dict(manifest, profile=profile, native_model=model)
        _write_manifest(bundle, changed)
        _refusal("bundle-version", verify_native_preservation, state, bundle)
    _write_manifest(bundle, manifest)


def test_tiled_column_and_shape_managers_restore(zarr_lib, arcae, tmp_path):
    source, state = _source(tmp_path, ntime=4, set_category=False)
    with table(str(source), readonly=False, ack=False) as tab:
        for kind, name, shape in (
            ("TiledColumnStMan", "TILED_COLUMN", [2, 3]),
            ("TiledShapeStMan", "TILED_SHAPE", None),
        ):
            desc = makearrcoldesc(name, 0j, shape=shape or [], ndim=2, valuetype="complex")
            desc["desc"]["dataManagerType"] = kind
            desc["desc"]["dataManagerGroup"] = name
            tab.addcols(
                desc,
                {
                    "TYPE": kind,
                    "NAME": name,
                    "COLUMNS": [name],
                    "SPEC": {"DEFAULTTILESHAPE": [2, 2, 2]},
                },
            )
            for row in range(tab.nrows()):
                tab.putcell(name, row, np.full((2, 3), row + 1j, dtype=np.complex64))
        source_managers = tab.getdminfo()
    assert {m["TYPE"] for m in source_managers.values()} >= {"TiledColumnStMan", "TiledShapeStMan"}
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    assert manifest["profile"] == native.PROFILE_V2
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    _assert_same_tables(source, target, [""])
    with table(str(target), ack=False) as tab:
        assert _encode(_manager_identity(tab.getdminfo(), native.NATIVE_MODEL_V2)) == _encode(
            _manager_identity(source_managers, native.NATIVE_MODEL_V2)
        )
    assert native_logical_id(source) == native_logical_id(target)


@pytest.mark.parametrize("location", ["ms", "zarr", "linked-ms"])
def test_capture_refuses_contained_bundle_before_creating_it(zarr_lib, tmp_path, location):
    source, state = _source(tmp_path)
    if location == "ms":
        destination = source / "bundle"
    elif location == "zarr":
        destination = state / "bundle"
    else:
        alias = tmp_path / "alias"
        alias.symlink_to(source, target_is_directory=True)
        destination = alias / "bundle"
    with pytest.raises(NativePreservationRefusal, match="bundle-contained"):
        capture_native_preservation(source, state, destination)
    assert not destination.exists()


def test_capture_refuses_marker_only_zarr(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    (state / "VISIBILITY" / "zarr.json").unlink()
    with pytest.raises(NativePreservationRefusal, match="zarr-extra-entry"):
        capture_native_preservation(source, state, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_capture_refuses_a_zarr_v2_msv4_tree(zarr_lib, tmp_path):
    """Both trees must be Zarr v3: a v2 MSv4 tree has to be re-exported."""
    source = _ms(tmp_path)
    state = tmp_path / "v2.zarr"
    group = zarr_lib.open_group(str(state), mode="w", zarr_format=2)
    group.create_array("VISIBILITY", shape=(1,), dtype="complex64")
    refusal = _refusal(
        "zarr-format", capture_native_preservation, source, state, tmp_path / "bundle"
    )
    assert refusal.reason.startswith("msv4: ") and "zarr_format=3" in refusal.reason
    assert not (tmp_path / "bundle").exists()


def test_capture_refuses_msv4_tree_without_arrays(zarr_lib, tmp_path):
    source = _ms(tmp_path)
    state = tmp_path / "empty.zarr"
    zarr_lib.group(str(state))
    _refusal("zarr-empty", capture_native_preservation, source, state, tmp_path / "bundle")


def test_capture_readback_guard_catches_a_silently_altered_payload(zarr_lib, tmp_path, monkeypatch):
    source, state = _source(tmp_path, ntime=2)
    original = native._PayloadSink.column

    class Altering:
        def __init__(self, array):
            self._array = array

        def __setitem__(self, index, values):
            values = values.copy()
            values.reshape(-1)[0] = values.reshape(-1)[0] + 1
            self._array[index] = values

    def column(self, table_id, name, *args):
        array = original(self, table_id, name, *args)
        return Altering(array) if (table_id, name) == ("MAIN", "TIME") else array

    monkeypatch.setattr(native._PayloadSink, "column", column)
    bundle = tmp_path / "bundle"
    refusal = _refusal("payload-readback", capture_native_preservation, source, state, bundle)
    assert (refusal.table, refusal.column) == ("MAIN", "TIME")
    assert not bundle.exists()
    assert not list(tmp_path.glob(".bundle.*"))


def test_bundle_layout_manifest_and_payload_types(zarr_lib, tmp_path):
    source, state = _source(tmp_path, ntime=2)
    with table(str(source), readonly=False, ack=False) as tab:
        tab.addcols(makescacoldesc("CUSTOM_UCHAR", 0, valuetype="uchar"))
        tab.putcol("CUSTOM_UCHAR", np.asarray([0, 255], dtype=np.uint8))
        tab.addcols(makearrcoldesc("CUSTOM_UNWRITTEN", 0.0, ndim=1, valuetype="float"))
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    assert sorted(os.listdir(bundle)) == ["manifest.json", "native.zarr"]
    manifest = _manifest(bundle)
    assert manifest["schema"] == "msutils-native-preservation/v3"
    assert manifest["profile"] == "fixed-shape-defined-or-empty/v1"
    assert manifest["hash"] == "msutils-logical-hash/v1"
    assert manifest["payload"]["path"] == "native.zarr"
    payload = bundle / "native.zarr"
    tables = {item["id"]: item for item in manifest["tables"]}
    assert set(os.listdir(payload)) == {"zarr.json", *tables}
    columns = {col["name"]: col for col in tables["MAIN"]["columns"]}
    with table(str(source), ack=False) as tab:
        assert [col["name"] for col in tables["MAIN"]["columns"]] == tab.colnames()

    def meta(*parts):
        return json.loads(payload.joinpath(*parts, "zarr.json").read_text())

    assert meta("MAIN", "FLAG")["data_type"] == "bool"
    assert meta("MAIN", "CUSTOM_UCHAR")["data_type"] == "uint8"
    assert columns["CUSTOM_UCHAR"]["dtype"] == "uint8"
    assert meta("ANTENNA", "NAME")["data_type"] == "string"
    assert meta("MAIN", "DATA")["data_type"] == "complex64"
    for name in ("CUSTOM_UNWRITTEN", "FLAG_CATEGORY"):
        assert columns[name] == {
            "name": name,
            "defined": False,
            "shape": None,
            "dtype": "float32" if name == "CUSTOM_UNWRITTEN" else "bool",
            "digest": None,
        }
        assert not (payload / "MAIN" / name).exists()
    assert tables["POINTING"]["rows"] == 0
    assert all(not col["defined"] for col in tables["POINTING"]["columns"])
    assert sorted(os.listdir(payload / "POINTING")) == ["zarr.json"]
    array = meta("MAIN", "TIME")
    assert array["attributes"] == {} and "dimension_names" not in array
    assert [codec["name"] for codec in array["codecs"]] == ["bytes", "zstd"]


def test_bundle_binds_the_three_logical_ids(zarr_lib, tmp_path):
    from msutils import logical_id

    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    assert manifest["msv4"]["logical_id"] == logical_id(state)
    assert manifest["payload"]["logical_id"] == logical_id(bundle / "native.zarr")
    assert manifest["native_logical_id"] == native_logical_id(source)
    ids = verify_native_preservation(state, bundle)
    assert ids == NativePreservationIds(
        manifest["msv4"]["logical_id"],
        manifest["payload"]["logical_id"],
        manifest["native_logical_id"],
    )
    # Chunking is a storage choice: it never enters an ID.
    other = capture_native_preservation(source, state, tmp_path / "other", block_rows=1)
    assert verify_native_preservation(state, other) == ids


# --------------------------------------------------------------------------
# Planning refusals


def test_plan_refuses_v1_bundles_with_an_actionable_message(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    manifest["schema"] = "msutils-native-preservation/v1"
    _write_manifest(bundle, manifest)
    refusal = _refusal("bundle-version", plan_reconstruction, state, bundle)
    assert "capture_native_preservation" in refusal.reason and "v3" in refusal.reason
    manifest["schema"] = "msutils-native-preservation/v3"
    _write_manifest(bundle, manifest)
    (bundle / "cells").mkdir()
    _refusal("bundle-version", plan_reconstruction, state, bundle)


@pytest.mark.parametrize("key", ["schema", "profile", "hash", "native_model"])
def test_plan_refuses_unknown_versions(zarr_lib, tmp_path, key):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    manifest[key] = manifest[key] + "-future"
    _write_manifest(bundle, manifest)
    _refusal("bundle-version", plan_reconstruction, state, bundle)


def test_plan_refuses_extra_bundle_entries(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    (bundle / "sidecar.json").write_text("{}")
    _refusal("bundle-extra-entry", plan_reconstruction, state, bundle)


def test_plan_refuses_tampered_zarr_and_payload(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    assert plan_reconstruction(state, bundle).tables[0]["id"] == "MAIN"
    marker = state / "zarr.json"
    original = marker.read_bytes()
    marker.write_text('{"zarr_format":99}')
    _refusal("zarr-format", plan_reconstruction, state, bundle)
    marker.write_bytes(original)
    chunk = next((bundle / "native.zarr" / "MAIN" / "TIME" / "c").rglob("0"))
    saved = chunk.read_bytes()
    chunk.write_bytes(b"tampered")
    _refusal("zarr-unreadable", plan_reconstruction, state, bundle)
    chunk.write_bytes(saved)
    time = zarr_lib.open_array(
        zarr_lib.storage.LocalStore(str(bundle / "native.zarr" / "MAIN" / "TIME")), mode="r+"
    )
    time[0] = time[0] + 1.0
    refusal = _refusal("payload-changed", plan_reconstruction, state, bundle)
    assert (refusal.table, refusal.column) == ("MAIN", "TIME")


def test_plan_refuses_changed_msv4_content(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    document = json.loads((state / "VISIBILITY" / "zarr.json").read_text())
    document["attributes"] = {"units": "Jy"}
    (state / "VISIBILITY" / "zarr.json").write_text(json.dumps(document))
    _refusal("zarr-changed", plan_reconstruction, state, bundle)


def test_plan_refuses_incomplete_coverage(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    manifest["coverage"].pop()
    _write_manifest(bundle, manifest)
    with pytest.raises(NativePreservationRefusal, match="coverage"):
        plan_reconstruction(state, bundle)


def _flip(hex_id):
    prefix, digest = hex_id[:-1], hex_id[-1]
    return prefix + ("0" if digest != "0" else "1")


MANIFEST_DAMAGE = {
    "bad-rows": (lambda m, main, col: main.update(rows="six"), "row-count"),
    "bad-digest": (lambda m, main, col: col.update(digest="x" * 64), "bundle-column"),
    "missing-digest": (lambda m, main, col: col.update(digest=None), "bundle-column"),
    "wrong-dtype": (lambda m, main, col: col.update(dtype="float32"), "bundle-column"),
    "escape-path": (lambda m, main, col: m["payload"].update(path="../x"), "bundle-manifest"),
    "bad-id": (lambda m, main, col: m.update(native_logical_id="sha256:0"), "bundle-manifest"),
    "extra-key": (lambda m, main, col: m.update(block_rows=64), "bundle-manifest"),
    "column-digest": (
        lambda m, main, col: col.update(digest=_flip(col["digest"])),
        "payload-changed",
    ),
    "native-id": (
        lambda m, main, col: m.update(native_logical_id=_flip(m["native_logical_id"])),
        "bundle-integrity",
    ),
    "payload-id": (
        lambda m, main, col: m["payload"].update(logical_id=_flip(m["payload"]["logical_id"])),
        "bundle-integrity",
    ),
    "msv4-id": (
        lambda m, main, col: m["msv4"].update(logical_id=_flip(m["msv4"]["logical_id"])),
        "zarr-changed",
    ),
}


@pytest.mark.parametrize("damage", sorted(MANIFEST_DAMAGE))
def test_plan_refuses_malformed_or_edited_manifest(zarr_lib, tmp_path, damage):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    main = manifest["tables"][0]
    col = next(col for col in main["columns"] if col["name"] == "TIME")
    fn, code = MANIFEST_DAMAGE[damage]
    fn(manifest, main, col)
    _write_manifest(bundle, manifest)
    _refusal(code, plan_reconstruction, state, bundle)


def test_plan_refuses_a_manifest_with_duplicate_keys(zarr_lib, tmp_path):
    """logical.py refuses duplicate keys in zarr.json; the manifest parser
    applies the same check rather than silently keeping the last value."""
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    text = (bundle / "manifest.json").read_text()
    pair = '"profile":"fixed-shape-defined-or-empty/v1"'
    assert text.count(pair) == 1
    (bundle / "manifest.json").write_text(text.replace(pair, f"{pair},{pair}"))
    _refusal("bundle-invalid", plan_reconstruction, state, bundle)


def _swap_first_columns(manifest):
    columns = manifest["tables"][0]["columns"]
    columns[0], columns[1] = columns[1], columns[0]


RECORD_DAMAGE = {
    "column-order": (_swap_first_columns, "column-coverage"),
    "table-extra-key": (lambda m: m["tables"][0].update(block_rows=64), "bundle-table"),
    "table-missing-key": (lambda m: m["tables"][1].pop("components"), "bundle-table"),
    "column-extra-key": (
        lambda m: m["tables"][0]["columns"][0].update(blocks=[]),
        "bundle-column",
    ),
}


@pytest.mark.parametrize("damage", sorted(RECORD_DAMAGE))
def test_plan_refuses_records_verification_would_reject(zarr_lib, tmp_path, damage):
    """Planning (and so verify_native_preservation) must refuse every record
    shape that verification would only reject after writing the target."""
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    fn, code = RECORD_DAMAGE[damage]
    fn(manifest)
    _write_manifest(bundle, manifest)
    _refusal(code, verify_native_preservation, state, bundle)
    target = tmp_path / "target.ms"
    _refusal(code, materialize_exact_native, state, target, bundle)
    assert not target.exists()
    assert not list(tmp_path.glob(".target.ms.*"))


def test_expected_native_id_mismatch_refuses_before_writing(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    recorded = _manifest(bundle)["native_logical_id"]
    target = tmp_path / "target.ms"

    class RecordingWriter:
        called = False

        def write(self, plan, destination):
            RecordingWriter.called = True

    refusal = _refusal(
        "native-id-mismatch",
        materialize_exact_native,
        state,
        target,
        bundle,
        writer=RecordingWriter(),
        expected_native_logical_id=_flip(recorded),
    )
    assert recorded in refusal.reason
    assert not RecordingWriter.called
    assert not target.exists()
    assert not list(tmp_path.glob(".target.ms.*"))
    with pytest.raises(NativePreservationRefusal, match="native-id-mismatch"):
        to_msv2(
            str(state),
            str(target),
            fidelity="exact-native-v1",
            preservation=str(bundle),
            expected_native_logical_id=_flip(recorded),
        )
    assert not target.exists()


def test_expected_native_id_is_exact_mode_only(tmp_path):
    with pytest.raises(ValueError, match="expected_native_logical_id"):
        to_msv2(
            str(tmp_path / "state.zarr"),
            str(tmp_path / "target.ms"),
            expected_native_logical_id="msutils-logical-hash/v1:" + "0" * 64,
        )


def test_plan_refuses_symlink_inside_payload(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    chunk = next(
        p
        for p in (bundle / "native.zarr" / "MAIN" / "TIME").rglob("*")
        if p.is_file() and p.name != "zarr.json"
    )
    external = tmp_path / "external"
    external.write_bytes(chunk.read_bytes())
    chunk.unlink()
    chunk.symlink_to(external)
    _refusal("zarr-symlink", plan_reconstruction, state, bundle)


def _add_payload_array(zarr, payload, name, dtype="int32"):
    zarr.create_array(
        store=zarr.storage.LocalStore(str(payload)), name=name, shape=(1,), dtype=dtype
    )


def _edit_payload_meta(payload, path, **changes):
    document = json.loads((payload / path / "zarr.json").read_text())
    document.update(changes)
    (payload / path / "zarr.json").write_text(json.dumps(document))


PAYLOAD_DAMAGE = {
    "extra-array": lambda z, p: _add_payload_array(z, p, "MAIN/EXTRA"),
    "missing-array": lambda z, p: shutil.rmtree(p / "MAIN" / "TIME"),
    "extra-group": lambda z, p: z.create_group(store=z.storage.LocalStore(str(p)), path="EXTRA"),
    "array-attributes": lambda z, p: _edit_payload_meta(p, "MAIN/TIME", attributes={"a": 1}),
    "dimension-names": lambda z, p: _edit_payload_meta(p, "MAIN/TIME", dimension_names=["row"]),
    "group-attributes": lambda z, p: _edit_payload_meta(p, "ANTENNA", attributes={"a": 1}),
    "shape": lambda z, p: _edit_payload_meta(p, "MAIN/TIME", shape=[2]),
    "dtype": lambda z, p: _edit_payload_meta(p, "MAIN/ANTENNA1", data_type="int64"),
}


@pytest.mark.parametrize("damage", sorted(PAYLOAD_DAMAGE))
def test_plan_refuses_payload_structure_changes(zarr_lib, tmp_path, damage):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    PAYLOAD_DAMAGE[damage](zarr_lib, bundle / "native.zarr")
    _refusal("payload-structure", plan_reconstruction, state, bundle)


def test_existing_target_survives_exact_refusal(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    target = tmp_path / "target.ms"
    target.mkdir()
    (target / "sentinel").write_text("intact")
    with pytest.raises(FileExistsError):
        materialize_exact_native(state, target, bundle)
    assert (target / "sentinel").read_text() == "intact"


def test_exact_mode_rejects_mapped_only_options(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    for options in (
        {"weight_spectrum": False},
        {"weight_spectrum": True},
        {"rowchunk": 8},
        {"rowchunk": 64},
        {"overwrite": True},
    ):
        with pytest.raises(ValueError):
            to_msv2(
                str(state),
                str(tmp_path / "target.ms"),
                fidelity="exact-native-v1",
                preservation=str(bundle),
                **options,
            )
    assert not (tmp_path / "target.ms").exists()


def test_exact_cli_reports_refusal_as_click_error(zarr_lib, tmp_path):
    _, state = _source(tmp_path)
    target = tmp_path / "target.ms"
    result = CliRunner().invoke(
        cli, ["materialize", str(state), str(target), "--fidelity", "exact-native-v1"]
    )
    assert result.exit_code != 0
    assert "Error: exact-native-v1 requires preservation" in result.output
    assert not target.exists()


def test_failed_writer_removes_private_candidate(zarr_lib, tmp_path):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    target = tmp_path / "target.ms"

    class FailedWriter:
        def write(self, plan, destination):
            destination.mkdir()
            (destination / "partial").write_text("partial")
            raise RuntimeError("write failure")

    with pytest.raises(RuntimeError, match="write failure"):
        materialize_exact_native(state, target, bundle, writer=FailedWriter())
    assert not target.exists()
    assert not list(tmp_path.glob(".target.ms.*"))


# --------------------------------------------------------------------------
# Restoration (arcae)


@pytest.mark.parametrize("installed", ["0.4.0a14", "0.5.4", "0.5.8", "0.5.10", "0.6.0"])
def test_writer_refuses_untested_backend_versions(monkeypatch, installed):
    # Exact restoration is fail-closed even if a caller overrides the package
    # pin; rejecting happens before importing the optional backend or writing.
    from importlib import metadata

    monkeypatch.setattr(metadata, "version", lambda name: installed)
    refusal = _refusal("arcae-version", native.ArcaeWriter)
    assert installed in refusal.reason
    assert native._TESTED_ARCAE in refusal.reason


def _assert_same_tables(old_path, new_path, suffixes):
    for suffix in suffixes:
        with (
            table(str(old_path) + suffix, ack=False) as old,
            table(str(new_path) + suffix, ack=False) as new,
        ):
            assert old.nrows() == new.nrows()
            assert old.info() == new.info()
            assert old.colnames() == new.colnames()
            for column in old.colnames():
                for row in range(old.nrows()):
                    assert old.iscelldefined(column, row) == new.iscelldefined(column, row)
                    if old.iscelldefined(column, row):
                        original, actual = old.getcell(column, row), new.getcell(column, row)
                        if isinstance(original, dict):  # string array cell
                            assert original == actual
                            continue
                        original, actual = np.asarray(original), np.asarray(actual)
                        assert original.shape == actual.shape, (column, row)
                        if original.dtype.kind in "US":
                            np.testing.assert_array_equal(original, actual)
                        else:
                            assert original.dtype.str == actual.dtype.str, (column, row)
                            assert original.tobytes() == actual.tobytes(), (column, row)


def test_arcae_exact_native_roundtrip(zarr_lib, arcae, tmp_path):
    source, state = _source(tmp_path)
    with table(str(source), readonly=False, ack=False) as tab:
        tab.putkeyword("SHINOBI_FIXTURE_PROFILE", "fixed-shape")
        tab.putcolkeyword("DATA", "QuantumUnits", np.asarray(["Jy"]))
        tab.putcell("WEIGHT", 0, np.asarray([2, 3, 5, 7], dtype=np.float32))
        tab.putcell("SIGMA", 0, np.asarray([1, 2, 3, 4], dtype=np.float32))
        tab.putcell("FLAG_ROW", 0, True)
        original_info = tab.info()
        original_info["subType"] = "exact-test"
        original_info["readme"] = "custom readme"
        tab.putinfo(original_info)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    target = tmp_path / "target.ms"
    info = to_msv2(
        str(state),
        str(target),
        fidelity="exact-native-v1",
        preservation=str(bundle),
        expected_native_logical_id=native_logical_id(source),
    )
    assert info.nrows == 1
    with table(str(target), ack=False) as tab:
        assert str(target / "ANTENNA") in tab.getkeyword("ANTENNA")
        np.testing.assert_array_equal(tab.getcell("WEIGHT", 0), [2, 3, 5, 7])
        np.testing.assert_array_equal(tab.getcell("SIGMA", 0), [1, 2, 3, 4])
        assert tab.getcell("FLAG_ROW", 0)
        assert tab.getkeyword("SHINOBI_FIXTURE_PROFILE") == "fixed-shape"
        assert list(tab.getcolkeyword("DATA", "QuantumUnits")) == ["Jy"]
        assert tab.info()["subType"] == "exact-test"
        assert tab.info()["readme"] == "custom readme\n"
    with table(str(target) + "::ANTENNA", ack=False) as antenna:
        assert antenna.nrows() == 2
    assert native_logical_id(target) == _manifest(bundle)["native_logical_id"]


def test_restoration_preserves_nested_metadata_and_incremental_manager(zarr_lib, arcae, tmp_path):
    source, state = _source(tmp_path, ntime=4)
    record = {
        "integers": np.asarray([-(2**31), 2**31 - 1], dtype=np.int32),
        "flags": np.asarray([True, False]),
        "labels": np.asarray(["é𝄞", "typed"]),
        "nested": {"signed_zero": -0.0, "complex": complex(-0.0, 2)},
    }
    with table(str(source), readonly=False, ack=False) as tab:
        tab.putkeyword("CUSTOM_RECORD", record)
        tab.putcolkeyword("DATA", "CUSTOM_RECORD", record)
        tab.addcols(
            makescacoldesc(
                "CUSTOM_INCREMENTAL",
                0,
                valuetype="int",
                datamanagertype="IncrementalStMan",
                datamanagergroup="custom_incremental",
            ),
            dminfo={"TYPE": "IncrementalStMan", "NAME": "custom_incremental"},
        )
        tab.putcol("CUSTOM_INCREMENTAL", np.asarray([5, 5, 9, 9], dtype=np.int32))
        tab.addcols(makearrcoldesc("CUSTOM_UNDEFINED", 0.0, ndim=1, valuetype="float"))
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    main = manifest["tables"][0]
    assert any(m["TYPE"] == "IncrementalStMan" for m in _decode(main["managers"]).values())
    assert not next(c for c in main["columns"] if c["name"] == "CUSTOM_UNDEFINED")["defined"]
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    _assert_same_tables(source, target, ["", "::ANTENNA"])
    with (
        table(str(source), ack=False) as old,
        table(str(target), ack=False) as new,
    ):
        assert _encode(new.getkeyword("CUSTOM_RECORD")) == _encode(old.getkeyword("CUSTOM_RECORD"))
        assert _encode(new.getcolkeyword("DATA", "CUSTOM_RECORD")) == _encode(
            old.getcolkeyword("DATA", "CUSTOM_RECORD")
        )
        assert _manager_identity(new.getdminfo()) == _manager_identity(old.getdminfo())
    assert native_logical_id(target) == manifest["native_logical_id"]


def test_rowids_preserve_order_across_chunks(zarr_lib, arcae, tmp_path, monkeypatch):
    source, state = _source(tmp_path, ntime=2)
    with table(str(source), readonly=False, ack=False) as tab:
        tab.putcell("FLAG_ROW", 0, True)
        tab.putcell("FLAG_ROW", 1, False)
        original_times = tab.getcol("TIME").copy()
    bundle = capture_native_preservation(source, state, tmp_path / "bundle", block_rows=1)
    chunks = json.loads((bundle / "native.zarr" / "MAIN" / "TIME" / "zarr.json").read_text())
    assert chunks["chunk_grid"]["configuration"]["chunk_shape"] == [1]
    # One row per write batch as well, so explicit native row indices are exercised on write.
    monkeypatch.setattr(native, "_READ_BYTES", 1)
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    with table(str(target), ack=False) as tab:
        assert tab.getcol("FLAG_ROW").tolist() == [True, False]
        np.testing.assert_array_equal(tab.getcol("TIME"), original_times)


def test_source_can_be_hidden_after_capture(zarr_lib, arcae, tmp_path):
    source, state = _source(tmp_path, ntime=6)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle", block_rows=2)
    source.rename(tmp_path / "hidden-source")
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    with table(str(target), ack=False) as tab:
        assert tab.nrows() == 6


@pytest.mark.parametrize("fail", [False, True])
def test_writer_bounds_serial_indexed_writes_and_closes_handles(
    zarr_lib, arcae, tmp_path, monkeypatch, fail
):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from arcae.lib import arrow_tables

    source, state = _source(tmp_path, ntime=4)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    plan = plan_reconstruction(state, bundle)
    target = tmp_path / "target.ms"
    monkeypatch.setattr(native, "_READ_BYTES", 1)
    original_table, original_arcae = native.table, arrow_tables.Table
    metadata_handles, value_handles, opened, closed, calls = [], [], [], [], []

    @contextmanager
    def metadata_table(*args, **kwargs):
        with original_table(*args, **kwargs) as handle:
            metadata_handles.append(handle)
            try:
                yield handle
            finally:
                metadata_handles.remove(handle)

    class ValueTable:
        def __init__(self, path, **kwargs):
            assert not metadata_handles
            assert not value_handles
            assert kwargs == {"readonly": False, "ninstances": 1, "cache_size": 1}
            self.path = path
            self.handle = original_arcae.from_filename(path, **kwargs)

        def __enter__(self):
            self.handle.__enter__()
            opened.append(self.path)
            value_handles.append(self)
            return self

        def putcol(self, name, values, *, index):
            assert len(value_handles) == 1
            assert not metadata_handles
            assert values.shape[0] == 1
            assert index[0].dtype == np.int64
            assert index[0].shape == (1,)
            assert index[1:] == (None,) * (values.ndim - 1)
            calls.append((self.path, name, int(index[0][0])))
            if fail:
                raise RuntimeError("indexed write failed")
            self.handle.putcol(name, values, index=index)

        def __exit__(self, *args):
            try:
                return self.handle.__exit__(*args)
            finally:
                closed.append(self.path)
                value_handles.remove(self)

    monkeypatch.setattr(native, "table", metadata_table)
    monkeypatch.setattr(arrow_tables, "Table", SimpleNamespace(from_filename=ValueTable))
    if fail:
        with pytest.raises(RuntimeError, match="indexed write failed"):
            materialize_exact_native(state, target, bundle)
        assert not target.exists()
        assert not list(tmp_path.glob(".target.ms.*"))
    else:
        materialize_exact_native(state, target, bundle)
        expected = [
            (item["id"], col["name"], row)
            for item in plan.tables
            for row in range(item["rows"])
            for col in item["columns"]
            if col["defined"]
        ]
        actual = [
            ("MAIN" if path.endswith("candidate.ms") else os.path.basename(path), name, row)
            for path, name, row in calls
        ]
        assert actual == expected
    assert opened == closed
    assert not value_handles
    assert not metadata_handles


def test_default_restoration_does_not_import_daskms(zarr_lib, arcae, tmp_path):
    source, state = _source(tmp_path, ntime=4)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    source.rename(tmp_path / "hidden-source")
    target = tmp_path / "target.ms"
    code = """
import importlib.abc
import sys

class BlockDaskMs(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "daskms" or fullname.startswith("daskms."):
            raise AssertionError("restoration imported daskms")

sys.meta_path.insert(0, BlockDaskMs())
from msutils._native_preservation import materialize_exact_native
from msutils import native_logical_id
materialize_exact_native(sys.argv[1], sys.argv[2], sys.argv[3])
print(native_logical_id(sys.argv[2]))
assert not any(name == "daskms" or name.startswith("daskms.") for name in sys.modules)
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    result = subprocess.run(
        [sys.executable, "-c", code, str(state), str(target), str(bundle)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
        env=env,
    )
    assert result.stdout.strip() == _manifest(bundle)["native_logical_id"]


def _f32(bits):
    return np.array([bits], dtype=np.uint32).view(np.float32)[0]


def _f64(bits):
    return np.array([bits], dtype=np.uint64).view(np.float64)[0]


def _matrix_values(value_type, nrows):
    """Row values with the special cases a lossy path would disturb."""
    if value_type == "boolean":
        return np.array([True, False, True, False][:nrows])
    if value_type == "uchar":
        return np.array([0, 255, 7, 128][:nrows], dtype=np.uint8)
    if value_type == "short":
        return np.array([-(2**15), 2**15 - 1, 0, -1][:nrows], dtype=np.int16)
    if value_type == "int":
        return np.array([-(2**31), 2**31 - 1, 0, -1][:nrows], dtype=np.int32)
    if value_type == "uint":
        return np.array([0, 2**32 - 1, 1, 2**31][:nrows], dtype=np.uint32)
    if value_type == "int64":
        return np.array([-(2**63), 2**63 - 1, 0, -1][:nrows], dtype=np.int64)
    if value_type == "float":
        return np.array(
            [_f32(0x7FC00001), _f32(0xFF800001), -0.0, np.inf][:nrows], dtype=np.float32
        )
    if value_type == "double":
        return np.array([_f64(0x7FF8000000000001), _f64(0xFFF0000000000001), -0.0, -np.inf][:nrows])
    if value_type == "complex":
        return np.array(
            [complex(-0.0, -0.0), complex(_f32(0x7FC00001), -0.0), complex(np.inf, 1), 2j][:nrows],
            dtype=np.complex64,
        )
    if value_type == "dcomplex":
        return np.array(
            [complex(-0.0, 0.0), complex(_f64(0x7FF8000000000002), 1), -1, 0][:nrows],
            dtype=np.complex128,
        )
    return np.array(["", "é𝄞", "x" * 300, "a\x00b"][:nrows], dtype=object)


MATRIX_TYPES = [
    "boolean",
    "uchar",
    "short",
    "int",
    "uint",
    "int64",
    "float",
    "double",
    "complex",
    "dcomplex",
    "string",
]


def test_dtype_matrix_restores_bit_for_bit(zarr_lib, arcae, tmp_path):
    source, state = _source(tmp_path, ntime=4)
    with table(str(source), readonly=False, ack=False) as tab:
        nrows = tab.nrows()
        for value_type in MATRIX_TYPES:
            values = _matrix_values(value_type, nrows)
            default = "" if value_type == "string" else values[0].item()
            name = f"M_{value_type.upper()}"
            tab.addcols(makescacoldesc(f"{name}_S", default, valuetype=value_type))
            tab.addcols(makearrcoldesc(f"{name}_F", default, shape=[2, 3], valuetype=value_type))
            tab.addcols(makearrcoldesc(f"{name}_V", default, ndim=1, valuetype=value_type))
            for row in range(nrows):
                cell = values[row]
                tab.putcell(f"{name}_S", row, cell.item() if hasattr(cell, "item") else cell)
                fixed = np.resize(np.roll(values, row), 6).reshape(2, 3)
                variable = np.resize(np.roll(values, -row), 3)
                if value_type == "string":
                    fixed, variable = fixed.astype(str), variable.astype(str)
                tab.putcell(f"{name}_F", row, fixed)
                tab.putcell(f"{name}_V", row, variable)
        # The P3 hazard: a complex column that is signed zero everywhere.
        tab.addcols(makescacoldesc("M_ALL_NEGZERO", 0j, valuetype="complex"))
        tab.putcol("M_ALL_NEGZERO", np.full(nrows, complex(-0.0, -0.0), np.complex64))
    bundle = capture_native_preservation(source, state, tmp_path / "bundle", block_rows=1)
    manifest = _manifest(bundle)
    columns = {col["name"]: col for col in manifest["tables"][0]["columns"]}
    assert columns["M_UCHAR_S"]["dtype"] == "uint8"
    assert columns["M_STRING_F"]["shape"] == [2, 3]
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    _assert_same_tables(source, target, [""])
    assert native_logical_id(source) == manifest["native_logical_id"]
    assert native_logical_id(target) == manifest["native_logical_id"]


def _relayout(zarr, source, destination, *, chunks, compressors, shard):
    """Losslessly rewrite a Zarr v3 tree with a different physical layout."""
    source_group = zarr.open_group(
        zarr.storage.LocalStore(str(source), read_only=True), mode="r", use_consolidated=False
    )
    store = zarr.storage.LocalStore(str(destination))
    zarr.create_group(store=store, zarr_format=3, attributes=dict(source_group.attrs))

    def walk(group, prefix):
        for name, item in group.members():
            path = f"{prefix}/{name}" if prefix else name
            if isinstance(item, zarr.Group):
                zarr.create_group(
                    store=store, path=path, zarr_format=3, attributes=dict(item.attrs)
                )
                walk(item, path)
                continue
            values = item[...]
            string = values.dtype.kind in "OUT"
            shape_chunks = tuple(max(1, c) for c in chunks(item.shape))
            kwargs = {}
            if shard and item.ndim and not string:
                kwargs["shards"] = tuple(2 * c for c in shape_chunks)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                array = zarr.create_array(
                    store=store,
                    name=path,
                    shape=item.shape,
                    dtype=str if string and values.dtype.kind != "U" else item.dtype,
                    chunks=shape_chunks,
                    compressors=compressors,
                    attributes=dict(item.attrs),
                    dimension_names=item.metadata.dimension_names,
                    fill_value=item.fill_value,
                    config={"write_empty_chunks": True},
                    zarr_format=3,
                    **kwargs,
                )
                array[...] = values

    walk(source_group, "")


def _relayout_in_place(zarr, root, **layout):
    fresh = root.with_name(root.name + ".relayout")
    _relayout(zarr, root, fresh, **layout)
    shutil.rmtree(root)
    fresh.rename(root)


@pytest.mark.parametrize("which", ["payload", "msv4", "both"])
def test_lossless_relayout_of_either_tree_keeps_the_bundle_valid(zarr_lib, arcae, tmp_path, which):
    from zarr.codecs import GzipCodec

    source, state = _source(tmp_path, ntime=3)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    if which in ("payload", "both"):
        payload = bundle / "native.zarr"
        before = sorted(p.relative_to(payload).as_posix() for p in payload.rglob("*"))
        _relayout_in_place(
            zarr_lib,
            payload,
            chunks=lambda s: (1,) * len(s),
            compressors=[GzipCodec(level=9)],
            shard=True,
        )
        assert sorted(p.relative_to(payload).as_posix() for p in payload.rglob("*")) != before
    if which in ("msv4", "both"):
        _relayout_in_place(zarr_lib, state, chunks=lambda s: s, compressors=None, shard=False)
    plan = plan_reconstruction(state, bundle)
    assert plan.msv4_logical_id == manifest["msv4"]["logical_id"]
    assert plan.payload_logical_id == manifest["payload"]["logical_id"]
    assert plan.native_logical_id == manifest["native_logical_id"]
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    _assert_same_tables(source, target, ["", "::ANTENNA"])


def test_payload_changed_after_planning_is_not_published(zarr_lib, arcae, tmp_path):
    source, state = _source(tmp_path, ntime=2)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    target = tmp_path / "target.ms"

    class SwappingWriter(native.ArcaeWriter):
        def write(self, plan, destination):
            time = zarr_lib.open_array(
                zarr_lib.storage.LocalStore(str(plan.payload / "MAIN" / "TIME")), mode="r+"
            )
            time[1] = time[1] + 1.0
            super().write(plan, destination)

    with pytest.raises(NativePreservationRefusal) as exc:
        materialize_exact_native(state, target, bundle, writer=SwappingWriter())
    assert exc.value.code in ("verify-cell", "verify-payload-changed")
    assert (exc.value.table, exc.value.column) == ("MAIN", "TIME")
    assert not target.exists()
    assert not list(tmp_path.glob(".target.ms.*"))


def test_verification_names_the_first_differing_row(zarr_lib, arcae, tmp_path):
    source, state = _source(tmp_path, ntime=3)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    target = tmp_path / "target.ms"

    class CorruptingWriter(native.ArcaeWriter):
        def write(self, plan, destination):
            super().write(plan, destination)
            with table(str(destination), readonly=False, ack=False) as tab:
                tab.putcell("EXPOSURE", 2, tab.getcell("EXPOSURE", 2) + 1.0)

    refusal = _refusal(
        "verify-cell", materialize_exact_native, state, target, bundle, writer=CorruptingWriter()
    )
    assert (refusal.table, refusal.column, refusal.row) == ("MAIN", "EXPOSURE", 2)
    assert not target.exists()


def test_real_msv2_export_exact_restore_and_reexport(zarr_lib, arcae, tmp_path):
    pytest.importorskip("xarray_ms")
    import xarray as xr
    import xarray.testing as xt

    from msutils import logical_id

    source = _ms(tmp_path, ntime=6)
    with table(str(source), readonly=False, ack=False) as main:
        main.putcell("WEIGHT", 0, np.asarray([2, 3, 5, 7], dtype=np.float32))
        main.putcell("SIGMA", 0, np.asarray([1, 2, 3, 4], dtype=np.float32))
        main.putcell("FLAG_ROW", 0, True)
        main.putkeyword("SHINOBI_FIXTURE_PROFILE", "six-row-fixed")
        main.putcolkeyword("DATA", "QuantumUnits", np.asarray(["Jy"]))
    with table(str(source) + "::PROCESSOR", readonly=False, ack=False) as processor:
        processor.addrows(1)
        processor.putcell("TYPE", 0, "CORRELATOR")
        processor.putcell("SUB_TYPE", 0, "test")
        processor.putcell("MODE_ID", 0, 0)
        processor.putcell("FLAG_ROW", 0, False)
    state = tmp_path / "real-export.zarr"
    settings = {
        "engine": "xarray-ms:msv2",
        "auto_corrs": True,
        "partition_schema": ["DATA_DESC_ID", "FIELD_ID"],
        "driver": "arcae",
        "driver_kwargs": {"cache_size": 64},
        "chunks": {},
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with xr.open_datatree(source, **settings) as tree:
            tree.to_zarr(state, mode="w", compute=True, consolidated=True)
    with xr.open_datatree(state, engine="zarr") as reopened:
        exported = reopened.load()
    bundle = capture_native_preservation(source, state, tmp_path / "bundle", block_rows=2)
    assert logical_id(state) == _manifest(bundle)["msv4"]["logical_id"]
    hidden = tmp_path / "hidden-source"
    source.rename(hidden)
    target = tmp_path / "restored" / "source.ms"
    materialize_exact_native(state, target, bundle)
    second_state = tmp_path / "second-export.zarr"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with xr.open_datatree(target, **settings) as tree:
            tree.to_zarr(second_state, mode="w", compute=True, consolidated=True)
    with xr.open_datatree(second_state, engine="zarr") as reopened:
        restored = reopened.load()
    assert {node.path for node in exported.subtree} == {node.path for node in restored.subtree}
    for node in exported.subtree:
        xt.assert_equal(node.ds, restored[node.path].ds)
    _assert_same_tables(
        hidden,
        target,
        ["", "::PROCESSOR", "::FEED", "::FIELD", "::OBSERVATION", "::SPECTRAL_WINDOW"],
    )


@pytest.mark.parametrize("selection", ["packbits", "delta", "packbits-delta"])
def test_semantic_payload_preserves_ids_and_source_independent_restore(
    zarr_lib, arcae, tmp_path, selection
):
    source, state = _source(tmp_path, ntime=3)
    baseline = capture_native_preservation(source, state, tmp_path / "baseline", block_rows=2)
    selected = capture_native_preservation(
        source, state, tmp_path / "selected", block_rows=2, semantic_filters=selection
    )
    before, after = _manifest(baseline), _manifest(selected)
    assert before == after
    flags = json.loads((selected / "native.zarr/MAIN/FLAG/zarr.json").read_text())
    integers = json.loads((selected / "native.zarr/MAIN/ANTENNA1/zarr.json").read_text())
    assert ("numcodecs.packbits" in [item["name"] for item in flags["codecs"]]) == (
        "packbits" in selection
    )
    assert ("numcodecs.delta" in [item["name"] for item in integers["codecs"]]) == (
        "delta" in selection
    )
    source.rename(tmp_path / "hidden.ms")
    restored = tmp_path / "restored.ms"
    materialize_exact_native(state, restored, selected)
    assert native_logical_id(restored) == before["native_logical_id"]
    assert verify_native_preservation(state, selected)
    payload = zarr_lib.open_group(selected / "native.zarr", mode="a")
    payload["MAIN/ANTENNA1"][0] = 999
    with pytest.raises(NativePreservationRefusal):
        verify_native_preservation(state, selected)


@pytest.mark.parametrize("selection", ["", "zstd", "PACKBITS", True, [], {}])
def test_semantic_payload_invalid_option_before_io(tmp_path, selection):
    with pytest.raises(ValueError, match="semantic_filters"):
        capture_native_preservation(
            tmp_path / "missing.ms",
            tmp_path / "missing.zarr",
            tmp_path / "bundle",
            semantic_filters=selection,
        )
    assert list(tmp_path.iterdir()) == []


def _orphan_source(tmp_path, *, tiled_live=False):
    original = msfactory.default_ms

    def with_hypercolumn(path, descriptor):
        descriptor = dict(descriptor)
        descriptor["REMOVED_SPECTRUM"] = makearrcoldesc(
            "REMOVED_SPECTRUM", 0.0, shape=[2, 3], valuetype="float"
        )["desc"]
        tabledefinehypercolumn(descriptor, "OrphanSpectrum", 3, ["REMOVED_SPECTRUM"])
        return original(path, descriptor)

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(msfactory, "default_ms", with_hypercolumn)
        source, state = _source(tmp_path)
    with table(str(source), readonly=False, ack=False) as tab:
        tab.removecols("REMOVED_SPECTRUM")
        assert "REMOVED_SPECTRUM" not in tab.colnames()
        assert tab.getdesc()["_define_hypercolumn_"]["OrphanSpectrum"] == {
            "HCndim": 3,
            "HCdatanames": ["REMOVED_SPECTRUM"],
        }
        if tiled_live:
            live = makearrcoldesc("TILED_LIVE", 0j, shape=[2, 3], valuetype="complex")
            tab.addcols(
                live,
                {
                    "TYPE": "TiledColumnStMan",
                    "NAME": "TILED_LIVE",
                    "COLUMNS": ["TILED_LIVE"],
                    "SPEC": {"DEFAULTTILESHAPE": [2, 2, 2]},
                },
            )
            tab.putcol("TILED_LIVE", np.ones((tab.nrows(), 2, 3), dtype=np.complex64))
            tab.putcolkeyword("DATA", "EMPTY_NATIVE", np.empty((0,), dtype=np.uint16))
            tab.putcolkeyword("DATA", "EMPTY_TEXT", np.empty((0,), dtype="U1"))
    return source, state


@pytest.mark.parametrize("tiled_live", [False, True])
@pytest.mark.parametrize("selection", [None, "packbits-delta"])
def test_orphan_hypercolumn_roundtrip_keeps_raw_descriptor_and_native_id(
    zarr_lib, arcae, tmp_path, selection, tiled_live
):
    source, state = _orphan_source(tmp_path, tiled_live=tiled_live)
    source_id = native_logical_id(source)
    baseline = capture_native_preservation(source, state, tmp_path / "baseline", block_rows=2)
    bundle = capture_native_preservation(
        source, state, tmp_path / "selected", block_rows=2, semantic_filters=selection
    )
    manifest = _manifest(bundle)
    assert manifest == _manifest(baseline)
    assert manifest["native_logical_id"] == source_id
    assert manifest["profile"] == (native.PROFILE_V2 if tiled_live else native.PROFILE)
    hidden = tmp_path / "hidden.ms"
    source.rename(hidden)
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle, expected_native_logical_id=source_id)
    assert native_logical_id(target) == source_id
    _assert_same_tables(hidden, target, ["", "/ANTENNA", "/FIELD", "/SPECTRAL_WINDOW"])
    with table(str(target), ack=False) as tab:
        assert "REMOVED_SPECTRUM" not in tab.colnames()
        actual = native._table_metadata(tab, target, "MAIN", target)
        assert actual["descriptor"] == manifest["tables"][0]["descriptor"]
        assert _encode(
            _manager_identity(_decode(actual["managers"]), manifest["native_model"])
        ) == _encode(
            _manager_identity(_decode(manifest["tables"][0]["managers"]), manifest["native_model"])
        )
        assert not any(
            "REMOVED_SPECTRUM" in manager["COLUMNS"] for manager in tab.getdminfo().values()
        )


@pytest.mark.parametrize(
    "damage", ["partial", "multiple", "coordinate", "id", "ndim", "name", "binding", "duplicate"]
)
def test_orphan_hypercolumn_creation_refuses_unqualified_forms(damage):
    desc = {
        "LIVE": {"valueType": "float"},
        "_define_hypercolumn_": {"ORPHAN": {"HCndim": 3, "HCdatanames": ["MISSING"]}},
    }
    managers = {}
    hypercolumn = desc["_define_hypercolumn_"]["ORPHAN"]
    if damage == "partial":
        hypercolumn["HCdatanames"] = ["LIVE", "MISSING"]
    elif damage == "multiple":
        hypercolumn["HCdatanames"] = ["MISSING", "ALSO_MISSING"]
    elif damage == "coordinate":
        hypercolumn["HCcoordnames"] = ["LIVE"]
    elif damage == "id":
        hypercolumn["HCidnames"] = ["LIVE"]
    elif damage == "ndim":
        hypercolumn["HCndim"] = 0
    elif damage == "name":
        hypercolumn["HCdatanames"] = ["../MISSING"]
    elif damage == "binding":
        managers["*1"] = {"COLUMNS": ["MISSING"], "NAME": "unused"}
    elif damage == "duplicate":
        desc["_define_hypercolumn_"]["DUPLICATE"] = dict(hypercolumn)
    item = {"id": "MAIN", "descriptor": _encode(desc), "managers": _encode(managers)}
    _refusal("orphan-hypercolumn", native._creation_descriptor, item)


@pytest.mark.parametrize(
    "damage,code",
    [
        ("retain", "verify-column-order"),
        ("descriptor", "verify-descriptor"),
        ("manager", "verify-manager"),
    ],
)
def test_orphan_hypercolumn_cleanup_mismatch_never_publishes(
    zarr_lib, arcae, tmp_path, monkeypatch, damage, code
):
    source, state = _orphan_source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    original = table.removecols
    seen = []

    def removing_placeholder(tab, columns):
        if columns == ["REMOVED_SPECTRUM"]:
            seen.append(tab.nrows())
            if damage == "retain":
                return
        return original(tab, columns)

    monkeypatch.setattr(table, "removecols", removing_placeholder)
    if damage == "descriptor":
        getdesc = table.getdesc

        def changed_descriptor(tab, *args, **kwargs):
            descriptor = getdesc(tab, *args, **kwargs)
            if tab.nrows() == 0:
                descriptor.pop("_define_hypercolumn_", None)
            return descriptor

        monkeypatch.setattr(table, "getdesc", changed_descriptor)
    elif damage == "manager":
        getdminfo = table.getdminfo

        def changed_manager(tab, *args, **kwargs):
            managers = getdminfo(tab, *args, **kwargs)
            if tab.nrows() == 0:
                standard = next(
                    manager for manager in managers.values() if manager["TYPE"] == "StandardStMan"
                )
                standard["SPEC"]["BUCKETSIZE"] += 1
            return managers

        monkeypatch.setattr(table, "getdminfo", changed_manager)
    target = tmp_path / "target.ms"
    _refusal(code, materialize_exact_native, state, target, bundle)
    assert seen == [0]
    assert not target.exists()
    assert not list(tmp_path.glob(".target.ms.*"))


# --------------------------------------------------------------------------
# Record columns (issue #79: SOURCE.SOURCE_MODEL holds a CASA component list)


def _component_list(nchan=466):
    """A component list shaped like the one CASA's setjy stores for 3C48."""
    channel = np.arange(nchan, dtype=np.float64)
    return {
        "cl_0": {
            "container": {
                "component0": {
                    "flux": {"value": np.array([16.5, 0.0, -0.0, np.nan]), "unit": "Jy"},
                    "label": "",
                    "optParallacticAngle": np.float32(0.1),
                    "shape": {
                        "type": "Point",
                        "direction": {"refer": "J2000", "m0": {"unit": "rad", "value": 0.4}},
                    },
                    "spectrum": {
                        "type": "Tabular Spectrum",
                        "tabFreqVal": 2.3e8 + 5e5 * channel,
                        "ival": 16.5 - channel / 3,
                        "qval": channel / 7,
                        "uval": -channel / 11,
                        "vval": np.zeros(nchan),
                        "gain": np.complex64(1 - 2j),
                    },
                },
                "nelements": np.uint32(1),
            },
            "fields": np.array([0], dtype=np.int32),
            "scans": np.array([1, 2], dtype=np.int32),
            "spws": np.empty(0, dtype=np.int32),
            "nchan": np.int32(nchan),
            "version": np.int16(-3),
            "ticks": np.int64(2**40),
            "scale": np.complex128(1 / 3 - 2j),
            "modelled": True,
            "names": ["3C48", "0137+331"],
            "aliases": np.array([["a", "b", ""], ["d", "e", "f"]]),
            "comments": np.empty(0, dtype="U1"),
            "notes": {},
        },
        "numcl": np.int32(1),
    }


def _add_source(ms, cells, *, rows=2, manager="StandardStMan"):
    """Link a SOURCE subtable whose SOURCE_MODEL holds the given rows."""
    path = f"{ms}/SOURCE"
    model = makescacoldesc(
        "SOURCE_MODEL", {}, datamanagertype=manager, datamanagergroup="model_" + manager
    )
    columns = [makescacoldesc("SOURCE_ID", 0), makescacoldesc("NAME", ""), model]
    with table(path, maketabdesc(columns), nrow=rows, ack=False) as tab:
        for row in range(rows):
            tab.putcell("SOURCE_ID", row, row)
            tab.putcell("NAME", row, ["3C48", "MG0414+0534", "third"][row])
        for row, record in cells.items():
            tab.putcell("SOURCE_MODEL", row, record)
    with table(str(ms), readonly=False, ack=False) as tab:
        tab.putkeyword("SOURCE", f"Table: {path}")


def _record_id(tmp_path, cells, **kwargs):
    """Native ID of one synthetic MS with the given SOURCE_MODEL cells."""
    base, variant = tmp_path / "record-base.ms", tmp_path / "record-variant.ms"
    if not base.exists():
        _ms(tmp_path, name=base.name)
    shutil.rmtree(variant, ignore_errors=True)
    shutil.copytree(base, variant)
    _add_source(variant, cells, **kwargs)
    return native_logical_id(variant)


def _record_tables(ms):
    paths = native._closure(ms)
    with native._read_locked(paths) as handles:
        return native._read_native(handles, paths, ms, None, None)


def _model_column(tables):
    source = next(item for item in tables if item["id"] == "SOURCE")
    return next(col for col in source["columns"] if col["name"] == "SOURCE_MODEL")


def _typed_text(path, column="SOURCE_MODEL"):
    """casacore's own typed text of a column, the only public view of stored scalar types."""
    out = f"{path}.txt"
    with table(str(path), ack=False) as tab:
        tab.toascii(out, headerfile=f"{out}.header", columnnames=[column])
    with open(out, "rb") as stream:
        return stream.read()


def _record_table(tmp_path, cells, rows=1):
    """A bare table with one record column REC."""
    path = tmp_path / "records.tab"
    shutil.rmtree(path, ignore_errors=True)
    with table(str(path), maketabdesc([makescacoldesc("REC", {})]), nrow=rows, ack=False) as tab:
        for row, record in cells.items():
            tab.putcell("REC", row, record)
    return path


def _record_texts(tmp_path, cells, rows=1):
    with table(str(_record_table(tmp_path, cells, rows)), ack=False) as tab:
        return native._record_values(tab, "REC", 0, rows, "T")


def _nested(depth):
    """``depth`` records, each inside the one before it."""
    record = {"x": np.int16(1)}
    for _ in range(depth - 1):
        record = {"r": record}
    return record


def test_native_tree_ids_without_records_are_pinned():
    """Computed before model v3 existed: v1 and v2 content must never move."""
    manager = {
        "TYPE": "StandardStMan",
        "NAME": "M",
        "SEQNR": 0,
        "COLUMNS": ["A"],
        "SPEC": {"BUCKETSIZE": 4096, "IndexLength": 118, "MaxCacheSize": 2, "PERSCACHESIZE": 2},
    }
    column = {
        "valueType": "double",
        "dataManagerType": "StandardStMan",
        "dataManagerGroup": "M",
        "option": 0,
        "maxlen": 0,
        "comment": "",
        "keywords": {"QuantumUnits": ["s"]},
    }
    tables = [
        {
            "id": "MAIN",
            "rows": 2,
            "descriptor": _encode({"A": column}),
            "info": _encode({"type": "", "subType": "", "readme": ""}),
            "managers": _encode({"*1": manager}),
            "keywords": {"K": _encode(1.5)},
            "references": {},
            "columns": [
                {
                    "name": "A",
                    "defined": True,
                    "shape": [],
                    "dtype": "float64",
                    "digest": "ab" * 32,
                }
            ],
        }
    ]
    assert native._version_for_tables(tables) == (native.PROFILE, native.NATIVE_MODEL)
    assert _native_tree_id(tables) == (
        "msutils-logical-hash/v1:6271bf026b786daead07315f3a31b510ee05277db44898216c363edb39de8993"
    )
    assert _native_tree_id(tables, native.NATIVE_MODEL_V2) == (
        "msutils-logical-hash/v1:70957429a45789cf824acd0cbbad083416ec62ef03ab0e944bb07aaedd1b8cbf"
    )


def test_record_canonical_text_is_pinned(tmp_path):
    """The canonical text is what is hashed: any drift changes every v3 ID."""
    record = {
        "n": np.uint32(1),
        "flux": np.float32(1.5),
        "unit": "Jy",
        "ival": np.array([1.0, 2.0]),
        "names": ["a"],
        "none": np.empty(0, dtype="U1"),
        "sub": {},
    }
    texts = _record_texts(tmp_path, {0: record}, rows=2)
    assert texts[0] == (
        '{"$type":"dict","items":['
        '["n",{"$type":"typed-scalar","base64":"AQAAAA==","dtype":"<u4"}],'
        '["flux",{"$type":"typed-scalar","base64":"AADAPw==","dtype":"<f4"}],'
        '["unit",{"$type":"str","value":"Jy"}],'
        '["ival",{"$type":"array","base64":"AAAAAAAA8D8AAAAAAAAAQA==","dtype":"<f8","shape":[2]}],'
        '["names",{"$type":"list","items":[{"$type":"str","value":"a"}]}],'
        '["none",{"$type":"text-array","dtype":"<U1","items":[],"shape":[0]}],'
        '["sub",{"$type":"dict","items":[]}]]}'
    )
    assert texts[1] == '{"$type":"dict","items":[]}'
    hasher = _ArrayHasher("string", (2,))
    hasher.update(texts)
    assert hasher.hexdigest() == "a6f7bed3301d9c09b11fb224c7f3f50d632e6689e67ffc1f59a7fb04b3fdf788"


def test_record_id_covers_values_types_names_and_order(tmp_path):
    identity = _record_id(tmp_path, {0: _component_list()})
    assert _record_id(tmp_path, {0: _component_list()}) == identity

    def spectral_ulp(record):
        ival = record["cl_0"]["container"]["component0"]["spectrum"]["ival"]
        ival[233] = np.nextafter(ival[233], np.inf)

    def rename(record):
        component = record["cl_0"]["container"]["component0"]
        component["Label"] = component.pop("label")

    def set_field(name, value):
        return lambda record: record["cl_0"].update({name: value})

    edits = {
        "spectral value by one ulp": spectral_ulp,
        "Float to Double": lambda r: r["cl_0"]["container"]["component0"].update(
            optParallacticAngle=float(np.float32(0.1))
        ),
        "uInt to Int": lambda r: r["cl_0"]["container"].update(nelements=np.int32(1)),
        "array dtype": set_field("fields", np.array([0], dtype=np.int64)),
        "array shape": set_field("scans", np.array([[1, 2]], dtype=np.int32)),
        "empty vector type": set_field("comments", np.empty(0, dtype=np.int32)),
        "boolean to integer": set_field("modelled", np.int32(1)),
        "field order": lambda r: r.update(cl_0=dict(reversed(r["cl_0"].items()))),
        "field name case": rename,
    }
    seen = {identity}
    for label, edit in edits.items():
        record = _component_list()
        edit(record)
        changed = _record_id(tmp_path, {0: record})
        assert changed not in seen, label
        seen.add(changed)


def test_record_cells_are_defined_unless_the_table_has_no_rows(tmp_path):
    """casacore calls every record cell defined and reads an unwritten one as
    {}, so the two cannot differ; only a table without rows has none."""
    written = _record_id(tmp_path, {0: _component_list(), 1: {}})
    assert _record_id(tmp_path, {0: _component_list()}) == written
    tables = _record_tables(tmp_path / "record-variant.ms")
    assert native._version_for_tables(tables) == (native.PROFILE_V3, native.NATIVE_MODEL_V3)
    column = _model_column(tables)
    assert (column["defined"], column["shape"], column["dtype"]) == (True, [], "record")
    empty = _record_id(tmp_path, {}, rows=0)
    assert empty != written
    tables = _record_tables(tmp_path / "record-variant.ms")
    assert native._version_for_tables(tables) == (native.PROFILE_V3, native.NATIVE_MODEL_V3)
    assert _model_column(tables) == {
        "name": "SOURCE_MODEL",
        "defined": False,
        "shape": None,
        "dtype": "record",
        "digest": None,
    }


def test_unsupported_nested_value_names_its_field(tmp_path):
    with pytest.raises(NativePreservationRefusal) as exc:
        _record_id(tmp_path, {1: {"ok": 1.0, "a": {"b": ["fine", "x\ny"]}}})
    refusal = exc.value
    assert refusal.code == "record-value"
    assert (refusal.table, refusal.column, refusal.row) == ("SOURCE", "SOURCE_MODEL", 1)
    assert refusal.field == ("a", "b")
    assert str(refusal).startswith("record-value at SOURCE/SOURCE_MODEL/1 field 'a'/'b': ")


@pytest.mark.parametrize(
    ("missing", "code", "field"),
    [
        ("uInt", "record-type", ("cl_0", "container", "nelements")),
        ("Float", "record-type", ("cl_0", "container", "component0", "optParallacticAngle")),
        ("Double", "record-value", ("cl_0", "container", "component0", "flux", "value")),
    ],
)
def test_unsupported_record_types_name_their_field(tmp_path, monkeypatch, missing, code, field):
    # python-casacore cannot write a uChar into a record, so an unsupported
    # nested type is simulated by narrowing the supported map.
    types = {kind: name for kind, name in native._RECORD_TYPES.items() if kind != missing}
    monkeypatch.setattr(native, "_RECORD_TYPES", types)
    refusal = _refusal(code, _record_id, tmp_path, {0: _component_list()})
    assert (refusal.table, refusal.column, refusal.row) == ("SOURCE", "SOURCE_MODEL", 0)
    assert refusal.field == field


def test_record_size_ceilings(tmp_path, monkeypatch):
    cells = {1: {"a": {"big": np.zeros(16)}}}
    with monkeypatch.context() as patch:
        patch.setattr(native, "_MAX_METADATA_BYTES", 127)
        refusal = _refusal("record-size", _record_texts, tmp_path, cells, 2)
        assert (refusal.row, refusal.field) == (1, ("a", "big"))
    size = len(_record_texts(tmp_path, cells, 2)[1])
    monkeypatch.setattr(native, "_MAX_RECORD_BYTES", size)
    assert len(_record_texts(tmp_path, cells, 2)[1]) == size
    monkeypatch.setattr(native, "_MAX_RECORD_BYTES", size - 1)
    refusal = _refusal("record-size", _record_texts, tmp_path, cells, 2)
    assert (refusal.row, refusal.field) == (1, ())


@pytest.mark.parametrize(
    ("damage", "field"),
    [
        (lambda data: data.replace(b"n: Int 5", b"n: Int 6"), ("sub", "n")),
        (lambda data: data.replace(b"n: Int 5", b"m: Int 5"), ("sub", "n")),
        (lambda data: data.replace(b"n: Int 5", b"n: Float 5"), ("sub", "n")),
        (lambda data: data.replace(b"Float 1.5", b"Complex 1.5"), ("f",)),
        (lambda data: data.replace(b'"a\nb"', b'"a"'), ("s",)),
        (lambda data: data.replace(b"Short array", b"Int array"), ("v",)),
        (lambda data: data.replace(b"shape [3, 2]", b"shape [2, 3]"), ("v",)),
        (lambda data: data.replace(b"l: String array", b"l: Int array"), ("l",)),
        (lambda data: data.replace(b"g: String array", b"g: Int array"), ("g",)),
        (lambda data: data.replace(b"  }\n}", b"    y: Int 1\n  }\n}"), ("sub",)),
        (lambda data: data + b"{}\n", ()),
        (lambda data: data[:-1], ()),
        (lambda data: b"", ()),
    ],
)
def test_record_text_that_disagrees_with_the_cell_is_refused(tmp_path, monkeypatch, damage, field):
    """The types come from a print format, so any surprise in it must refuse."""
    record = {
        "f": np.float32(1.5),
        "s": "a\nb",
        "v": np.zeros((2, 3), dtype=np.int16),
        "l": ["a"],
        "g": np.array([["a", "b"]]),
        "sub": {"n": np.int32(5)},
    }
    assert _record_texts(tmp_path, {0: record})[0]
    original = native._RecordText
    monkeypatch.setattr(native, "_RecordText", lambda data: original(damage(data)))
    refusal = _refusal("record-type", _record_texts, tmp_path, {0: record})
    assert (refusal.table, refusal.column, refusal.row) == ("T", "REC", 0)
    assert refusal.field == field


def test_record_cell_casacore_cannot_read_is_refused(tmp_path):
    """Non-UTF-8 text is legal in casacore; python-casacore raises on reading it."""
    source = _ms(tmp_path)
    _add_source(source, {1: {"s": "UNREADABLE"}})
    files = [path for path in (source / "SOURCE").iterdir() if path.is_file()]
    (stored,) = [path for path in files if b"UNREADABLE" in path.read_bytes()]
    stored.write_bytes(stored.read_bytes().replace(b"UNREADABLE", b"\xff" * 10))
    refusal = _refusal("record-read", native_logical_id, source)
    assert "cannot read the record" in refusal.reason
    assert (refusal.table, refusal.column, refusal.row) == ("SOURCE", "SOURCE_MODEL", 1)
    assert refusal.field == ()


def test_record_cell_that_is_not_a_record_is_refused(tmp_path, monkeypatch):
    # No known cell reads this way, so the read itself is simulated.
    source = _ms(tmp_path)
    _add_source(source, {1: {"s": "x"}})
    original = table.getcell

    def getcell(self, name, row):
        return ["x"] if (name, row) == ("SOURCE_MODEL", 1) else original(self, name, row)

    monkeypatch.setattr(table, "getcell", getcell)
    refusal = _refusal("record-read", native_logical_id, source)
    assert refusal.reason == "list in a record column"
    assert (refusal.table, refusal.column, refusal.row) == ("SOURCE", "SOURCE_MODEL", 1)
    assert refusal.field == ()


def test_record_strings_cannot_forge_a_type(tmp_path):
    """Names and strings are compared literally, however much they look like text."""
    record = {
        "s": "x\n  n: Int 5\n}\n{",
        "odd: Int 7\nname": np.float32(2.5),
        "n": np.int16(5),
        "": np.uint32(4_000_000_000),
        "$type": "dict",
        "café ☃": 'a"b',
    }
    text = _record_texts(tmp_path, {0: record})[0]
    restored = native._record_from_text(text, "T", "REC", 0)
    assert list(restored) == list(record)
    for name, value in record.items():
        assert type(restored[name]) is type(value) and restored[name] == value


def test_only_single_precision_record_scalars_lose_a_signalling_nan(tmp_path):
    """python-casacore widens them to double on reading, which sets the quiet bit."""
    single = np.array([0x7F812345, 0xFF812345], dtype=np.uint32)
    double = np.array([0x7FF0000000012345], dtype=np.uint64).view(np.float64)
    record = {
        "float": single.view(np.float32)[0],
        "complex": single.view(np.complex64)[0],
        "floats": single.view(np.float32),
        "double": double[0],
    }
    path = _record_table(tmp_path, {0: record})
    # The cell itself holds the signalling bits: the loss is in the read.
    stored = b"".join(file.read_bytes() for file in path.iterdir())
    assert stored.count(single[:1].astype(">u4").tobytes()) == 3
    with table(str(path), ack=False) as tab:
        text = native._record_values(tab, "REC", 0, 1, "T")[0]
    restored = native._record_from_text(text, "T", "REC", 0)
    quiet = single | 0x00400000
    assert restored["float"].tobytes() == quiet[:1].tobytes()
    assert restored["complex"].tobytes() == quiet.tobytes()
    assert restored["floats"].tobytes() == single.tobytes()
    assert restored["double"].tobytes() == double.tobytes()


def test_record_depth_is_bounded_where_capture_and_payload_agree(tmp_path):
    deepest = native._MAX_RECORD_DEPTH
    text = _record_texts(tmp_path, {0: _nested(deepest)})[0]
    assert native._record_from_text(text, "T", "REC", 0) == _nested(deepest)
    refusal = _refusal("record-value", _record_texts, tmp_path, {0: _nested(deepest + 1)})
    assert refusal.field == ("r",) * deepest
    deeper = f'{{"$type":"dict","items":[["r",{text}]]}}'
    refusal = _refusal("payload-record", native._record_from_text, deeper, "T", "REC", 4)
    assert refusal.field == ("r",) * deepest


def _one_field(envelope):
    return json.dumps(
        {"$type": "dict", "items": [["a", envelope]]}, sort_keys=True, separators=(",", ":")
    )


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[]",
        '{"$type":"none"}',
        '{"$type":"str","value":"x"}',
        '{"$type":"dict", "items":[]}',
        '{"$type":"dict","items":[],"items":[]}',
        '{"$type":"dict","items":[["a",{"$type":"str","value":"x"}],["a",{"$type":"str","value":"y"}]]}',
        _one_field({"$type": "int", "value": "5"}),
        _one_field({"$type": "float", "hex": "0x1.0p+0"}),
        _one_field({"$type": "none"}),
        _one_field({"$type": "tuple", "items": []}),
        _one_field(_encode(np.float32(1.5))),
        _one_field({"$type": "list", "items": []}),
        _one_field({"$type": "list", "items": [{"$type": "int", "value": "5"}]}),
        _one_field({"$type": "list", "items": [{"$type": "str", "value": "x\ny"}]}),
        _one_field({"$type": "str", "value": "x\0y"}),
        _one_field({"$type": "str", "value": "\ud800"}),
        _one_field({"$type": "str", "value": 5}),
        _one_field({"$type": "typed-scalar", "dtype": "|u1", "base64": "AQ=="}),
        _one_field({"$type": "typed-scalar", "dtype": "|b1", "base64": "AQ=="}),
        _one_field({"$type": "typed-scalar", "dtype": ">i2", "base64": "AQA="}),
        _one_field({"$type": "typed-scalar", "dtype": "<i4", "base64": "AQA="}),
        _one_field({"$type": "typed-scalar", "dtype": "<i2", "base64": "AQA=", "x": 1}),
        _one_field({"$type": "typed-scalar", "dtype": "<i2"}),
        _one_field({"$type": "array", "dtype": "|u1", "shape": [1], "base64": "AQ=="}),
        _one_field({"$type": "array", "dtype": "<i2", "shape": [], "base64": "AQA="}),
        _one_field({"$type": "array", "dtype": "<i2", "shape": [2**40], "base64": "AQA="}),
        _one_field({"$type": "text-array", "dtype": "<U2", "shape": [0], "items": []}),
        _one_field({"$type": "text-array", "dtype": "<U1", "shape": [1], "items": ["x"]}),
        _one_field(_encode({"shape": [2, 2], "array": ["a", "b", "c"]})),
        _one_field(_encode({"shape": [2], "array": ["a", "b"]})),
        json.dumps(_encode({"shape": [1, 1], "array": ["a"]}), separators=(",", ":")),
        _one_field({"$type": "x"}) * 2,
    ],
)
def test_payload_record_refuses_what_capture_never_writes(text):
    refusal = _refusal("payload-record", native._record_from_text, text, "SOURCE", "MODEL", 7)
    assert (refusal.table, refusal.column, refusal.row) == ("SOURCE", "MODEL", 7)


def test_metadata_codec_does_not_know_record_envelopes():
    """A typed scalar belongs to record text; v1/v2 keywords must keep refusing it."""
    _refusal("metadata-codec", _decode, {"$type": "typed-scalar", "dtype": "<i2", "base64": "AQA="})


def test_record_chunks_never_exceed_the_row_ceiling():
    def rows(nrows, block_rows):
        return native._chunk_rows("record", (), nrows, block_rows, "SOURCE", "SOURCE_MODEL")

    assert rows(100, None) == 32
    assert rows(100, 7) == 7
    assert rows(100, 1000) == 32
    assert rows(5, None) == 5


def test_python_casacore_record_behaviour_the_design_relies_on(tmp_path):
    """Sentinels: if one moves, review record capture before trusting it."""
    path = _record_table(
        tmp_path,
        {0: {"f": np.float32(0.5), "i": 5, "u": np.uint8(1), "e": {}, "a": np.zeros((2, 3))}},
        rows=2,
    )
    with table(str(path), ack=False) as tab:
        assert tab.getcoldesc("REC")["valueType"] == "record"
        cell = tab.getcell("REC", 0)
        assert [type(cell[name]) for name in "fiu"] == [float, int, int]
        assert tab.getcell("REC", 1) == {} and tab.iscelldefined("REC", 1)
        with pytest.raises(RuntimeError):
            native._tables.query("SELECT ISDEFINED(REC) AS D FROM $1", [tab]).__enter__()
    assert _typed_text(path, "REC") == (
        b"{  f: Float 0.5\n"
        b"  i: Int64 5\n"
        b"  u: Int 1\n"
        b"  e: {\n"
        b"  }\n"
        b"  a: Double array with shape [3, 2]\n"
        b"    [0, 0, 0, 0, 0, 0]\n"
        b"}\n"
        b"{}\n"
    )


def _record_source(tmp_path, cells, **kwargs):
    source, state = _source(tmp_path)
    _add_source(source, cells, **kwargs)
    return source, state


def _assert_same_record(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for name in expected:
            _assert_same_record(actual[name], expected[name])
    elif isinstance(expected, np.ndarray):
        assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape)
        assert actual.tobytes() == expected.tobytes()
    else:
        assert actual == expected


@pytest.mark.parametrize("semantic_filters", [None, "packbits-delta"])
def test_record_column_restores_without_the_source(zarr_lib, arcae, tmp_path, semantic_filters):
    source, state = _record_source(tmp_path, {0: _component_list()})
    identity = native_logical_id(source)
    bundle = capture_native_preservation(
        source, state, tmp_path / "bundle", semantic_filters=semantic_filters
    )
    manifest = _manifest(bundle)
    assert (manifest["profile"], manifest["native_model"]) == (
        "fixed-shape-defined-or-empty/v3",
        "msutils-native-model/v3",
    )
    column = _model_column(manifest["tables"])
    assert (column["defined"], column["shape"], column["dtype"]) == (True, [], "record")
    payload = json.loads((bundle / "native.zarr/SOURCE/SOURCE_MODEL/zarr.json").read_text())
    assert (payload["data_type"], payload["shape"]) == ("string", [2])
    ids = verify_native_preservation(state, bundle)
    assert (ids.profile, ids.native_model) == (native.PROFILE_V3, native.NATIVE_MODEL_V3)
    assert ids.native_logical_id == identity
    with table(str(source / "SOURCE"), ack=False) as tab:
        cells = [tab.getcell("SOURCE_MODEL", row) for row in range(2)]
    printed = _typed_text(source / "SOURCE")
    source.rename(tmp_path / "hidden.ms")
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle, expected_native_logical_id=identity)
    assert native_logical_id(target) == identity
    assert _typed_text(target / "SOURCE") == printed
    with table(str(target / "SOURCE"), ack=False) as tab:
        _assert_same_record(tab.getcell("SOURCE_MODEL", 0), cells[0])
        assert tab.getcell("SOURCE_MODEL", 1) == cells[1] == {}
        assert tab.getcol("NAME") == ["3C48", "MG0414+0534"]


def test_main_record_column_restores_without_the_source(zarr_lib, arcae, tmp_path):
    source, state = _source(tmp_path, ntime=3)
    with table(str(source), readonly=False, ack=False) as tab:
        tab.addcols(makescacoldesc("CUSTOM_RECORD", {}))
        tab.putcell("CUSTOM_RECORD", 0, _component_list())
        tab.putcell("CUSTOM_RECORD", 2, {"x": np.int16(4)})
        cells = [tab.getcell("CUSTOM_RECORD", row) for row in range(3)]
    identity = native_logical_id(source)
    printed = _typed_text(source, "CUSTOM_RECORD")
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    main = _manifest(bundle)["tables"][0]
    assert (main["id"], main["columns"][-1]["name"]) == ("MAIN", "CUSTOM_RECORD")
    assert main["columns"][-1]["dtype"] == "record"
    source.rename(tmp_path / "hidden.ms")
    assert verify_native_preservation(state, bundle).native_logical_id == identity
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle, expected_native_logical_id=identity)
    assert native_logical_id(target) == identity
    assert _typed_text(target, "CUSTOM_RECORD") == printed
    with table(str(target), ack=False) as tab:
        for row, cell in enumerate(cells):
            _assert_same_record(tab.getcell("CUSTOM_RECORD", row), cell)


def test_incremental_and_deepest_records_restore(zarr_lib, arcae, tmp_path):
    """IncrementalStMan repeats the previous row's record in an unwritten row."""
    cells = {0: _nested(native._MAX_RECORD_DEPTH), 2: {"x": np.int16(4)}}
    source, state = _record_source(tmp_path, cells, rows=3, manager="IncrementalStMan")
    with table(str(source / "SOURCE"), ack=False) as tab:
        assert tab.getcell("SOURCE_MODEL", 1) == tab.getcell("SOURCE_MODEL", 0)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle", block_rows=2)
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    assert native_logical_id(target) == native_logical_id(source)
    assert _typed_text(target / "SOURCE") == _typed_text(source / "SOURCE")


def test_zero_row_record_column_restores(zarr_lib, arcae, tmp_path):
    source, state = _record_source(tmp_path, {}, rows=0)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    assert not (bundle / "native.zarr" / "SOURCE" / "SOURCE_MODEL").exists()
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    assert native_logical_id(target) == native_logical_id(source)


def _swap_scalar_type(record):
    record["cl_0"]["container"]["nelements"] = np.int32(1)


def _swap_spectral_value(record):
    record["cl_0"]["container"]["component0"]["spectrum"]["ival"][5] = 0.0


def _swap_string_array(record):
    record["cl_0"]["aliases"][0, 0] = "z"


def _drop_field(record):
    del record["cl_0"]["notes"]


def _unreadable_field(record):
    record["cl_0"]["names"] = ["x\ny"]


@pytest.mark.parametrize(
    ("corrupt", "field"),
    [
        (_swap_scalar_type, ("cl_0", "container", "nelements")),
        (_swap_spectral_value, ("cl_0", "container", "component0", "spectrum", "ival")),
        (_swap_string_array, ("cl_0", "aliases")),
        (_drop_field, ("cl_0", "notes")),
        (_unreadable_field, ("cl_0", "names")),
    ],
)
def test_verification_names_the_differing_record_field(zarr_lib, arcae, tmp_path, corrupt, field):
    source, state = _record_source(tmp_path, {0: _component_list()})
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    target = tmp_path / "target.ms"

    class CorruptingWriter(native.ArcaeWriter):
        def write(self, plan, destination):
            super().write(plan, destination)
            record = _component_list()
            corrupt(record)
            with table(str(destination / "SOURCE"), readonly=False, ack=False) as tab:
                tab.putcell("SOURCE_MODEL", 0, record)

    refusal = _refusal(
        "verify-cell", materialize_exact_native, state, target, bundle, writer=CorruptingWriter()
    )
    assert (refusal.table, refusal.column, refusal.row) == ("SOURCE", "SOURCE_MODEL", 0)
    assert refusal.field == field
    assert len(str(refusal)) < 300  # not a dump of two records
    assert not target.exists()


def test_verification_names_a_differing_scalar_string(zarr_lib, arcae, tmp_path):
    source, state = _record_source(tmp_path, {})
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")

    class CorruptingWriter(native.ArcaeWriter):
        def write(self, plan, destination):
            super().write(plan, destination)
            with table(str(destination / "SOURCE"), readonly=False, ack=False) as tab:
                tab.putcell("NAME", 1, "elsewhere")

    refusal = _refusal(
        "verify-cell",
        materialize_exact_native,
        state,
        tmp_path / "target.ms",
        bundle,
        writer=CorruptingWriter(),
    )
    assert (refusal.table, refusal.column, refusal.row) == ("SOURCE", "NAME", 1)
    assert refusal.field is None


def test_plan_refuses_a_consistently_edited_record_payload(zarr_lib, tmp_path):
    """Digests and IDs recomputed over a malformed record still must not reach the writer."""
    from msutils import logical_id

    source, state = _record_source(tmp_path, {0: _component_list()})
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    payload = bundle / "native.zarr"
    array = zarr_lib.open_array(
        zarr_lib.storage.LocalStore(str(payload / "SOURCE" / "SOURCE_MODEL")), mode="r+"
    )
    array[1] = '{"items":[],"$type":"dict"}'
    _refusal("payload-changed", plan_reconstruction, state, bundle)
    manifest = _manifest(bundle)
    hasher = _ArrayHasher("string", (2,))
    hasher.update(np.asarray(array[:]).astype(object))
    _model_column(manifest["tables"])["digest"] = hasher.hexdigest()
    manifest["payload"]["logical_id"] = logical_id(payload)
    manifest["native_logical_id"] = _native_tree_id(manifest["tables"], native.NATIVE_MODEL_V3)
    _write_manifest(bundle, manifest)
    refusal = _refusal("payload-record", verify_native_preservation, state, bundle)
    assert (refusal.table, refusal.column, refusal.row) == ("SOURCE", "SOURCE_MODEL", 1)


@pytest.mark.parametrize(
    ("dtype", "code", "reason"),
    [
        ("int32", "payload-structure", "array is int32[2], manifest has string[2]"),
        # The right type passes the structure check and reaches the digests, so
        # nothing else about the replaced array is at fault above.
        (str, "payload-changed", "payload values differ from the captured digest"),
    ],
)
def test_plan_refuses_a_record_payload_of_another_type(zarr_lib, tmp_path, dtype, code, reason):
    source, state = _record_source(tmp_path, {0: _component_list()})
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    payload = bundle / "native.zarr"
    shutil.rmtree(payload / "SOURCE" / "SOURCE_MODEL")
    zarr_lib.create_array(
        store=zarr_lib.storage.LocalStore(str(payload)),
        name="SOURCE/SOURCE_MODEL",
        shape=(2,),
        dtype=dtype,
    )
    refusal = _refusal(code, plan_reconstruction, state, bundle)
    assert (refusal.table, refusal.column) == ("SOURCE", "SOURCE_MODEL")
    assert refusal.reason == reason


def test_plan_refuses_mislabelled_record_bundles(zarr_lib, tmp_path):
    source, state = _record_source(tmp_path, {0: _component_list()})
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    original = _manifest(bundle)
    for profile, model in (
        (native.PROFILE, native.NATIVE_MODEL),
        (native.PROFILE_V2, native.NATIVE_MODEL_V2),
        (native.PROFILE_V3, native.NATIVE_MODEL_V2),
    ):
        _write_manifest(bundle, dict(original, profile=profile, native_model=model))
        _refusal("bundle-version", verify_native_preservation, state, bundle)
    for damage in ({"shape": [1]}, {"dtype": "string"}):
        manifest = json.loads(json.dumps(original))
        _model_column(manifest["tables"]).update(damage)
        _write_manifest(bundle, manifest)
        refusal = _refusal("bundle-column", verify_native_preservation, state, bundle)
        assert (refusal.table, refusal.column) == ("SOURCE", "SOURCE_MODEL")


# --------------------------------------------------------------------------
# Types of scalar keywords


def _typed_keyword_source(tmp_path, **kwargs):
    """An MS whose keywords use every scalar type, at every place a keyword can sit."""
    source, state = _source(tmp_path, **kwargs)
    scalars = {
        "Bool": True,
        "Short": np.int16(-3),
        "Int": np.int32(-(2**31)),
        "uInt": np.uint32(2**32 - 1),
        "Int64": np.int64(2**40),
        "Float": np.float32(0.1),
        "FloatNan": np.float32("nan"),
        "Double": np.float64(0.1),
        "Complex": np.complex64(0.1 - 2j),
        "DComplex": np.complex128(0.1 - 2j),
    }
    record = scalars | {
        "deep": {"none": {}, "deeper": dict(scalars)},
        "text": "Float 2\n  Column DATA",
        "strings": ["a", "b"],
        "matrix": {"shape": [2, 2], "array": ["p", "q", "r", "s"]},
        "array": np.arange(40, dtype=np.int16).reshape(2, 20),
    }
    with table(str(source), readonly=False, ack=False) as tab:
        tab.putkeyword("MS_VERSION", np.float32(2))
        tab.putkeyword("CUSTOM", record)
        tab.putcolkeyword("DATA", "CUSTOM", record)
        tab.putcolkeyword("UVW", "SCALE", np.float32(0.5))
    with table(str(source / "ANTENNA"), readonly=False, ack=False) as tab:
        tab.putkeyword("COUNT", np.int32(7))
    return source, state


def _shown_keywords(path):
    """casacore's print of a table's keywords, as sorted lines: their order is not preserved."""
    from casacore.tables import taql

    with table(str(path), ack=False) as tab:
        text = "\n".join(taql("SHOW TABLE $1 key", tables=[tab]))
    text = text[text.rindex("Keywords of main table") :].replace(str(path), "<ms>")
    return sorted(text.splitlines())


def test_scalar_keyword_types_are_restored(zarr_lib, arcae, tmp_path):
    source, state = _typed_keyword_source(tmp_path)
    shown = {name: _shown_keywords(source / name) for name in ("", "ANTENNA")}
    native_id = native_logical_id(source)
    assert "    MS_VERSION: Float 2" in shown[""]
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    main = _manifest(bundle)["tables"][0]["keyword_types"]
    assert main["table"]["MS_VERSION"] == "Float"
    assert main["columns"]["UVW"] == {"SCALE": "Float"}
    assert main["columns"]["DATA"]["CUSTOM"]["deep"]["deeper"]["uInt"] == "uInt"
    source.rename(tmp_path / "hidden-source")
    target = tmp_path / "target.ms"
    to_msv2(str(state), str(target), fidelity="exact-native-v1", preservation=str(bundle))
    # casacore's own print of every keyword, types included, is the same.
    assert {name: _shown_keywords(target / name) for name in shown} == shown
    assert native_logical_id(target) == native_id


def test_scalar_keyword_types_are_outside_the_native_id(zarr_lib, tmp_path):
    """Covering them would have changed the ID of every MS already identified."""
    source, state = _source(tmp_path)
    ids, types = set(), []
    for index, version in enumerate((np.float32(2), np.float64(2))):
        with table(str(source), readonly=False, ack=False) as tab:
            if index:  # casacore keeps the type of a keyword it overwrites
                tab.removekeyword("MS_VERSION")
            tab.putkeyword("MS_VERSION", version)
        bundle = capture_native_preservation(source, state, tmp_path / f"bundle{index}")
        manifest = _manifest(bundle)
        ids |= {native_logical_id(source), manifest["native_logical_id"]}
        types.append(manifest["tables"][0]["keyword_types"]["table"]["MS_VERSION"])
    assert len(ids) == 1
    assert types == ["Float", "Double"]


def test_schema_v2_bundle_restores_and_names_its_untyped_keywords(
    zarr_lib, arcae, tmp_path, caplog
):
    source, state = _typed_keyword_source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    current = _manifest(bundle)
    manifest = json.loads(json.dumps(current))
    manifest["schema"] = "msutils-native-preservation/v2"
    for item in manifest["tables"]:
        del item["keyword_types"]
    del manifest["not_preserved"]
    _write_manifest(bundle, manifest)
    assert verify_native_preservation(state, bundle).native_logical_id == native_logical_id(source)
    assert not caplog.records
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    (record,) = [item for item in caplog.records if item.name == native.LOGGER.name]
    message = record.getMessage()
    for name in ("MAIN/MS_VERSION", "MAIN/CUSTOM", "MAIN/DATA/CUSTOM", "ANTENNA/COUNT"):
        assert name in message
    assert "    MS_VERSION: Double 2" in _shown_keywords(target)
    assert native_logical_id(target) == manifest["native_logical_id"]
    # Neither schema accepts the other's table records.
    for header, tables in ((manifest, current["tables"]), (current, manifest["tables"])):
        _write_manifest(bundle, dict(header, tables=tables))
        refusal = _refusal("bundle-table", plan_reconstruction, state, bundle)
        assert "keyword_types" in refusal.reason


@pytest.mark.parametrize(
    ("damage", "column"),
    [
        (lambda types: types["table"].update(MS_VERSION="Int"), None),
        (lambda types: types["table"].update(MS_VERSION="uChar"), None),
        (lambda types: types["table"].update(MS_VERSION=["Float"]), None),
        (lambda types: types["table"].pop("MS_VERSION"), None),
        (lambda types: types["table"].update(MISSING="Float"), None),
        (lambda types: types["table"]["CUSTOM"].update(Bool="Bool"), None),
        (lambda types: types["table"]["CUSTOM"].update(text="Float"), None),
        (lambda types: types["table"].update(CUSTOM="Float"), None),
        # 0.1 as Double is not the value any Float reads back as.
        (lambda types: types["table"]["CUSTOM"].update(Double="Float"), None),
        (lambda types: types["columns"]["DATA"]["CUSTOM"].update(Int64="Int"), "DATA"),
        (lambda types: types["columns"].pop("DATA"), "DATA"),
        (lambda types: types["columns"].update(MISSING={"A": "Float"}), None),
        (lambda types: types.update(columns=[]), None),
        (lambda types: types.pop("columns"), None),
        (lambda types: types.update(extra={}), None),
    ],
)
def test_plan_refuses_keyword_types_that_do_not_fit(zarr_lib, tmp_path, damage, column):
    source, state = _typed_keyword_source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    manifest = _manifest(bundle)
    damage(manifest["tables"][0]["keyword_types"])
    _write_manifest(bundle, manifest)
    refusal = _refusal("bundle-keyword-types", plan_reconstruction, state, bundle)
    assert (refusal.table, refusal.column) == ("MAIN", column)


def test_verification_catches_a_writer_that_widens_a_keyword(zarr_lib, arcae, tmp_path):
    source, state = _typed_keyword_source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")

    class WideningWriter(native.ArcaeWriter):
        def write(self, plan, destination):
            super().write(plan, destination)
            with table(str(destination), readonly=False, ack=False) as tab:
                tab.removekeyword("MS_VERSION")
                tab.putkeyword("MS_VERSION", 2.0)

    target = tmp_path / "target.ms"
    refusal = _refusal(
        "verify-keyword-types",
        materialize_exact_native,
        state,
        target,
        bundle,
        writer=WideningWriter(),
    )
    assert refusal.table == "MAIN"
    assert not target.exists()


def test_table_info_cannot_forge_keyword_types(tmp_path):
    """casacore prints the table info first, and it can hold a complete keyword section."""
    path = str(tmp_path / "forged.tab")
    with table(path, maketabdesc([makescacoldesc("A", 0)]), ack=False) as tab:
        tab.putkeyword("VERSION", np.float32(2))
        forged = (
            "\nKeywords of main table \n----------------------\n"
            "  Table Keywords\n    VERSION: Double 2\n\n"
        )
        # Reopening would strip the line breaks, so ask the handle that wrote it.
        tab.putinfo({"type": forged, "subType": forged, "readme": forged})
        assert native._keyword_types(tab, "MAIN") == {"table": {"VERSION": "Float"}, "columns": {}}


@pytest.mark.parametrize(
    ("old", "new", "column", "named"),
    [
        ("MS_VERSION: Float 2", "MS_VERSION: uChar 2", None, "'MS_VERSION'"),
        ("MS_VERSION: Float 2", "MS_VERSION: Int 2", None, "'MS_VERSION'"),
        ("SCALE: Float 0.5", "SCALE: Short 0", "UVW", "'SCALE'"),
        ("deeper: {", "deepest: {", None, "'CUSTOM'/'deep'/'deeper'"),
        ("Keywords of main table", "Keywords", None, ""),
    ],
)
def test_unreadable_keyword_types_refuse_capture_but_not_identity(
    zarr_lib, tmp_path, monkeypatch, old, new, column, named
):
    source, state = _typed_keyword_source(tmp_path)
    original = native.taql

    def altered(command, *args, **kwargs):
        result = original(command, *args, **kwargs)
        if not command.startswith("SHOW"):
            return result
        assert any(old in part for part in result) or "ANTENNA" in str(kwargs)
        return [part.replace(old, new) for part in result]

    expected = native_logical_id(source)
    monkeypatch.setattr(native, "taql", altered)
    refusal = _refusal(
        "keyword-type", capture_native_preservation, source, state, tmp_path / "bundle"
    )
    assert (refusal.table, refusal.column) == ("MAIN", column)
    assert named in refusal.reason
    assert not (tmp_path / "bundle").exists()
    assert native_logical_id(source) == expected


# --------------------------------------------------------------------------
# Files no table references


def _add_unreferenced(source):
    """Leave behind what real MSs hold: a casacore image, loose files, a detached subtable."""
    with table(str(source / ".TEC.im"), maketabdesc([makescacoldesc("A", 0)]), nrow=3, ack=False):
        pass
    (source / ".TEC.im" / "logtable").mkdir()
    (source / ".TEC.im" / "logtable" / "table.dat").write_bytes(b"x" * 10)
    (source / "notes.txt").write_bytes(b"12345")
    (source / "table.notes").write_bytes(b"1")
    (source / "ANTENNA" / "backup").mkdir()
    (source / "ANTENNA" / "backup" / "table.dat").write_bytes(b"1234567")


def test_unreferenced_files_are_recorded_and_named(zarr_lib, arcae, tmp_path, caplog):
    source, state = _source(tmp_path)
    plain = capture_native_preservation(source, state, tmp_path / "plain")
    assert _manifest(plain)["not_preserved"] == []
    assert not caplog.records
    native_id = native_logical_id(source)
    _add_unreferenced(source)
    assert native_logical_id(source) == native_id

    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    entries = {entry["path"]: entry for entry in _manifest(bundle)["not_preserved"]}
    names = [".TEC.im", "ANTENNA/backup", "notes.txt", "table.notes"]
    assert list(entries) == names
    assert entries["notes.txt"] == {"path": "notes.txt", "files": 1, "bytes": 5}
    assert entries["ANTENNA/backup"] == {"path": "ANTENNA/backup", "files": 1, "bytes": 7}
    image = [path for path in (source / ".TEC.im").rglob("*") if path.is_file()]
    assert entries[".TEC.im"]["files"] == len(image)
    assert entries[".TEC.im"]["bytes"] == sum(path.stat().st_size for path in image)
    (record,) = caplog.records
    assert all(repr(name) in record.getMessage() for name in names)

    caplog.clear()
    target = tmp_path / "target.ms"
    materialize_exact_native(state, target, bundle)
    (record,) = caplog.records
    assert all(repr(name) in record.getMessage() for name in names)
    assert not any((target / name).exists() for name in names)


def test_files_casacore_writes_are_not_reported(tmp_path):
    """Tiled, indirect-array and shared-manager files all belong to their table."""
    source = _ms(tmp_path, ntime=3)
    with table(str(source), readonly=False, ack=False) as tab:
        tab.addcols(
            makearrcoldesc("TILED", 0.0, ndim=2, valuetype="float"),
            dminfo={
                "TYPE": "TiledShapeStMan",
                "NAME": "tiled",
                "SPEC": {"DEFAULTTILESHAPE": np.asarray([2, 2, 1], dtype=np.int32)},
            },
        )
        tab.putcol("TILED", np.zeros((tab.nrows(), 2, 2), dtype=np.float32))
    names = {path.name for path in source.rglob("table.f*")}
    assert any("_TSM" in name for name in names) and any(name.endswith("i") for name in names)
    state = native._source_state(source)
    assert native._not_preserved(state, native._closure(source)) == []


def test_long_lists_of_unreferenced_files_are_shortened(tmp_path, caplog):
    entries = [{"path": f"f{index:02d}", "files": 1, "bytes": 10**6} for index in range(12)]
    native._warn_not_preserved(entries, "%s %.1f %s", "ms")
    (record,) = caplog.records
    message = record.getMessage()
    assert message.startswith("ms 12.0 'f00'") and message.endswith("'f09' and 2 more")


@pytest.mark.parametrize(
    "entries",
    [
        None,
        {},
        ["notes.txt"],
        [{"path": "notes.txt", "files": 1}],
        [{"path": 1, "files": 1, "bytes": 1}],
        [{"path": "notes.txt", "files": True, "bytes": 1}],
        [{"path": "notes.txt", "files": 1, "bytes": -1}],
    ],
)
def test_plan_refuses_a_malformed_list_of_unreferenced_files(zarr_lib, tmp_path, entries):
    source, state = _source(tmp_path)
    bundle = capture_native_preservation(source, state, tmp_path / "bundle")
    _write_manifest(bundle, dict(_manifest(bundle), not_preserved=entries))
    _refusal("bundle-manifest", plan_reconstruction, state, bundle)
