"""Data-only native MSv2 preservation for exact, bounded reconstruction.

The bundle records every supported native table component.  It deliberately
does not contain casacore table files: a target is built afresh, with a
writer adapter that can later be replaced without changing the bundle.

Bundle schema ``msutils-native-preservation/v3`` is a directory holding
exactly ``manifest.json`` (descriptors, info, managers, keywords, references,
definedness, digests) and ``native.zarr``, a Zarr v3 hierarchy with one group
per table and one array per defined column. Both the payload and the
companion MSv4 tree are bound by :mod:`msutils.logical` IDs rather than by
file bytes, so a lossless rechunk or recompression of either tree keeps the
bundle valid while any change of value, keyword or structure refuses.

Three identities are recorded and recomputed on every plan:

* ``msv4.logical_id`` -- the MSv4 tree, a pairing binding only (the exact
  writer never reads MSv4 values);
* ``payload.logical_id`` -- ``native.zarr`` as stored;
* ``native_logical_id`` -- the logical hash of a *virtual* tree of the
  native MSv2 (``msutils-native-model/v1``, ``/v2`` or ``/v3``: one group per
  table whose attributes are the canonical native metadata, one array per
  defined column). It is computed identically from a live MSv2, from the
  bundle and from a materialised target, which is what lets a caller
  re-validate a restored MS against the state it came from.

A record column (model v3) is one string array in both trees: the canonical
typed text of each row's record. python-casacore's ``getcell`` drops the
width of a record's numeric scalars, so they are read from casacore's own
printed form (``table.toascii``, through a private temporary file). Anything
that form does not settle is refused, never guessed.

The types of numeric scalar keywords are lost the same way and recovered the
same way, from ``SHOW TABLE``. The bundle records them beside the keywords. No
logical ID covers them, so every existing native ID stands.
"""

from __future__ import annotations

import base64
import binascii
import ctypes
import errno
import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from casacore.tables import table, taql

from . import _tables
from .logical import (
    _ID,
    _MAX_CHUNK_BYTES,
    _MAX_STRING_CHUNK_ELEMENTS,
    _READ_BYTES,
    LOGICAL_HASH,
    LogicalIdRefusal,
    TreeDigests,
    _Array,
    _ArrayHasher,
    _format_id,
    _Group,
    _group_digest,
    _no_duplicates,
    _Pool,
    _pool,
    _tree_digests,
)

LOGGER = logging.getLogger(__name__)

SCHEMA = "msutils-native-preservation/v3"
PROFILE = "fixed-shape-defined-or-empty/v1"
NATIVE_MODEL = "msutils-native-model/v1"
PROFILE_V2 = "fixed-shape-defined-or-empty/v2"
NATIVE_MODEL_V2 = "msutils-native-model/v2"
PROFILE_V3 = "fixed-shape-defined-or-empty/v3"
NATIVE_MODEL_V3 = "msutils-native-model/v3"
_SCHEMA_V1 = "msutils-native-preservation/v1"
#: Still read. It lacks ``keyword_types`` and ``not_preserved``.
_SCHEMA_V2 = "msutils-native-preservation/v2"
_PAYLOAD = "native.zarr"
_MANAGER_TYPES = {"StandardStMan", "IncrementalStMan", "TiledColumnStMan", "TiledShapeStMan"}
#: Files casacore itself writes into a table directory.
_TABLE_FILE = re.compile(r"table\.(?:dat|info|lock|mf|mfh5|f\d+\w*)\Z")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_MAX_MANIFEST_BYTES = 64 * 1024 * 1024
_MAX_METADATA_BYTES = 64 * 1024 * 1024
_MAX_METADATA_RANK = 8
#: Target decoded size of one payload chunk when ``block_rows`` is ``None``.
_AUTO_CHUNK_BYTES = 64 * 1024 * 1024
#: Rows per payload chunk for string columns when ``block_rows`` is ``None``.
_AUTO_STRING_ROWS = 4096
#: Rows per ``getcolshapestring`` call when checking shape uniformity.
_SHAPE_ROWS = 65536
_MANIFEST_KEYS = {
    "schema",
    "profile",
    "hash",
    "native_model",
    "msv4",
    "payload",
    "native_logical_id",
    "tables",
    "coverage",
    "created_by",
    "not_preserved",
}
_COLUMN_KEYS = {"name", "defined", "shape", "dtype", "digest"}
_TABLE_KEYS = {
    "id",
    "rows",
    "descriptor",
    "info",
    "managers",
    "keywords",
    "references",
    "columns",
    "components",
    "keyword_types",
}

#: casacore ``valueType`` -> logical tag and Zarr ``data_type`` of the payload.
#: Records are stored as text (see ``_RECORD``). Anything else (``ushort``,
#: ``char``, tables) is refused before any cell is read: python-casacore cannot
#: even read ``ushort`` cells.
_VALUE_TYPES = {
    "boolean": "bool",
    "uchar": "uint8",
    "short": "int16",
    "int": "int32",
    "uint": "uint32",
    "int64": "int64",
    "float": "float32",
    "double": "float64",
    "complex": "complex64",
    "dcomplex": "complex128",
    "string": "string",
}
_NUMPY = {tag: np.dtype(tag) for tag in _VALUE_TYPES.values() if tag != "string"}
# Planning estimate for one string element when sizing a read batch.
_STRING_ITEM_BYTES = 64

#: casacore ``valueType`` and manifest ``dtype`` of a record column.
_RECORD = "record"
#: casacore's printed type name -> dtype, for every numeric or boolean type
#: python-casacore writes into a record as the type it read. ``uChar`` is
#: absent: it would be written back as ``Int`` or ``Short``.
_RECORD_TYPES = {
    "Bool": "bool",
    "Short": "int16",
    "Int": "int32",
    "uInt": "uint32",
    "Int64": "int64",
    "Float": "float32",
    "Double": "float64",
    "Complex": "complex64",
    "DComplex": "complex128",
}
_RECORD_SCALAR = re.compile(rb"(\w+) ([^\n]*)\n")
_RECORD_ARRAY = re.compile(
    rb"(\w+) array with shape \[([^]\n]*)\](?:, first values:)?\n( *)\[[^\n]*\]\n"
)
_REST_OF_LINE = re.compile(rb"[^\n]*\n")
#: Ceiling on one record's canonical text.
_MAX_RECORD_BYTES = 64 * 1024 * 1024
_MAX_RECORD_DEPTH = 32
#: Most record rows per payload chunk and per read.
_RECORD_ROWS = 32


class NativePreservationRefusal(ValueError):
    """A structured, preflight refusal for content outside the exact profile.

    ``table``, ``column`` and ``row`` locate the content where that is known.
    ``field`` is the path of names inside a record cell, ``()`` for the record
    as a whole, and ``None`` for anything that is not a record cell.
    """

    def __init__(
        self,
        code: str,
        reason: str,
        *,
        table: str | None = None,
        column: str | None = None,
        row: int | None = None,
        field: tuple[str, ...] | None = None,
    ):
        self.code, self.table, self.column, self.row = code, table, column, row
        self.reason, self.field = reason, field
        location = "/".join(str(value) for value in (table, column, row) if value is not None)
        if field:
            location += " field " + "/".join(repr(name) for name in field)
        super().__init__(f"{code}{f' at {location}' if location else ''}: {reason}")


@dataclass(frozen=True)
class NativePreservationIds:
    """The three logical IDs a verified preservation bundle binds.

    Attributes:
        msv4_logical_id: :func:`~msutils.logical_id` of the paired MSv4 tree.
        payload_logical_id: :func:`~msutils.logical_id` of the bundle's
            ``native.zarr`` payload.
        native_logical_id: :func:`~msutils.native_logical_id` of the native
            MSv2 the bundle restores, independent of both representations.
    """

    msv4_logical_id: str
    payload_logical_id: str
    native_logical_id: str
    profile: str = PROFILE
    native_model: str = NATIVE_MODEL


def _publish_new(source: Path, destination: Path) -> None:
    """Atomically publish a directory without replacing a concurrent owner."""
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise NativePreservationRefusal("atomic-publish", "renameat2 is unavailable")
    result = renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1)
    if result:
        error = ctypes.get_errno()
        if error == errno.EEXIST:
            raise FileExistsError(destination)
        if error in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP):
            raise NativePreservationRefusal(
                "atomic-publish", "filesystem or kernel lacks renameat2 no-replace"
            )
        raise OSError(error, os.strerror(error), destination)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_state(root: Path) -> list[tuple[str, int, str]]:
    """Content inventory of the complete contained native tree under read locks."""
    state = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise NativePreservationRefusal("source-symlink", str(path))
        if path.is_file():
            state.append((path.relative_to(root).as_posix(), path.stat().st_size, _hash_file(path)))
    return state


def _not_preserved(
    state: list[tuple[str, int, str]], table_ids: Iterable[str]
) -> list[dict[str, Any]]:
    """Files of the source that belong to no table in the closure, so are not in the bundle.

    Each entry is a file or a whole directory directly inside a table's directory.
    """
    subtables = set(table_ids) - {"MAIN"}
    found: dict[str, dict[str, Any]] = {}
    for path, size, _ in state:
        parts = path.split("/")
        owner = parts[:1] if len(parts) > 1 and parts[0] in subtables else []
        inside = parts[len(owner) :]
        if len(inside) == 1 and _TABLE_FILE.match(inside[0]):
            continue
        name = "/".join((*owner, inside[0]))
        entry = found.setdefault(name, {"path": name, "files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += size
    return [found[name] for name in sorted(found)]


def _warn_not_preserved(entries: Sequence[dict[str, Any]], message: str, subject: object) -> None:
    if not entries:
        return
    shown = ", ".join(repr(entry["path"]) for entry in entries[:10])
    more = f" and {len(entries) - 10} more" if len(entries) > 10 else ""
    LOGGER.warning(
        message, subject, sum(entry["bytes"] for entry in entries) / 1e6, f"{shown}{more}"
    )


def _manager_identity(managers: dict[str, Any], model: str = NATIVE_MODEL) -> dict[str, Any]:
    """Return storage-manager state relevant to canonical native identity.

    V1 excludes only ``StandardStMan.SPEC.IndexLength``, a regenerated
    physical index length. V2 and v3 retain manager type, name, column bindings
    and declared settings, while excluding outer ``SEQNR`` and regenerated
    physical fields: Standard ``IndexLength``, tiled ``HYPERCUBES`` and
    nested ``SEQNR``, and TiledShape ``IndexSize``. Every version preserves
    the raw source record in the bundle.
    """
    if model in (NATIVE_MODEL_V2, NATIVE_MODEL_V3):
        identity = {}
        for manager in managers.values():
            kind = manager.get("TYPE")
            if kind not in _MANAGER_TYPES:
                raise NativePreservationRefusal("storage-manager", str(kind))
            # These fields describe the manager binding and declared default
            # configuration. Casacore regenerates the remaining physical
            # hypercube/index bookkeeping when a fresh table is populated.
            if not isinstance(manager.get("SPEC"), dict):
                raise NativePreservationRefusal("storage-manager", "invalid manager specification")
            spec = dict(manager["SPEC"])
            physical = {
                "StandardStMan": {"IndexLength"},
                "IncrementalStMan": set(),
                "TiledColumnStMan": {"HYPERCUBES", "SEQNR"},
                "TiledShapeStMan": {"HYPERCUBES", "SEQNR", "IndexSize"},
            }[kind]
            declared = {
                "StandardStMan": {"MaxCacheSize", "BUCKETSIZE", "PERSCACHESIZE"},
                "IncrementalStMan": {"MaxCacheSize", "BUCKETSIZE", "PERSCACHESIZE"},
                "TiledColumnStMan": {"MaxCacheSize", "DEFAULTTILESHAPE", "MAXIMUMCACHESIZE"},
                "TiledShapeStMan": {"MaxCacheSize", "DEFAULTTILESHAPE", "MAXIMUMCACHESIZE"},
            }[kind]
            if set(manager) != {"TYPE", "NAME", "SEQNR", "SPEC", "COLUMNS"} or set(spec) - (
                physical | declared
            ):
                raise NativePreservationRefusal("storage-manager", "unsupported manager fields")
            if kind.startswith("Tiled"):
                cubes = spec.get("HYPERCUBES", {})
                if not isinstance(cubes, dict):
                    raise NativePreservationRefusal("storage-manager", "invalid tiled hypercubes")
                for cube in cubes.values():
                    if (
                        not isinstance(cube, dict)
                        or set(cube) != {"CubeShape", "TileShape", "CellShape", "BucketSize", "ID"}
                        or not isinstance(cube["ID"], dict)
                        or cube["ID"]
                    ):
                        raise NativePreservationRefusal(
                            "storage-manager", "unsupported hypercube fields"
                        )
                    for dimension in ("CubeShape", "TileShape", "CellShape"):
                        extent = np.asarray(cube[dimension])
                        if extent.ndim != 1 or extent.dtype.kind not in "iu" or np.any(extent < 0):
                            raise NativePreservationRefusal(
                                "storage-manager", "invalid hypercube dimensions"
                            )
                    if not isinstance(cube["BucketSize"], int) or cube["BucketSize"] < 0:
                        raise NativePreservationRefusal(
                            "storage-manager", "invalid hypercube bucket"
                        )
            for key in physical:
                spec.pop(key, None)
            columns = manager.get("COLUMNS")
            if (
                not isinstance(columns, list)
                or not columns
                or not all(isinstance(c, str) for c in columns)
                or not isinstance(manager.get("NAME"), str)
            ):
                raise NativePreservationRefusal("storage-manager", "invalid column bindings")
            record = {"TYPE": kind, "NAME": manager.get("NAME"), "COLUMNS": columns, "SPEC": spec}
            binding = tuple(sorted(columns))
            if binding in identity:
                raise NativePreservationRefusal("storage-manager", "duplicate column bindings")
            identity[binding] = record
        return {"|".join(binding): identity[binding] for binding in sorted(identity)}
    identity: dict[str, Any] = {}
    for name, manager in managers.items():
        normalized = dict(manager)
        spec = dict(normalized.get("SPEC", {}))
        if normalized.get("TYPE") == "StandardStMan":
            spec.pop("IndexLength", None)
        normalized["SPEC"] = spec
        identity[name] = normalized
    return identity


def _refuse_contained_bundle(
    source: Path,
    zarr: Path,
    destination: Path,
    source_input: str | os.PathLike,
    zarr_input: str | os.PathLike,
) -> None:
    """Reject lexical and symlink-resolved containment before any mkdir."""
    lexical_target = Path(os.path.abspath(destination))
    canonical_target = destination.resolve(strict=False)
    for target, roots in (
        (lexical_target, (Path(os.path.abspath(source_input)), Path(os.path.abspath(zarr_input)))),
        (canonical_target, (source, zarr)),
    ):
        if any(target == root or root in target.parents for root in roots):
            raise NativePreservationRefusal(
                "bundle-contained", "bundle must be outside source MS and Zarr trees"
            )


def _require_identifier(name: str, kind: str, *, table_id: str, column: str | None = None) -> None:
    if not isinstance(name, str) or not _IDENTIFIER.fullmatch(name):
        raise NativePreservationRefusal(
            "unsupported-name",
            f"{kind} {name!r} is outside the exact-native profile",
            table=table_id,
            column=column,
        )


def _require_node_names(names: list[str], kind: str, *, table_id: str) -> None:
    """Names that become Zarr nodes: not reserved, and distinct ignoring case.

    Zarr v3 reserves names starting with ``__``; a case-insensitive collision
    would make the payload unreadable once copied to a case-insensitive
    filesystem.
    """
    seen: dict[str, str] = {}
    for name in names:
        column = name if kind == "column" else None
        if name.startswith("__"):
            raise NativePreservationRefusal(
                "unsupported-name",
                f"{kind} {name!r} starts with '__', which Zarr reserves",
                table=table_id,
                column=column,
            )
        folded = name.casefold()
        if folded in seen:
            raise NativePreservationRefusal(
                "unsupported-name",
                f"{kind} {name!r} collides with {seen[folded]!r} ignoring case",
                table=table_id,
                column=column,
            )
        seen[folded] = name


def _encode(value: Any) -> Any:
    """Encode every value in an explicit tagged envelope.

    Ordinary dictionaries are always ``dict`` envelopes, even if their keys
    happen to be ``kind`` or ``hex``.  No user metadata can impersonate a
    codec tag on decode.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufcUS":
            raise NativePreservationRefusal("metadata-dtype", f"unsupported dtype {value.dtype}")
        _array_layout(
            {"dtype": value.dtype.str, "shape": list(value.shape)}, text=value.dtype.kind == "U"
        )
        if value.dtype.kind == "U":
            return {
                "$type": "text-array",
                "dtype": value.dtype.str,
                "shape": list(value.shape),
                "items": value.ravel().tolist(),
            }
        data = np.ascontiguousarray(value)
        return {
            "$type": "array",
            "dtype": data.dtype.str,
            "shape": list(data.shape),
            "base64": base64.b64encode(data.tobytes()).decode("ascii"),
        }
    if isinstance(value, np.generic):
        return {"$type": "scalar", "dtype": value.dtype.str, "value": _encode(np.asarray(value))}
    if value is None:
        return {"$type": "none"}
    if isinstance(value, str):
        return {"$type": "str", "value": value}
    if isinstance(value, bool):
        return {"$type": "bool", "value": value}
    if isinstance(value, int):
        return {"$type": "int", "value": str(value)}
    if isinstance(value, float):
        return {"$type": "float", "hex": value.hex()}
    if isinstance(value, complex):
        return {"$type": "complex", "real": value.real.hex(), "imag": value.imag.hex()}
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise NativePreservationRefusal(
                "metadata-key", "metadata dictionary keys must be strings"
            )
        return {"$type": "dict", "items": [[key, _encode(item)] for key, item in value.items()]}
    if isinstance(value, tuple):
        return {"$type": "tuple", "items": [_encode(item) for item in value]}
    if isinstance(value, list):
        return {"$type": "list", "items": [_encode(item) for item in value]}
    raise NativePreservationRefusal("metadata-type", f"unsupported type {type(value).__name__}")


def _array_layout(value: dict[str, Any], *, text: bool) -> tuple[np.dtype, tuple[int, ...], int]:
    """Validate allocation size before decoding attacker-controlled metadata."""
    dtype_name, shape = value.get("dtype"), value.get("shape")
    if not isinstance(dtype_name, str) or len(dtype_name) > 32:
        raise NativePreservationRefusal("metadata-dtype", "invalid array dtype")
    try:
        dtype = np.dtype(dtype_name)
    except (TypeError, ValueError, OverflowError) as exc:
        raise NativePreservationRefusal("metadata-dtype", "invalid array dtype") from exc
    allowed = "U" if text else "biufcS"
    if dtype.kind not in allowed or dtype.fields is not None or dtype.subdtype is not None:
        raise NativePreservationRefusal("metadata-dtype", "unsupported array dtype")
    if dtype.itemsize < 1 or dtype.itemsize > _MAX_METADATA_BYTES:
        raise NativePreservationRefusal("metadata-size", "invalid array item size")
    if not isinstance(shape, list) or len(shape) > _MAX_METADATA_RANK:
        raise NativePreservationRefusal("metadata-shape", "invalid array rank")
    count = 1
    for extent in shape:
        if type(extent) is not int or not 0 <= extent <= _MAX_METADATA_BYTES:
            raise NativePreservationRefusal("metadata-shape", "invalid array dimension")
        if count and extent > _MAX_METADATA_BYTES // dtype.itemsize // count:
            raise NativePreservationRefusal("metadata-size", "array exceeds metadata ceiling")
        count *= extent
    size = count * dtype.itemsize
    if size > _MAX_METADATA_BYTES:
        raise NativePreservationRefusal("metadata-size", "array exceeds metadata ceiling")
    return dtype, tuple(shape), size


def _decode(value: Any) -> Any:
    if not isinstance(value, dict) or not isinstance(value.get("$type"), str):
        raise NativePreservationRefusal("metadata-codec", "missing typed envelope")
    kind = value["$type"]
    if kind == "array":
        dtype, shape, size = _array_layout(value, text=False)
        payload = value.get("base64")
        if not isinstance(payload, str) or len(payload) != 4 * ((size + 2) // 3):
            raise NativePreservationRefusal("metadata-size", "binary payload size mismatch")
        try:
            raw = base64.b64decode(payload, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise NativePreservationRefusal("metadata-codec", "invalid base64 payload") from exc
        if len(raw) != size:
            raise NativePreservationRefusal("metadata-size", "binary payload size mismatch")
        return np.frombuffer(raw, dtype=dtype).copy().reshape(shape)
    if kind == "text-array":
        dtype, shape, size = _array_layout(value, text=True)
        items = value.get("items")
        count = size // dtype.itemsize
        if (
            not isinstance(items, list)
            or len(items) != count
            or any(not isinstance(item, str) or len(item) > dtype.itemsize // 4 for item in items)
        ):
            raise NativePreservationRefusal("metadata-codec", "invalid text array items")
        return np.asarray(items, dtype=dtype).reshape(shape)
    if kind == "scalar":
        return _decode(value["value"])[()]
    if kind == "none":
        return None
    if kind == "str":
        return value["value"]
    if kind == "bool":
        return value["value"]
    if kind == "int":
        return int(value["value"])
    if kind == "float":
        return float.fromhex(value["hex"])
    if kind == "complex":
        return complex(float.fromhex(value["real"]), float.fromhex(value["imag"]))
    if kind == "dict":
        return {key: _decode(item) for key, item in value["items"]}
    if kind == "list":
        return [_decode(item) for item in value["items"]]
    if kind == "tuple":
        return tuple(_decode(item) for item in value["items"])
    raise NativePreservationRefusal("metadata-codec", f"unknown typed envelope {kind!r}")


def _references(keywords: dict[str, Any], owner: Path, source: Path, table_id: str):
    ordinary, references = {}, {}
    for name, value in keywords.items():
        _require_identifier(name, "keyword/reference", table_id=table_id)
        if _is_reference(value):
            raw = Path(value[7:])
            target = (raw if raw.is_absolute() else owner / raw).resolve(strict=True)
            try:
                relative = target.relative_to(source)
            except ValueError:
                raise NativePreservationRefusal(
                    "external-reference", str(target), table=table_id
                ) from None
            if len(relative.parts) != 1:
                raise NativePreservationRefusal("nested-reference", str(relative), table=table_id)
            references[name] = relative.as_posix()
        else:
            ordinary[name] = _encode(value)
    return ordinary, references


# --------------------------------------------------------------------------
# Logical identities


def _logical_or_refuse(root: Path, where: str, *, check=None) -> TreeDigests:
    """Hash a tree, reporting a reading-policy refusal in the bundle's shape."""
    try:
        return _tree_digests(root, check=check)
    except LogicalIdRefusal as exc:
        raise NativePreservationRefusal(
            exc.code, f"{where}: {exc.path or '/'}: {exc.reason}"
        ) from exc


def _native_tree_id(
    tables: list[dict[str, Any]] | tuple[dict[str, Any], ...], model: str = NATIVE_MODEL
) -> str:
    """Logical ID of the selected native virtual tree of table records.

    Each record is a manifest table entry whose defined columns carry their
    array digest. Manager comparison follows the selected native model (see
    :func:`_manager_identity`). The profile is not itself hashed; a new
    model version is selected when newly supported content changes the
    canonical native representation.
    """
    children = {}
    for item in tables:
        arrays = {
            col["name"]: (b"A", bytes.fromhex(col["digest"]))
            for col in item["columns"]
            if col["defined"]
        }
        attributes = {
            "rows": item["rows"],
            "descriptor": item["descriptor"],
            "info": item["info"],
            "managers": _encode(_manager_identity(_decode(item["managers"]), model)),
            "keywords": item["keywords"],
            "references": item["references"],
            "columns": [
                {key: col[key] for key in ("name", "defined", "shape", "dtype")}
                for col in item["columns"]
            ],
        }
        children[item["id"]] = (b"G", _group_digest(attributes, arrays))
    return _format_id(_group_digest({"msutils_native_model": model}, children))


def _version_for_tables(
    tables: list[dict[str, Any]] | tuple[dict[str, Any], ...],
) -> tuple[str, str]:
    """Keep historical identity for sources already supported by v1 or v2."""
    if any(col["dtype"] == _RECORD for item in tables for col in item["columns"]):
        return PROFILE_V3, NATIVE_MODEL_V3
    for item in tables:
        if any(m["TYPE"].startswith("Tiled") for m in _decode(item["managers"]).values()):
            return PROFILE_V2, NATIVE_MODEL_V2
        for desc in _decode(item["descriptor"]).values():
            if isinstance(desc, dict) and any(
                isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == 0
                for v in desc.get("keywords", {}).values()
            ):
                return PROFILE_V2, NATIVE_MODEL_V2
        if any(col["defined"] and 0 in col["shape"] for col in item["columns"]):
            return PROFILE_V2, NATIVE_MODEL_V2
    return PROFILE, NATIVE_MODEL


# --------------------------------------------------------------------------
# Reading native tables


def _closure(source: Path) -> dict[str, Path]:
    """MAIN plus the subtables its keywords reference, by table id."""
    with table(str(source), readonly=True, ack=False) as main:
        _, references = _references(main.getkeywords(), source, source, "MAIN")
    paths = {"MAIN": source}
    for name, relative in references.items():
        _require_identifier(name, "referenced table", table_id="MAIN")
        _require_identifier(relative, "referenced table path", table_id="MAIN")
        if name != relative:
            raise NativePreservationRefusal("reference-alias", relative, table="MAIN")
        paths[name] = source / relative
    _require_node_names(list(paths), "table", table_id="MAIN")
    return paths


@contextmanager
def _read_locked(paths: dict[str, Path]) -> Iterator[dict[str, Any]]:
    """Hold casacore user read locks on the whole closure while reading it.

    The source content inventory (:func:`_source_state`) additionally catches
    writers that bypass casacore locking.
    """
    with ExitStack() as locks:
        handles = {}
        for table_id, path in paths.items():
            handle = locks.enter_context(
                table(str(path), readonly=True, ack=False, lockoptions="user")
            )
            handle.lock(write=False)
            locks.callback(handle.unlock)
            handles[table_id] = handle
        yield handles


def _table_metadata(tab: Any, path: Path, table_id: str, source: Path) -> dict[str, Any]:
    """Canonical native metadata of one table, with the profile's name/type refusals.

    Shared by capture and by verification's native-ID rebuild, so the two
    cannot extract metadata differently.
    """
    _require_identifier(table_id, "table", table_id=table_id)
    desc = tab.getdesc()
    info = tab.info()
    keywords, refs = _references(tab.getkeywords(), path, source, table_id)
    desc.pop("_keywords_", None)
    desc.pop("_private_keywords_", None)
    names = tab.colnames()
    for name in names:
        _require_identifier(name, "column", table_id=table_id, column=name)
        for keyword, value in desc[name].get("keywords", {}).items():
            _require_identifier(keyword, "column keyword", table_id=table_id, column=name)
            if isinstance(value, list) and not value:
                # A bare [] has lost its element type. Native TaQL reliably
                # identifies an empty string keyword, but promotes narrower
                # numeric types, so those cannot be reconstructed from [].
                # A typed ndarray already holds the native type and shape;
                # never replace it with a promoted TaQL type.
                try:
                    with _tables.query(
                        f"SELECT \\{name}::\\{keyword} AS V FROM $1", [tab]
                    ) as result:
                        value_type = result.getcoldesc("V")["valueType"]
                    shape = tuple(
                        int(x)
                        for x in np.asarray(
                            taql(f"CALC SHAPE(\\{name}::\\{keyword}) FROM $1", tables=[tab])
                        ).reshape(-1)
                    )
                    if value_type != "string" or not shape or shape[0] != 0:
                        raise ValueError("bare empty keyword lacks a reliable native type/shape")
                    desc[name]["keywords"][keyword] = np.empty(shape, dtype="U1")
                except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                    raise NativePreservationRefusal(
                        "empty-typed-keyword",
                        f"{keyword} has no supported native type/shape: {exc}",
                        table=table_id,
                        column=name,
                    ) from exc
    _require_node_names(names, "column", table_id=table_id)
    managers = tab.getdminfo()
    for manager in managers.values():
        if manager.get("TYPE") not in _MANAGER_TYPES:
            raise NativePreservationRefusal(
                "storage-manager", str(manager.get("TYPE")), table=table_id
            )
    types = {}
    for name in names:
        value_type = desc[name].get("valueType")
        if value_type == _RECORD:
            types[name] = _RECORD
            continue
        if value_type not in _VALUE_TYPES:
            raise NativePreservationRefusal(
                "column-type",
                f"casacore valueType {value_type!r} is outside the exact-native profile",
                table=table_id,
                column=name,
            )
        types[name] = _VALUE_TYPES[value_type]
    return {
        "id": table_id,
        "rows": tab.nrows(),
        "descriptor": _encode(desc),
        "info": _encode(info),
        "managers": _encode(managers),
        "keywords": keywords,
        "references": refs,
        "names": names,
        "types": types,
    }


def _definedness(tab: Any, types: dict[str, str]) -> dict[str, np.ndarray]:
    """Per-row definedness of every column in one TaQL pass that reads no cells.

    TaQL does not know record columns, so those are asked cell by cell.
    """
    nrows = tab.nrows()
    if not nrows:
        return {name: np.zeros(0, dtype=bool) for name in types}
    records = {
        name: np.array([tab.iscelldefined(name, row) for row in range(nrows)], dtype=bool)
        for name, tag in types.items()
        if tag == _RECORD
    }
    names = [name for name in types if name not in records]
    if not names:
        return records
    # Names are identifiers (checked by the caller); the backslash escapes
    # TaQL keywords such as FROM or F used as column names.
    columns = ", ".join(f"ISDEFINED(\\{name}) AS D{index}" for index, name in enumerate(names))
    with _tables.query(f"SELECT {columns} FROM $1", [tab]) as result:
        return records | {
            name: np.asarray(result.getcol(f"D{index}"), dtype=bool)
            for index, name in enumerate(names)
        }


def _cell_shape(tab: Any, name: str, nrows: int, table_id: str) -> tuple[int, ...]:
    """The common C-order cell shape, including defined zero-length cells.

    Reports the first row whose shape differs from row zero.
    """
    if tab.isscalarcol(name):
        return ()
    first = tab.getcell(name, 0)
    shape = tuple(first["shape"]) if isinstance(first, dict) else np.asarray(first).shape
    reference = None
    for start in range(0, nrows, _SHAPE_ROWS):
        count = min(_SHAPE_ROWS, nrows - start)
        shapes = tab.getcolshapestring(name, start, count)
        if len(shapes) == 1 and count > 1:
            break  # a FixedShape column reports its one shape, not one per row
        for offset, text in enumerate(shapes):
            if reference is None:
                reference = text
                continue
            if text != reference:
                raise NativePreservationRefusal(
                    "ragged-cell",
                    f"expected shape {reference}, got {text}",
                    table=table_id,
                    column=name,
                    row=start + offset,
                )
    return shape


def _chunk_rows(
    tag: str,
    shape: tuple[int, ...],
    nrows: int,
    block_rows: int | None,
    table_id: str,
    column: str,
) -> int:
    """Rows per payload chunk, bounded by the decoded-chunk ceilings."""
    if tag == _RECORD:
        return min(block_rows or _RECORD_ROWS, _RECORD_ROWS, nrows)
    cells = math.prod(shape)
    if tag == "string":
        if block_rows is None:
            rows = max(1, min(_AUTO_STRING_ROWS, _MAX_STRING_CHUNK_ELEMENTS // max(1, cells)))
        else:
            rows = block_rows
        rows = min(rows, nrows)
        if rows * cells > _MAX_STRING_CHUNK_ELEMENTS:
            raise NativePreservationRefusal(
                "chunk-size",
                f"{rows * cells} strings per chunk; limit is {_MAX_STRING_CHUNK_ELEMENTS}",
                table=table_id,
                column=column,
                row=0,
            )
        return rows
    row_bytes = cells * _NUMPY[tag].itemsize
    rows = max(1, _AUTO_CHUNK_BYTES // max(1, row_bytes)) if block_rows is None else block_rows
    rows = min(rows, nrows)
    if rows * row_bytes > _MAX_CHUNK_BYTES:
        raise NativePreservationRefusal(
            "chunk-size",
            f"decoded chunk is {rows * row_bytes} bytes; limit is {_MAX_CHUNK_BYTES}",
            table=table_id,
            column=column,
            row=0,
        )
    return rows


def _column_values(
    tab: Any, name: str, tag: str, shape: tuple[int, ...], start: int, count: int, table_id: str
) -> np.ndarray:
    """Rows ``[start, start + count)`` of a column in the payload's exact dtype."""
    if tag == _RECORD:
        return _record_values(tab, name, start, count, table_id)
    raw = tab.getcol(name, start, count)
    want = (count, *shape)
    if tag == "string":
        if isinstance(raw, dict):
            items, got = raw.get("array"), tuple(raw.get("shape", ()))
        else:
            items, got = raw, (len(raw),) if isinstance(raw, list) else None
        if got != want or not isinstance(items, list) or len(items) != math.prod(want):
            raise NativePreservationRefusal(
                "ragged-cell",
                f"expected shape {want}, got {got}",
                table=table_id,
                column=name,
                row=start,
            )
        cells = max(1, math.prod(shape))
        for index, item in enumerate(items):
            if not isinstance(item, str):
                raise NativePreservationRefusal(
                    "cell-string",
                    f"{type(item).__name__} in a string column",
                    table=table_id,
                    column=name,
                    row=start + index // cells,
                )
            try:
                item.encode("utf-8")
            except UnicodeEncodeError:
                raise NativePreservationRefusal(
                    "cell-string",
                    "string is not valid UTF-8",
                    table=table_id,
                    column=name,
                    row=start + index // cells,
                ) from None
        values = np.empty(len(items), dtype=object)
        values[:] = items
        return values.reshape(want)
    array = np.asarray(raw)
    if array.shape != want:
        raise NativePreservationRefusal(
            "ragged-cell",
            f"expected shape {want}, got {array.shape}",
            table=table_id,
            column=name,
            row=start,
        )
    expected = _NUMPY[tag]
    if tag == "uint8" and array.dtype == np.uint16:
        # python-casacore widens uchar to uint16; narrowing is lossless once
        # every value is known to fit.
        over = np.flatnonzero((array > 255).reshape(count, -1).any(axis=1))
        if over.size:
            raise NativePreservationRefusal(
                "cell-dtype",
                "uchar value above 255",
                table=table_id,
                column=name,
                row=start + int(over[0]),
            )
        return array.astype(np.uint8)
    if array.dtype != expected:
        raise NativePreservationRefusal(
            "cell-dtype",
            f"python-casacore returned {array.dtype} for {tag}",
            table=table_id,
            column=name,
            row=start,
        )
    return array


# --------------------------------------------------------------------------
# Record cells


def _payload_tag(tag: str) -> str:
    """Logical and Zarr type of a column's payload array."""
    return "string" if tag == _RECORD else tag


def _is_string_array(value: Any) -> bool:
    """Whether ``value`` is python-casacore's form of a string array of rank two or more."""
    return (
        isinstance(value, dict)
        and set(value) == {"shape", "array"}
        and isinstance(value["shape"], list)
        and 2 <= len(value["shape"]) <= _MAX_METADATA_RANK
        and all(type(extent) is int and extent >= 0 for extent in value["shape"])
        and isinstance(value["array"], list)
        and len(value["array"]) == math.prod(value["shape"])
    )


def _check_record(record: dict[str, Any], path: tuple[str, ...] = ()) -> None:
    """Refuse any record python-casacore would not write back as it read it.

    Capture applies this to the ``getcell`` value and planning to the decoded
    payload, so the two accept the same records.
    """

    def refuse(reason: str, field: tuple[str, ...], code: str = "record-value"):
        return NativePreservationRefusal(code, reason, field=field)

    def check_text(text: Any, what: str, field: tuple[str, ...], forbidden: str = "\0") -> None:
        if not isinstance(text, str):
            raise refuse(f"{what} is {type(text).__name__}, not a string", field)
        try:
            text.encode()
        except UnicodeEncodeError:
            raise refuse(f"{what} is not valid UTF-8", field) from None
        for character in forbidden:
            if character in text:
                raise refuse(f"{what} holds {character!r}, which cannot be preserved", field)

    if len(path) >= _MAX_RECORD_DEPTH:
        raise refuse(f"records nest deeper than {_MAX_RECORD_DEPTH}", path)
    if "shape" in record and "array" in record:
        raise refuse(
            "python-casacore cannot write a record with both 'shape' and 'array' fields", path
        )
    for name, item in record.items():
        field = (*path, name)
        # python-casacore truncates a name or string at NUL when writing.
        check_text(name, "field name", field)
        if isinstance(item, list) or _is_string_array(item):
            for element in item if isinstance(item, list) else item["array"]:
                # casacore prints array elements unescaped, one array per line.
                check_text(element, "string array element", field, "\0\n")
        elif isinstance(item, dict):
            _check_record(item, field)
        elif isinstance(item, str):
            check_text(item, "string", field)
        elif isinstance(item, np.ndarray):
            if item.shape == (0,) and item.dtype == np.dtype("U1"):
                continue
            known = item.dtype.isnative and item.dtype.name in _RECORD_TYPES.values()
            if not known or not item.ndim:
                raise refuse(f"unsupported array of {item.dtype}, rank {item.ndim}", field)
            if item.ndim > _MAX_METADATA_RANK or item.nbytes > _MAX_METADATA_BYTES:
                raise refuse("array exceeds metadata ceiling", field, "record-size")
        elif not isinstance(item, (bool, int, float, complex)) and not (
            isinstance(item, np.number) and item.dtype.name in _RECORD_TYPES.values()
        ):
            raise refuse(f"unsupported type {type(item).__name__}", field)


class _RecordText:
    """Cursor over casacore's printed form of record cells; never skips a byte."""

    def __init__(self, data: bytes):
        self.data, self.position = data, 0

    def refusal(self, field: tuple[str, ...]) -> NativePreservationRefusal:
        return NativePreservationRefusal(
            "record-type",
            "casacore's printed record does not match the cell, so its types are unknown",
            field=field,
        )

    def literal(self, expected: bytes, field: tuple[str, ...]) -> None:
        if not self.data.startswith(expected, self.position):
            raise self.refusal(field)
        self.position += len(expected)

    def match(self, pattern: re.Pattern[bytes], field: tuple[str, ...]) -> tuple[bytes, ...]:
        match = pattern.match(self.data, self.position)
        if match is None:
            raise self.refusal(field)
        self.position = match.end()
        return match.groups()


def _narrow(item: int | float | complex, kind: str) -> np.generic | None:
    """``item`` as casacore's ``kind``, or ``None`` if ``kind`` does not read back as ``item``."""
    dtype = _RECORD_TYPES.get(kind)
    if dtype is None:
        return None
    with np.errstate(all="ignore"):
        value = np.asarray(item).astype(dtype)[()]
    # ``item()`` widens exactly as python-casacore does on read.
    same = (
        type(value.item()) is type(item)
        and np.asarray(value.item()).tobytes() == np.asarray(item).tobytes()
    )
    return value if same else None


def _typed_record(
    record: dict[str, Any], text: _RecordText, indent: bytes = b"  ", path: tuple[str, ...] = ()
) -> dict[str, Any]:
    """``record`` with each numeric scalar as the numpy scalar of its stored type.

    ``record`` is a checked ``getcell`` value and ``text`` stands at its first
    field. Every value is compared with the text wherever that is exact.
    """
    typed: dict[str, Any] = {}
    for name, item in record.items():
        field = (*path, name)
        text.literal(indent + name.encode() + b": ", field)
        if isinstance(item, dict) and not _is_string_array(item):
            text.literal(b"{\n", field)
            typed[name] = _typed_record(item, text, indent + b"  ", field)
            text.literal(indent + b"}\n", field)
        elif isinstance(item, str):
            text.literal(b'String "' + item.encode() + b'"\n', field)
            typed[name] = item
        elif isinstance(item, (dict, list, np.ndarray)):
            kind, extents, margin = text.match(_RECORD_ARRAY, field)
            if isinstance(item, np.ndarray):
                shape, same = item.shape, _RECORD_TYPES.get(kind.decode()) == item.dtype.name
            else:
                shape = item["shape"] if isinstance(item, dict) else [len(item)]
                same = kind == b"String"
            # casacore prints its own axis order, the reverse of numpy's.
            printed = ", ".join(str(extent) for extent in reversed(shape)).encode()
            if not same or extents != printed or margin != indent + b"  ":
                raise text.refusal(field)
            typed[name] = item
        else:
            kind, printed = text.match(_RECORD_SCALAR, field)
            if kind.decode() not in _RECORD_TYPES:
                raise NativePreservationRefusal(
                    "record-type",
                    f"python-casacore cannot write a {kind.decode()} scalar back",
                    field=field,
                )
            value = _narrow(item, kind.decode())
            if value is None or (isinstance(item, int) and printed != str(int(item)).encode()):
                raise text.refusal(field)
            typed[name] = item if isinstance(item, bool) else value
    return typed


def _record_text(record: dict[str, Any]) -> str:
    """Canonical text of a typed record: fields in casacore's order, every scalar typed."""

    def encode(value: Any) -> Any:
        if isinstance(value, dict) and not _is_string_array(value):
            return {
                "$type": "dict",
                "items": [[name, encode(item)] for name, item in value.items()],
            }
        if isinstance(value, np.generic):
            return {
                "$type": "typed-scalar",
                "dtype": value.dtype.str,
                "base64": base64.b64encode(value.tobytes()).decode("ascii"),
            }
        if isinstance(value, list) and not value:
            # How an empty string vector reads; [] would be written as Int.
            value = np.empty(0, dtype="U1")
        return _encode(value)

    text = _json_bytes(encode(record)).decode("ascii")
    if len(text) > _MAX_RECORD_BYTES:
        raise NativePreservationRefusal(
            "record-size",
            f"canonical record is {len(text)} bytes; limit is {_MAX_RECORD_BYTES}",
            field=(),
        )
    return text


def _record_from_text(text: Any, table_id: str, column: str, row: int) -> dict[str, Any]:
    """The typed record of one payload string, refusing any text capture would not write."""

    def decode(value: Any) -> Any:
        kind = value["$type"]
        if kind == "dict":
            return {name: decode(item) for name, item in value["items"]}
        if kind == "typed-scalar":
            return _decode({**value, "$type": "array", "shape": [1]})[0]
        if kind in ("bool", "str", "list", "array", "text-array"):
            return _decode(value)
        raise ValueError(f"unexpected envelope {kind!r}")

    try:
        if not isinstance(text, str) or len(text) > _MAX_RECORD_BYTES:
            raise ValueError("not a string within the record ceiling")
        record = decode(json.loads(text, object_pairs_hook=_no_duplicates))
        if not isinstance(record, dict):
            raise ValueError("not a record")
        _check_record(record)
        if _record_text(record) != text:
            raise ValueError("not in canonical form")
    except Exception as exc:
        reason = exc.reason if isinstance(exc, NativePreservationRefusal) else exc
        raise NativePreservationRefusal(
            "payload-record",
            f"invalid record payload: {reason}",
            table=table_id,
            column=column,
            row=row,
            field=getattr(exc, "field", None),
        ) from exc
    return record


def _record_values(tab: Any, name: str, start: int, count: int, table_id: str) -> np.ndarray:
    """Canonical text of record cells ``[start, start + count)``, one string per row."""
    rows = range(start, start + count)
    with tempfile.TemporaryDirectory(prefix="msutils-record-") as scratch:
        cells = Path(scratch) / "cells"
        with _tables.closing_table(tab.selectrows(list(rows))) as selection:
            # Without a header file the header lines would precede the cells.
            selection.toascii(str(cells), headerfile=f"{cells}.header", columnnames=[name])
        text = _RecordText(cells.read_bytes())
    values = np.empty(count, dtype=object)
    for offset, row in enumerate(rows):
        try:
            try:
                cell = tab.getcell(name, row)
            except (RuntimeError, TypeError, ValueError) as exc:
                raise NativePreservationRefusal(
                    "record-read", f"python-casacore cannot read the record: {exc}", field=()
                ) from exc
            if not isinstance(cell, dict):
                raise NativePreservationRefusal(
                    "record-read", f"{type(cell).__name__} in a record column", field=()
                )
            _check_record(cell)
            text.literal(b"{", ())
            values[offset] = _record_text(_typed_record(cell, text))
            text.literal(b"}\n", ())
            if row == rows[-1] and text.position != len(text.data):
                raise text.refusal(())
        except NativePreservationRefusal as exc:
            raise NativePreservationRefusal(
                exc.code, exc.reason, table=table_id, column=name, row=row, field=exc.field
            ) from exc
    return values


def _record_difference(actual: Any, expected: Any, path: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Path of the first field at which two decoded canonical record texts differ."""
    if actual["$type"] != "dict" or expected["$type"] != "dict":
        return path
    for left, right in zip_longest(actual["items"], expected["items"]):
        if left == right:
            continue
        if left is None or right is None or left[0] != right[0]:
            return (*path, (right or left)[0])
        if {"shape", "array"} <= {name for name, _ in expected["items"]}:
            return path  # a string array, whose parts are not fields
        return _record_difference(left[1], right[1], (*path, right[0]))
    return path


# --------------------------------------------------------------------------
# Types of scalar keywords

_KEYWORDS_HEADING = b"Keywords of main table \n----------------------\n"
_SCALAR_NAMES = {dtype: kind for kind, dtype in _RECORD_TYPES.items()}


def _is_reference(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("Table: ")


def _scalar_types(typed: dict[str, Any]) -> dict[str, Any]:
    """casacore type of every numeric scalar in a typed record, nested as the record is."""
    types: dict[str, Any] = {}
    for name, item in typed.items():
        if isinstance(item, np.generic):
            types[name] = _SCALAR_NAMES[item.dtype.name]
        elif isinstance(item, dict) and (nested := _scalar_types(item)):
            types[name] = nested
    return types


def _with_types(record: dict[str, Any], types: Any) -> dict[str, Any]:
    """``record`` with each numeric scalar as the type ``types`` gives; the two must agree."""
    if not isinstance(types, dict) or set(types) - set(record):
        raise ValueError("types do not match the keywords")
    typed = {}
    for name, item in record.items():
        kind = types.get(name)
        if type(item) in (int, float, complex):
            value = _narrow(item, kind) if isinstance(kind, str) else None
            if value is None:
                raise ValueError(f"{name!r} cannot be {kind!r}")
            typed[name] = value
        elif isinstance(item, dict) and not _is_string_array(item):
            typed[name] = _with_types(item, types.get(name, {}))
        elif name in types:
            raise ValueError(f"{name!r} is not a numeric scalar")
        else:
            typed[name] = item
    return typed


def _has_numbers(record: dict[str, Any]) -> bool:
    return any(
        _has_numbers(item) if isinstance(item, dict) else type(item) in (int, float, complex)
        for item in record.values()
        if not _is_string_array(item)
    )


def _keyword_types(tab: Any, table_id: str) -> dict[str, Any]:
    """casacore types of the numeric scalar keywords of a table and its columns.

    python-casacore reads them as ``int``, ``float`` or ``complex``, whose
    default on writing is the widest type. ``SHOW TABLE`` prints the stored
    one. References are not keywords here.
    """
    keywords = tab.getkeywords()
    columns = {name: tab.getcolkeywords(name) for name in tab.colnames()}
    columns = {name: record for name, record in columns.items() if record}
    if not _has_numbers(keywords) and not any(map(_has_numbers, columns.values())):
        return {"table": {}, "columns": {}}

    def parse(text: _RecordText) -> dict[str, Any]:
        types: dict[str, Any] = {"table": {}, "columns": {}}
        if keywords:
            text.literal(b"  Table Keywords\n", ())
        ordinary = {}
        for name, value in keywords.items():
            if _is_reference(value):
                text.literal(f"    {name}: Table ".encode(), (name,))
                text.match(_REST_OF_LINE, (name,))
            else:
                ordinary |= _typed_record({name: value}, text, b"    ")
        types["table"] = _scalar_types(ordinary)
        if keywords:
            text.literal(b"\n", ())
        for column, record in columns.items():
            text.literal(f"  Column {column}\n".encode(), (column,))
            try:
                found = _scalar_types(_typed_record(record, text, b"    "))
            except NativePreservationRefusal as exc:
                raise NativePreservationRefusal(
                    exc.code, exc.reason, column=column, field=exc.field
                ) from exc
            if found:
                types["columns"][column] = found
            text.literal(b"\n", (column,))
        if text.position != len(text.data):
            raise text.refusal(())
        return types

    shown = "\n".join(taql("SHOW TABLE $1 key", tables=[tab])).encode()
    # The table's own type and readme are printed first and may hold anything,
    # so a heading counts only if all that follows it is exactly the keywords.
    parsed, refusals = [], []
    start = shown.find(_KEYWORDS_HEADING)
    while start >= 0:
        text = _RecordText(shown)
        text.position = start + len(_KEYWORDS_HEADING)
        try:
            parsed.append(parse(text))
        except NativePreservationRefusal as exc:
            refusals.append((text.position, exc))
        start = shown.find(_KEYWORDS_HEADING, start + 1)
    if len(parsed) == 1:
        return parsed[0]
    exc = max(refusals, key=lambda item: item[0])[1] if refusals else None
    where = f" at {'/'.join(map(repr, exc.field))}" if exc is not None and exc.field else ""
    raise NativePreservationRefusal(
        "keyword-type",
        "the types of the numeric scalar keywords cannot be read or restored"
        + (f"{where}: {exc.reason}" if exc is not None else ""),
        table=table_id,
        column=exc.column if exc is not None else None,
    ) from exc


def _typed_keywords(
    item: dict[str, Any], desc: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Table keywords and each column's keywords, with the types the bundle records.

    A schema v2 bundle records none, and its scalars are returned as read.
    """
    table_keywords = {name: _decode(value) for name, value in item["keywords"].items()}
    columns = {
        col["name"]: keywords
        for col in item["columns"]
        if (keywords := desc[col["name"]].get("keywords"))
    }
    if "keyword_types" not in item:
        return table_keywords, columns
    column = None
    try:
        types = item["keyword_types"]
        if not isinstance(types, dict) or set(types) != {"table", "columns"}:
            raise ValueError("invalid fields")
        table_keywords = _with_types(table_keywords, types["table"])
        if not isinstance(types["columns"], dict) or set(types["columns"]) - set(columns):
            raise ValueError("types do not match the columns")
        for column, keywords in columns.items():
            columns[column] = _with_types(keywords, types["columns"].get(column, {}))
    except (TypeError, ValueError, AttributeError) as exc:
        raise NativePreservationRefusal(
            "bundle-keyword-types", str(exc), table=item["id"], column=column
        ) from exc
    return table_keywords, columns


def _untyped_keywords(item: dict[str, Any]) -> list[str]:
    """Numeric scalar keywords whose type the bundle does not record (schema v2)."""
    if "keyword_types" in item:
        return []
    keywords, columns = _typed_keywords(item, _decode(item["descriptor"]))
    return [
        "/".join((*where, name))
        for where, record in [
            ((item["id"],), keywords),
            *(((item["id"], column), record) for column, record in columns.items()),
        ]
        for name, value in record.items()
        if _has_numbers({name: value})
    ]


SemanticFilters = Literal["packbits", "delta", "packbits-delta"]


def _semantic_filters(mode: SemanticFilters | None, dtype):
    """Choose one lossless array filter without changing its native dtype."""
    if dtype.kind == "b" and mode in ("packbits", "packbits-delta"):
        from zarr.codecs import PackBits

        return [PackBits()]
    if dtype.kind in "iu" and mode in ("delta", "packbits-delta"):
        from zarr.codecs import Delta

        return [Delta(dtype=dtype.name)]
    return []


class _PayloadSink:
    """Writes ``native.zarr`` with explicit, version-independent metadata."""

    def __init__(self, root: Path, semantic_filters: SemanticFilters | None = None):
        import zarr
        from zarr.storage import LocalStore

        self.semantic_filters = semantic_filters
        self._zarr = zarr
        self._store = LocalStore(str(root))
        zarr.create_group(store=self._store, zarr_format=3, attributes={})

    def table(self, table_id: str) -> None:
        self._zarr.create_group(store=self._store, path=table_id, zarr_format=3, attributes={})

    def column(self, table_id: str, name: str, tag: str, shape: tuple[int, ...], rows: int):
        from zarr.codecs import BytesCodec, VLenUTF8Codec, ZstdCodec

        filters = _semantic_filters(self.semantic_filters, np.dtype(tag)) if tag != "string" else []
        endian = (
            ("little" if np.little_endian else "big") if filters and tag != "bool" else "little"
        )
        # write_empty_chunks: with zarr's default, a chunk "equal" to the fill
        # value is not written, and that equality is not bitwise for complex
        # signed zeros or NaN payloads -- the values would silently change.
        return self._zarr.create_array(
            store=self._store,
            name=f"{table_id}/{name}",
            shape=shape,
            dtype=str if tag == "string" else tag,
            chunks=(rows, *(max(1, extent) for extent in shape[1:])),
            serializer=VLenUTF8Codec() if tag == "string" else BytesCodec(endian=endian),
            filters=filters,
            compressors=[ZstdCodec(level=3, checksum=True)],
            config={
                "write_empty_chunks": True,
                **({"order": "C"} if self.semantic_filters is not None else {}),
            },
            zarr_format=3,
            attributes={},
        )


def _capture_table(
    tab: Any,
    path: Path,
    table_id: str,
    source: Path,
    sink: _PayloadSink | None,
    block_rows: int | None,
    pool: _Pool,
) -> dict[str, Any]:
    # Borrow the already user-locked handle; the caller's ExitStack owns unlock/close.
    with nullcontext(tab) as tab:
        meta = _table_metadata(tab, path, table_id, source)
        names, types, nrows = meta.pop("names"), meta.pop("types"), meta["rows"]
        components = [
            f"table/{table_id}/descriptor",
            f"table/{table_id}/info",
            f"table/{table_id}/managers",
            f"table/{table_id}/rows",
        ]
        components.extend(f"table/{table_id}/keyword/{name}" for name in meta["keywords"])
        components.extend(f"table/{table_id}/reference/{name}" for name in meta["references"])
        components.extend(f"table/{table_id}/column/{name}" for name in names)
        if sink is not None:
            # The native ID does not cover these, so identity alone skips them.
            meta["keyword_types"] = _keyword_types(tab, table_id)
            sink.table(table_id)
        defined = _definedness(tab, types)
        columns = []
        for name in names:
            tag, present = types[name], defined[name]
            if nrows and present.any() and not present.all():
                raise NativePreservationRefusal(
                    "mixed-definedness",
                    "mixed defined and undefined cells",
                    table=table_id,
                    column=name,
                    row=int(np.argmin(present)),
                )
            if not (nrows and present.all()):
                columns.append(
                    {"name": name, "defined": False, "shape": None, "dtype": tag, "digest": None}
                )
                continue
            shape = _cell_shape(tab, name, nrows, table_id)
            if sink is None:
                # Identity only: the chunk ceilings bound what the payload
                # stores, not what an MS may contain, so they do not apply.
                rows = _batch_rows([{"dtype": tag, "shape": list(shape)}], nrows)
            else:
                rows = _chunk_rows(tag, shape, nrows, block_rows, table_id, name)
            full = (nrows, *shape)
            stored = _payload_tag(tag)
            hasher = _ArrayHasher(stored, full, pool=pool)
            array = sink.column(table_id, name, stored, full, rows) if sink is not None else None
            for start in range(0, nrows, rows):
                count = min(rows, nrows - start)
                values = _column_values(tab, name, tag, shape, start, count, table_id)
                if array is not None and stored == "string":
                    size = sum(len(item.encode("utf-8")) for item in values.reshape(-1))
                    if size > _MAX_CHUNK_BYTES:
                        raise NativePreservationRefusal(
                            "chunk-size",
                            f"string chunk is {size} bytes; limit is {_MAX_CHUNK_BYTES}",
                            table=table_id,
                            column=name,
                            row=start,
                        )
                hasher.update(values)
                if array is not None:
                    array[start : start + count] = (
                        np.ascontiguousarray(values)
                        if sink.semantic_filters is not None
                        else values
                    )
            columns.append(
                {
                    "name": name,
                    "defined": True,
                    "shape": list(shape),
                    "dtype": tag,
                    "digest": hasher.hexdigest(),
                }
            )
        return {**meta, "columns": columns, "components": sorted(components)}


def _read_native(
    handles: dict[str, Any],
    paths: dict[str, Path],
    source: Path,
    sink: _PayloadSink | None,
    block_rows: int | None,
) -> list[dict[str, Any]]:
    """Table records for the closure, MAIN first, streaming cells to ``sink``."""
    with _pool() as pool:
        tables = [
            _capture_table(handles[table_id], path, table_id, source, sink, block_rows, pool)
            for table_id, path in sorted(
                paths.items(), key=lambda item: (item[0] != "MAIN", item[0])
            )
        ]
    for item in tables:
        if any(target not in paths for target in item["references"].values()):
            raise NativePreservationRefusal(
                "reference-target", "reference outside root closure", table=item["id"]
            )
    return tables


def _require_array(digests: TreeDigests) -> None:
    if not digests.arrays:
        raise NativePreservationRefusal("zarr-empty", "Zarr hierarchy contains no arrays")


def _check_payload_structure(tree: _Group, tables: list[dict[str, Any]]) -> None:
    """The payload holds exactly one group per table and one array per defined column."""

    def refuse(reason: str, table_id: str | None = None, column: str | None = None):
        return NativePreservationRefusal("payload-structure", reason, table=table_id, column=column)

    if tree.attributes:
        raise refuse("payload root carries attributes")
    if set(tree.children) != {item["id"] for item in tables}:
        raise refuse(
            f"groups {sorted(tree.children)} differ from tables {[t['id'] for t in tables]}"
        )
    for item in tables:
        group = tree.children[item["id"]]
        if not isinstance(group, _Group) or group.attributes:
            raise refuse("table node must be a group without attributes", item["id"])
        columns = {col["name"]: col for col in item["columns"] if col["defined"]}
        if set(group.children) != set(columns):
            raise refuse(
                f"arrays {sorted(group.children)} differ from defined columns {sorted(columns)}",
                item["id"],
            )
        for name, col in columns.items():
            node = group.children[name]
            if not isinstance(node, _Array):
                raise refuse("column node must be an array", item["id"], name)
            tag = _payload_tag(col["dtype"])
            if node.tag != tag or list(node.shape) != [item["rows"], *col["shape"]]:
                raise refuse(
                    f"array is {node.tag}{list(node.shape)}, manifest has "
                    f"{tag}{[item['rows'], *col['shape']]}",
                    item["id"],
                    name,
                )
            if node.attributes or node.dims is not None:
                raise refuse("array carries attributes or dimension names", item["id"], name)


def _created_by() -> dict[str, str]:
    from importlib.metadata import version

    import zarr

    from ._package import __version__

    return {
        "msutils": __version__,
        "numpy": np.__version__,
        "python-casacore": version("python-casacore"),
        "zarr": zarr.__version__,
    }


def native_logical_id(ms: str | os.PathLike) -> str:
    """Native logical ID of a live MSv2 under the exact-native profile.

    The ID is :func:`msutils.logical_id`'s algorithm applied to the
    selected ``msutils-native-model/v1``, ``/v2`` or ``/v3`` virtual tree of
    the MS: one group per table in MAIN's referenced closure, whose attributes are
    the canonical native metadata (rows, descriptor, info, storage managers,
    keywords, references and column records), and one array per defined
    column. V1 is retained for previously supported content and excludes
    only Standard ``IndexLength`` from manager comparison. Newly supported
    first-axis-empty keywords, defined zero-length cells and tiled managers
    select v2, which retains declared manager settings but excludes
    regenerated physical tile/index details and manager sequence numbers.
    A record column selects v3, which is v2 plus the typed contents of every
    record: field names and order, scalar types, array dtypes and shapes, and
    exact values. The ID equals the ``native_logical_id`` a preservation
    bundle captured from this MS records, and that of an MS faithfully
    restored from such a bundle.

    Needs only the base install. Content outside the exact-native profile is
    refused exactly as :func:`~msutils.capture_native_preservation` refuses
    it, with :class:`~msutils.NativePreservationRefusal`.

    Cost: read locks are held on the closure while its complete file content
    is hashed twice (before and after, to detect concurrent writers) and
    every defined cell is read once. A record column also writes casacore's
    printed form of up to 32 rows at a time to a private temporary file.
    """
    source = Path(ms).resolve(strict=True)
    if not source.is_dir():
        raise NativePreservationRefusal("source-ms", "expected an MSv2 directory")
    paths = _closure(source)
    with _read_locked(paths) as handles:
        predecessor = _source_state(source)
        tables = _read_native(handles, paths, source, None, None)
        if _source_state(source) != predecessor:
            raise NativePreservationRefusal("source-changed", "source MS changed during read")
    return _native_tree_id(tables, _version_for_tables(tables)[1])


def capture_native_preservation(
    source_ms: str | os.PathLike,
    msv4: str | os.PathLike,
    bundle: str | os.PathLike,
    *,
    block_rows: int | None = None,
    semantic_filters: SemanticFilters | None = None,
) -> Path:
    """Capture a complete fixed-shape native bundle, bound to an MSv4 logical ID.

    The bundle is a new directory; neither source is changed.  A refusal
    leaves no bundle.  Every supported native component has one preservation
    entry, including empty subtables and all-undefined columns.  Files that no
    table references are not preserved; the manifest and a warning name them.
    """
    if semantic_filters is not None and (
        not isinstance(semantic_filters, str)
        or semantic_filters not in ("packbits", "delta", "packbits-delta")
    ):
        raise ValueError("semantic_filters must be None, packbits, delta, or packbits-delta")
    if block_rows is not None and (
        isinstance(block_rows, bool) or not isinstance(block_rows, int) or block_rows < 1
    ):
        raise ValueError("block_rows must be None or a positive integer")
    source, zarr, destination = (
        Path(source_ms).resolve(strict=True),
        Path(msv4).resolve(strict=True),
        Path(bundle),
    )
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not source.is_dir():
        raise NativePreservationRefusal("source-ms", "expected an MSv2 directory")
    if source in (zarr, destination) or zarr == destination:
        raise ValueError("source, Zarr and bundle must be separate")
    _refuse_contained_bundle(source, zarr, destination, source_ms, msv4)
    msv4_digests = _logical_or_refuse(zarr, "msv4")
    _require_array(msv4_digests)
    paths = _closure(source)
    with _read_locked(paths) as handles:
        predecessor = _source_state(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
        try:
            sink = _PayloadSink(stage / _PAYLOAD, semantic_filters)
            tables = _read_native(handles, paths, source, sink, block_rows)
            if _source_state(source) != predecessor:
                raise NativePreservationRefusal(
                    "source-changed", "source MS changed during capture"
                )
            components = [component for item in tables for component in item["components"]]
            if len(components) != len(set(components)):
                raise NativePreservationRefusal(
                    "duplicate-component", "native component appears twice"
                )
            # Read the staged payload back through the same policy and hasher
            # plan uses: a write that zarr silently altered must not publish.
            readback = _logical_or_refuse(
                stage / _PAYLOAD,
                "payload",
                check=lambda tree: _check_payload_structure(tree, tables),
            )
            for item in tables:
                for col in item["columns"]:
                    if (
                        col["defined"]
                        and readback.arrays.get(f"{item['id']}/{col['name']}") != col["digest"]
                    ):
                        raise NativePreservationRefusal(
                            "payload-readback",
                            "stored payload differs from the values read from casacore",
                            table=item["id"],
                            column=col["name"],
                        )
            profile, model = _version_for_tables(tables)
            manifest = {
                "schema": SCHEMA,
                "profile": profile,
                "hash": LOGICAL_HASH,
                "native_model": model,
                "msv4": {"logical_id": msv4_digests.root_id},
                "payload": {"path": _PAYLOAD, "zarr_format": 3, "logical_id": readback.root_id},
                "native_logical_id": _native_tree_id(tables, model),
                "tables": tables,
                "coverage": [
                    {"component": component, "source": "preserved-native"}
                    for component in sorted(components)
                ],
                "created_by": _created_by(),
                "not_preserved": _not_preserved(predecessor, paths),
            }
            manifest_bytes = _json_bytes(manifest) + b"\n"
            if len(manifest_bytes) > _MAX_MANIFEST_BYTES:
                raise NativePreservationRefusal(
                    "metadata-size", "manifest exceeds metadata ceiling"
                )
            (stage / "manifest.json").write_bytes(manifest_bytes)
            _publish_new(stage, destination)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
    _warn_not_preserved(
        manifest["not_preserved"],
        "%s holds files that none of its tables reference (%.1f MB). They are not in the bundle, "
        "and a restored MS will lack them: %s",
        source,
    )
    return destination


# --------------------------------------------------------------------------
# Planning


@dataclass(frozen=True)
class ReconstructionPlan:
    """Validated, backend-neutral reconstruction inputs."""

    bundle: Path
    #: ``bundle / "native.zarr"``, validated and hashed.
    payload: Path
    tables: tuple[dict[str, Any], ...]
    msv4_logical_id: str
    payload_logical_id: str
    native_logical_id: str
    #: ``(table, column) -> hex`` array digests recomputed from the payload.
    column_digests: Mapping[tuple[str, str], str]
    profile: str = PROFILE
    native_model: str = NATIVE_MODEL
    #: Source files the bundle does not hold; empty for schema v2, which did not record them.
    not_preserved: tuple[dict[str, Any], ...] = ()


def plan_reconstruction(msv4: str | os.PathLike, bundle: str | os.PathLike) -> ReconstructionPlan:
    """Validate every bundle component and recompute every logical ID before writing."""
    try:
        return _plan_reconstruction(msv4, bundle)
    except (NativePreservationRefusal, ImportError):
        raise
    except Exception as exc:
        raise NativePreservationRefusal(
            "bundle-invalid", f"malformed or unreadable bundle: {exc}"
        ) from exc


def verify_native_preservation(
    msv4: str | os.PathLike, bundle: str | os.PathLike
) -> NativePreservationIds:
    """Verify a bundle against its MSv4 tree and return the IDs it binds.

    Performs every check reconstruction planning performs, in its order --
    bundle version and structure, the MSv4 tree's logical ID, the payload's
    reading policy and structure, every payload column digest, the recomputed
    payload and native logical IDs, and every payload record -- without
    writing anything. Refusals are :class:`NativePreservationRefusal`. A
    string payload chunk's decoded size cannot be bounded in advance, so an
    untrusted bundle can exhaust memory rather than refuse. Cost: one full
    read of the payload, a second of its record columns, and one of the MSv4
    tree.
    """
    plan = plan_reconstruction(msv4, bundle)
    return NativePreservationIds(
        msv4_logical_id=plan.msv4_logical_id,
        payload_logical_id=plan.payload_logical_id,
        native_logical_id=plan.native_logical_id,
        profile=plan.profile,
        native_model=plan.native_model,
    )


def _v1_refusal() -> NativePreservationRefusal:
    return NativePreservationRefusal(
        "bundle-version",
        f"bundle is {_SCHEMA_V1} (per-block .npy payload bound by Zarr file bytes), which "
        "this msutils no longer reads; recapture it from the source MS with "
        f"capture_native_preservation() to produce a {SCHEMA.rsplit('/', 1)[1]} bundle. "
        "v1 was never part of a release.",
    )


def _check_manifest_header(manifest: dict[str, Any], root: Path) -> None:
    if manifest.get("schema") == _SCHEMA_V1 or os.path.lexists(root / "cells"):
        raise _v1_refusal()
    for key, wanted in (("schema", (SCHEMA, _SCHEMA_V2)), ("hash", (LOGICAL_HASH,))):
        if manifest.get(key) not in wanted:
            raise NativePreservationRefusal(
                "bundle-version",
                f"unsupported {key} {manifest.get(key)!r}; expected {' or '.join(wanted)}",
            )
    if (manifest.get("profile"), manifest.get("native_model")) not in (
        (PROFILE, NATIVE_MODEL),
        (PROFILE_V2, NATIVE_MODEL_V2),
        (PROFILE_V3, NATIVE_MODEL_V3),
    ):
        raise NativePreservationRefusal("bundle-version", "unsupported profile/native model pair")
    entries = sorted(os.listdir(root))
    if (
        entries != ["manifest.json", _PAYLOAD]
        or (root / _PAYLOAD).is_symlink()
        or not (root / _PAYLOAD).is_dir()
    ):
        raise NativePreservationRefusal(
            "bundle-extra-entry",
            f"bundle must hold exactly manifest.json and a {_PAYLOAD} directory, found {entries}",
        )
    keys = _MANIFEST_KEYS if manifest["schema"] == SCHEMA else _MANIFEST_KEYS - {"not_preserved"}
    if set(manifest) != keys:
        raise NativePreservationRefusal(
            "bundle-manifest", f"manifest keys differ: {sorted(set(manifest) ^ keys)}"
        )
    entries = manifest.get("not_preserved", [])
    if not isinstance(entries, list) or any(
        not isinstance(entry, dict)
        or set(entry) != {"path", "files", "bytes"}
        or not isinstance(entry["path"], str)
        or any(type(entry[key]) is not int or entry[key] < 0 for key in ("files", "bytes"))
        for entry in entries
    ):
        raise NativePreservationRefusal("bundle-manifest", "invalid not_preserved record")
    ids = (
        manifest["msv4"].get("logical_id") if isinstance(manifest["msv4"], dict) else None,
        manifest["payload"].get("logical_id") if isinstance(manifest["payload"], dict) else None,
        manifest["native_logical_id"],
    )
    if (
        not isinstance(manifest["msv4"], dict)
        or set(manifest["msv4"]) != {"logical_id"}
        or not isinstance(manifest["payload"], dict)
        or set(manifest["payload"]) != {"path", "zarr_format", "logical_id"}
        or manifest["payload"]["path"] != _PAYLOAD
        or type(manifest["payload"]["zarr_format"]) is not int
        or manifest["payload"]["zarr_format"] != 3
        or any(not isinstance(value, str) or not _ID.fullmatch(value) for value in ids)
    ):
        raise NativePreservationRefusal("bundle-manifest", "invalid logical ID binding")
    created_by = manifest["created_by"]
    if (
        not isinstance(created_by, dict)
        or len(created_by) > 16
        or any(
            not isinstance(key, str)
            or not isinstance(value, str)
            or len(key) > 64
            or len(value) > 64
            for key, value in created_by.items()
        )
    ):
        raise NativePreservationRefusal("bundle-manifest", "invalid created_by record")


def _check_columns(item: dict[str, Any], desc: dict[str, Any], profile: str) -> None:
    rows = item["rows"]
    for col in item["columns"]:
        if (
            set(col) != _COLUMN_KEYS
            or not isinstance(col.get("defined"), bool)
            or not (col.get("shape") is None or isinstance(col["shape"], list))
        ):
            raise NativePreservationRefusal(
                "bundle-column", "invalid column fields", table=item["id"], column=col["name"]
            )
        # casacore has no array-of-records column.
        smallest = 1 if profile == PROFILE else 0
        if col["shape"] is not None and (
            any(type(size) is not int or size < smallest for size in col["shape"])
            or (col["dtype"] == _RECORD and col["shape"])
        ):
            raise NativePreservationRefusal(
                "bundle-column",
                "invalid or zero-length cell shape",
                table=item["id"],
                column=col["name"],
            )
        if (col["defined"] and (rows == 0 or col["shape"] is None)) or (
            not col["defined"] and col["shape"] is not None
        ):
            raise NativePreservationRefusal(
                "bundle-column",
                "definedness and shape disagree",
                table=item["id"],
                column=col["name"],
            )
        column_desc = desc.get(col["name"])
        value_type = column_desc.get("valueType") if isinstance(column_desc, dict) else None
        tags = {**_VALUE_TYPES, _RECORD: _RECORD}
        if not isinstance(value_type, str) or tags.get(value_type) != col["dtype"]:
            raise NativePreservationRefusal(
                "bundle-column",
                f"dtype {col['dtype']!r} does not match valueType {value_type!r}",
                table=item["id"],
                column=col["name"],
            )
        digest = col["digest"]
        if (
            not (isinstance(digest, str) and _SHA256.fullmatch(digest))
            if col["defined"]
            else digest is not None
        ):
            raise NativePreservationRefusal(
                "bundle-column",
                "a defined column needs a digest and an undefined one none",
                table=item["id"],
                column=col["name"],
            )


def _plan_reconstruction(msv4: str | os.PathLike, bundle: str | os.PathLike) -> ReconstructionPlan:
    raw_root = Path(bundle).absolute()
    if raw_root.is_symlink():
        raise NativePreservationRefusal("bundle-symlink", "bundle root is a symlink")
    root = raw_root.resolve(strict=True)
    manifest_path = root / "manifest.json"
    if (
        manifest_path.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.stat().st_size > _MAX_MANIFEST_BYTES
    ):
        raise NativePreservationRefusal("bundle-manifest", "manifest missing, linked or oversized")
    # The same duplicate-key refusal logical.py applies to zarr.json; the
    # ValueError surfaces as bundle-invalid through plan_reconstruction.
    manifest = json.loads(manifest_path.read_bytes(), object_pairs_hook=_no_duplicates)
    if not isinstance(manifest, dict):
        raise NativePreservationRefusal("bundle-manifest", "manifest must be an object")
    _check_manifest_header(manifest, root)
    tables = manifest.get("tables")
    if (
        not isinstance(tables, list)
        or not tables
        or not isinstance(tables[0], dict)
        or tables[0].get("id") != "MAIN"
    ):
        raise NativePreservationRefusal("bundle-tables", "missing MAIN table")
    if any(not isinstance(item, dict) for item in tables):
        raise NativePreservationRefusal("bundle-tables", "table records must be objects")
    names = [item.get("id") for item in tables]
    if len(names) != len(set(names)) or any(
        not isinstance(name, str) or not _IDENTIFIER.fullmatch(name) for name in names
    ):
        raise NativePreservationRefusal("bundle-tables", "invalid table ids")
    expected = []
    table_keys = _TABLE_KEYS if manifest["schema"] == SCHEMA else _TABLE_KEYS - {"keyword_types"}
    for item in tables:
        table_id = item["id"]
        if set(item) != table_keys:
            raise NativePreservationRefusal(
                "bundle-table",
                f"table record keys differ: {sorted(set(item) ^ table_keys)}",
                table=table_id,
            )
        if (
            not isinstance(item.get("keywords"), dict)
            or not isinstance(item.get("references"), dict)
            or not isinstance(item.get("columns"), list)
            or not isinstance(item.get("components"), list)
        ):
            raise NativePreservationRefusal("bundle-table", "invalid table fields", table=table_id)
        if any(
            not isinstance(name, str) or not _IDENTIFIER.fullmatch(name)
            for name in (*item["keywords"], *item["references"])
        ):
            raise NativePreservationRefusal(
                "bundle-table", "invalid keyword or reference name", table=table_id
            )
        if any(
            not isinstance(col, dict)
            or not isinstance(col.get("name"), str)
            or not _IDENTIFIER.fullmatch(col["name"])
            for col in item["columns"]
        ):
            raise NativePreservationRefusal(
                "bundle-column", "invalid column record", table=table_id
            )
        derived = [
            f"table/{table_id}/{part}" for part in ("descriptor", "info", "managers", "rows")
        ]
        derived.extend(f"table/{table_id}/keyword/{name}" for name in item["keywords"])
        derived.extend(f"table/{table_id}/reference/{name}" for name in item["references"])
        derived.extend(f"table/{table_id}/column/{col['name']}" for col in item["columns"])
        if sorted(derived) != sorted(item.get("components", [])):
            raise NativePreservationRefusal(
                "coverage", "table component list is incomplete", table=table_id
            )
        expected.extend(derived)
    coverage = manifest.get("coverage")
    if not isinstance(coverage, list) or any(
        not isinstance(item, dict)
        or item.get("source") != "preserved-native"
        or not isinstance(item.get("component"), str)
        for item in coverage
    ):
        raise NativePreservationRefusal("coverage", "invalid coverage rows")
    covered = [item["component"] for item in coverage]
    if (
        len(expected) != len(set(expected))
        or sorted(expected) != sorted(covered)
        or len(covered) != len(set(covered))
    ):
        raise NativePreservationRefusal(
            "coverage", "missing, duplicate or unsupported native component"
        )
    for item in tables:
        rows = item["rows"]
        if type(rows) is not int or rows < 0:
            raise NativePreservationRefusal("row-count", "invalid row count", table=item["id"])
        if any(
            not isinstance(target, str) or target not in names
            for target in item["references"].values()
        ):
            raise NativePreservationRefusal("reference-target", "missing table", table=item["id"])
        desc = _decode(item["descriptor"])
        managers = _decode(item["managers"])
        if (
            not isinstance(desc, dict)
            or not isinstance(managers, dict)
            or any(
                not isinstance(manager, dict) or manager.get("TYPE") not in _MANAGER_TYPES
                for manager in managers.values()
            )
        ):
            raise NativePreservationRefusal(
                "table-schema", "invalid descriptor or manager", table=item["id"]
            )
        info = _decode(item["info"])
        if not isinstance(info, dict):
            raise NativePreservationRefusal(
                "table-info", "table info must be a dictionary", table=item["id"]
            )
        column_names = [col["name"] for col in item["columns"]]
        if len(column_names) != len(set(column_names)) or set(desc) - {
            "_define_hypercolumn_"
        } != set(column_names):
            raise NativePreservationRefusal(
                "column-coverage", "descriptor/column mismatch", table=item["id"]
            )
        # The descriptor lists columns in colnames() order, and verification
        # requires the target to match the records' order; refuse a reordered
        # manifest here rather than after the target has been written.
        if [name for name in desc if name != "_define_hypercolumn_"] != column_names:
            raise NativePreservationRefusal(
                "column-coverage",
                "column records are not in descriptor (colnames) order",
                table=item["id"],
            )
        _check_columns(item, desc, manifest["profile"])
        _typed_keywords(item, desc)
    if _version_for_tables(tables) != (manifest["profile"], manifest["native_model"]):
        raise NativePreservationRefusal("bundle-version", "profile does not match native content")
    # The MSv4 tree is the caller's input and the likeliest thing to have
    # changed since capture; refuse on it before paying for the payload read.
    msv4_digests = _logical_or_refuse(Path(msv4).resolve(strict=True), "msv4")
    _require_array(msv4_digests)
    if msv4_digests.root_id != manifest["msv4"]["logical_id"]:
        raise NativePreservationRefusal("zarr-changed", "MSv4 logical content differs from capture")
    payload = root / _PAYLOAD
    stored = _logical_or_refuse(
        payload, "payload", check=lambda tree: _check_payload_structure(tree, tables)
    )
    digests = {}
    for item in tables:
        for col in item["columns"]:
            if not col["defined"]:
                continue
            digest = stored.arrays[f"{item['id']}/{col['name']}"]
            if digest != col["digest"]:
                raise NativePreservationRefusal(
                    "payload-changed",
                    "payload values differ from the captured digest",
                    table=item["id"],
                    column=col["name"],
                )
            digests[(item["id"], col["name"])] = digest
    if stored.root_id != manifest["payload"]["logical_id"]:
        raise NativePreservationRefusal("bundle-integrity", "payload logical ID differs")
    native_id = _native_tree_id(tables, manifest["native_model"])
    if native_id != manifest["native_logical_id"]:
        raise NativePreservationRefusal("bundle-integrity", "native logical ID differs")
    # The writer must be able to restore every record; find out before it writes.
    zarr, store = _open_payload(payload)
    for item in tables:
        for col in item["columns"]:
            if col["defined"] and col["dtype"] == _RECORD:
                for _ in _payload_records(zarr, store, item, col):
                    pass
    return ReconstructionPlan(
        bundle=root,
        payload=payload,
        tables=tuple(tables),
        msv4_logical_id=msv4_digests.root_id,
        payload_logical_id=stored.root_id,
        native_logical_id=native_id,
        profile=manifest["profile"],
        native_model=manifest["native_model"],
        column_digests=MappingProxyType(digests),
        not_preserved=tuple(manifest.get("not_preserved", ())),
    )


# --------------------------------------------------------------------------
# Writing and verification


def _row_bytes(col: dict[str, Any]) -> int:
    if col["dtype"] == _RECORD:
        return max(1, _READ_BYTES // _RECORD_ROWS)
    itemsize = _STRING_ITEM_BYTES if col["dtype"] == "string" else _NUMPY[col["dtype"]].itemsize
    return max(1, itemsize * math.prod(col["shape"]))


def _batch_rows(columns: list[dict[str, Any]], rows: int) -> int:
    """Rows per write, verify or identity-read batch, keeping one batch bounded."""
    return max(1, min(rows, 65536, _READ_BYTES // sum(_row_bytes(col) for col in columns)))


def _open_payload(payload: Path) -> tuple[Any, Any]:
    import zarr
    from zarr.storage import LocalStore

    return zarr, LocalStore(str(payload), read_only=True)


def _payload_rows(zarr: Any, store: Any, table_id: str, col: dict[str, Any]):
    array = zarr.open_array(store=store, path=f"{table_id}/{col['name']}", mode="r", zarr_format=3)

    def read(start: int, stop: int) -> np.ndarray:
        values = np.asarray(array[start:stop])
        # arcae accepts object strings; zarr returns numpy's vlen StringDType.
        return values.astype(object) if _payload_tag(col["dtype"]) == "string" else values

    return read


def _payload_records(
    zarr: Any, store: Any, item: dict[str, Any], col: dict[str, Any]
) -> Iterator[tuple[int, dict[str, Any]]]:
    """``(row, typed record)`` for every row of a record column."""
    read = _payload_rows(zarr, store, item["id"], col)
    for start in range(0, item["rows"], _RECORD_ROWS):
        for offset, text in enumerate(read(start, min(start + _RECORD_ROWS, item["rows"]))):
            yield start + offset, _record_from_text(text, item["id"], col["name"], start + offset)


def _creation_descriptor(item: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Supply temporary data columns for a narrowly supported orphan hypercolumn."""
    from casacore.tables import makearrcoldesc

    desc = _decode(item["descriptor"])
    managers = _decode(item["managers"])
    temporary = []
    original_columns = set(desc) - {"_define_hypercolumn_"}
    hypercolumns = desc.get("_define_hypercolumn_", {})
    if not isinstance(hypercolumns, dict):
        raise NativePreservationRefusal(
            "orphan-hypercolumn", "invalid hypercolumn record", table=item["id"]
        )
    for name, hypercolumn in hypercolumns.items():
        if not isinstance(hypercolumn, dict):
            raise NativePreservationRefusal(
                "orphan-hypercolumn", "invalid hypercolumn definition", table=item["id"]
            )
        data = hypercolumn.get("HCdatanames")
        if (
            not isinstance(data, list)
            or not data
            or any(not isinstance(column, str) for column in data)
        ):
            raise NativePreservationRefusal(
                "orphan-hypercolumn", "invalid hypercolumn data names", table=item["id"]
            )
        if all(column in original_columns for column in data):
            continue
        dimension = hypercolumn.get("HCndim")
        # Qualify only an inactive, single-data-column array hypercolumn.
        # Coordinate/id roles and partial removals need their own evidence.
        if (
            not isinstance(name, str)
            or not _IDENTIFIER.fullmatch(name)
            or set(hypercolumn) - {"HCndim", "HCdatanames", "HCcoordnames", "HCidnames"}
            or len(data) != 1
            or data[0] in desc
            or data[0] in temporary
            or not _IDENTIFIER.fullmatch(data[0])
            or type(dimension) is not int
            or dimension != 3
            or any(
                role in hypercolumn
                and (not isinstance(hypercolumn[role], list) or bool(hypercolumn[role]))
                for role in ("HCcoordnames", "HCidnames")
            )
            or any(
                data[0] in manager.get("COLUMNS", []) or name == manager.get("NAME")
                for manager in managers.values()
            )
        ):
            raise NativePreservationRefusal(
                "orphan-hypercolumn", "unsupported orphan hypercolumn definition", table=item["id"]
            )
        desc[data[0]] = makearrcoldesc(
            data[0], 0.0, shape=[1] * (dimension - 1), valuetype="float"
        )["desc"]
        temporary.append(data[0])
    return desc, temporary


def _verify_table_schema(
    tab: Any, item: dict[str, Any], path: Path, root: Path, model: str
) -> None:
    """Check exact column order/typed descriptor and the canonical manager contract."""
    table_id = item["id"]
    if tab.colnames() != [col["name"] for col in item["columns"]]:
        raise NativePreservationRefusal(
            "verify-column-order", "column order differs", table=table_id
        )
    # Use capture's extraction so typed empty keywords retain their native type.
    actual_meta = _table_metadata(tab, path, table_id, root)
    if _json_bytes(actual_meta["descriptor"]) != _json_bytes(item["descriptor"]):
        actual = _decode(actual_meta["descriptor"])
        expected = _decode(item["descriptor"])
        different = sorted(
            key
            for key in set(actual) | set(expected)
            if _json_bytes(_encode(actual.get(key))) != _json_bytes(_encode(expected.get(key)))
        )
        raise NativePreservationRefusal(
            "verify-descriptor",
            f"descriptor differs: {different}; first source={expected.get(different[0])!r}; target={actual.get(different[0])!r}",
            table=table_id,
        )
    expected_managers = _decode(item["managers"])
    if _json_bytes(_encode(_manager_identity(tab.getdminfo(), model))) != _json_bytes(
        _encode(_manager_identity(expected_managers, model))
    ):
        raise NativePreservationRefusal("verify-manager", "storage manager differs", table=table_id)


#: The only arcae release the exact writer accepts; keep it equal to the
#: ``exact-native`` pin. Moving it means re-running the capability probes and
#: the restoration tests against the new release, not just editing this line.
_TESTED_ARCAE = "0.5.9"


class ArcaeWriter:
    """Build schema/metadata with casacore and write bounded values with arcae."""

    def __init__(self):
        try:
            from importlib.metadata import version

            installed = version("arcae")
        except ImportError as exc:  # pragma: no cover
            raise ImportError("exact-native MSv2 writing needs msutils[exact-native]") from exc
        if installed != _TESTED_ARCAE:
            raise NativePreservationRefusal(
                "arcae-version", f"tested version {_TESTED_ARCAE}, got {installed}"
            )

    def write(self, plan: ReconstructionPlan, destination: Path) -> None:
        from arcae.lib.arrow_tables import Table

        zarr, store = _open_payload(plan.payload)
        for item in plan.tables:
            table_id = item["id"]
            path = destination if table_id == "MAIN" else destination / table_id
            desc, temporary = _creation_descriptor(item)
            for name, keywords in _typed_keywords(item, desc)[1].items():
                desc[name]["keywords"] = keywords
            managers = _decode(item["managers"])
            with table(
                str(path),
                desc,
                nrow=0 if temporary else item["rows"],
                readonly=False,
                dminfo=managers,
                ack=False,
            ) as target:
                if temporary:
                    # Reproduce casacore's observable column-removal state without
                    # dropping its hashed descriptor or writing placeholder values.
                    target.removecols(temporary)
                    _verify_table_schema(target, item, path, destination, plan.native_model)
                    target.addrows(item["rows"])
        for item in plan.tables:
            table_id = item["id"]
            path = destination if table_id == "MAIN" else destination / table_id
            with table(str(path), readonly=False, ack=False) as tab:
                wanted_info = _decode(item["info"])
                if tab.info() != wanted_info:
                    # casacore putinfo appends one newline to readme.
                    write_info = dict(wanted_info)
                    readme = write_info.get("readme")
                    if isinstance(readme, str) and readme.endswith("\n"):
                        write_info["readme"] = readme[:-1]
                    tab.putinfo(write_info)
                keywords, _ = _typed_keywords(item, _decode(item["descriptor"]))
                for name, value in keywords.items():
                    tab.putkeyword(name, value)
                for name, target in item["references"].items():
                    tab.putkeyword(name, f"Table: {destination / target}")
            columns = [col for col in item["columns"] if col["defined"]]
            records = [col for col in columns if col["dtype"] == _RECORD]
            if records:
                # arcae 0.5.9 cannot write record cells.
                with table(str(path), readonly=False, ack=False) as target:
                    for col in records:
                        for row, record in _payload_records(zarr, store, item, col):
                            target.putcell(col["name"], row, record)
                columns = [col for col in columns if col["dtype"] != _RECORD]
            if not columns:
                continue
            readers = {col["name"]: _payload_rows(zarr, store, table_id, col) for col in columns}
            nonempty = [col for col in columns if 0 not in col["shape"]]
            empty = [col for col in columns if 0 in col["shape"]]
            batch = _batch_rows(columns, item["rows"])
            # Schema and metadata handles are closed before arcae opens its own
            # casacore instance. A single instance bounds handles and keeps
            # indexed writes serial in native row and column order.
            if nonempty:
                with Table.from_filename(
                    str(path), readonly=False, ninstances=1, cache_size=1
                ) as target:
                    for start in range(0, item["rows"], batch):
                        stop = min(start + batch, item["rows"])
                        rows = np.arange(start, stop, dtype=np.int64)
                        for col in nonempty:
                            values = readers[col["name"]](start, stop)
                            index = (rows,) + (None,) * (values.ndim - 1)
                            target.putcol(col["name"], values, index=index)
            if empty:
                # arcae 0.5.9 cannot put a zero-element row. Casacore's
                # putcell records its definedness and shape without data.
                with table(str(path), readonly=False, ack=False) as target:
                    for col in empty:
                        name = col["name"]
                        for start in range(0, item["rows"], batch):
                            values = readers[name](start, min(start + batch, item["rows"]))
                            for offset, value in enumerate(values):
                                target.putcell(name, start + offset, value)


def _same_cell(actual: np.ndarray, expected: np.ndarray) -> bool:
    if actual.shape != expected.shape:
        return False
    if actual.dtype.kind in "OUST" and expected.dtype.kind in "OUST":
        return bool(np.array_equal(actual.astype(object), expected.astype(object)))
    return (
        actual.dtype.str == expected.dtype.str
        and np.ascontiguousarray(actual).tobytes() == np.ascontiguousarray(expected).tobytes()
    )


def _verify_column(
    tab: Any, plan: ReconstructionPlan, item: dict[str, Any], col: dict[str, Any], pool: _Pool
) -> str:
    """Digest a target column with the capture cast and compare it with the plan.

    On success the target column is read once. Only on a mismatch is the
    payload column re-read (to tell a post-planning payload change from a bad
    write) and then both columns streamed again to name the first bad row.
    """
    table_id, name, tag = item["id"], col["name"], col["dtype"]
    shape, rows = tuple(col["shape"]), item["rows"]
    batch = _batch_rows([col], rows)

    def target(start: int, count: int) -> np.ndarray:
        try:
            return _column_values(tab, name, tag, shape, start, count, table_id)
        except NativePreservationRefusal as exc:
            raise NativePreservationRefusal(
                "verify-cell",
                exc.reason,
                table=table_id,
                column=name,
                row=exc.row,
                field=exc.field,
            ) from exc

    hasher = _ArrayHasher(_payload_tag(tag), (rows, *shape), pool=pool)
    for start in range(0, rows, batch):
        hasher.update(target(start, min(batch, rows - start)))
    digest = hasher.hexdigest()
    planned = plan.column_digests[(table_id, name)]
    if digest == planned:
        return digest
    # Name the failure: first whether the payload itself moved after planning,
    # then the first target row that differs from it.
    zarr, store = _open_payload(plan.payload)
    payload = _payload_rows(zarr, store, table_id, col)
    check = _ArrayHasher(_payload_tag(tag), (rows, *shape), pool=pool)
    for start in range(0, rows, batch):
        check.update(payload(start, min(start + batch, rows)))
    if check.hexdigest() != planned:
        raise NativePreservationRefusal(
            "verify-payload-changed",
            "payload changed after planning",
            table=table_id,
            column=name,
        )
    for start in range(0, rows, batch):
        count = min(batch, rows - start)
        actual, expected = target(start, count), payload(start, start + count)
        for offset in range(count):
            # A one-row slice: indexing a scalar string column yields a bare str.
            if not _same_cell(actual[offset : offset + 1], expected[offset : offset + 1]):
                field = None
                reason = (
                    f"native bytes differ: source={expected[offset]!r}, target={actual[offset]!r}"
                )
                if tag == _RECORD:
                    # A whole record is no message; name the field instead.
                    reason = "native record differs"
                    field = _record_difference(
                        json.loads(actual[offset]), json.loads(expected[offset])
                    )
                raise NativePreservationRefusal(
                    "verify-cell",
                    reason,
                    table=table_id,
                    column=name,
                    row=start + offset,
                    field=field,
                )
    raise NativePreservationRefusal(  # pragma: no cover - digests differ, cells equal
        "verify-cell", "column digest differs", table=table_id, column=name
    )


def _verify_target(plan: ReconstructionPlan, destination: Path) -> None:
    """Independent casacore read-back of every native component and cell."""
    records = []
    with _pool() as pool:
        for item in plan.tables:
            table_id = item["id"]
            path = destination if table_id == "MAIN" else destination / table_id
            with table(str(path), readonly=True, ack=False) as tab:
                if tab.nrows() != item["rows"]:
                    raise NativePreservationRefusal(
                        "verify-rows", "row count differs", table=table_id
                    )
                _verify_table_schema(tab, item, path, destination, plan.native_model)
                if _json_bytes(_encode(tab.info())) != _json_bytes(item["info"]):
                    raise NativePreservationRefusal(
                        "verify-info",
                        f"table info differs: source={_decode(item['info'])!r}, target={tab.info()!r}",
                        table=table_id,
                    )
                keywords, references = _references(tab.getkeywords(), path, destination, table_id)
                if keywords != item["keywords"] or references != item["references"]:
                    raise NativePreservationRefusal(
                        "verify-keywords", "keywords or references differ", table=table_id
                    )
                if (
                    "keyword_types" in item
                    and _keyword_types(tab, table_id) != (item["keyword_types"])
                ):
                    raise NativePreservationRefusal(
                        "verify-keyword-types", "types of scalar keywords differ", table=table_id
                    )
                # Rebuilt from the target itself (its descriptor, ISDEFINED and
                # the digests below) with capture's own metadata extraction,
                # as a final guard against the structural checks above and
                # the native model drifting apart.
                meta = _table_metadata(tab, path, table_id, destination)
                types = meta.pop("types")
                del meta["names"]
                defined = _definedness(tab, types)
                columns = []
                for col in item["columns"]:
                    name, present = col["name"], defined[col["name"]]
                    if col["defined"] and not present.all():
                        raise NativePreservationRefusal(
                            "verify-definedness",
                            "cell undefined",
                            table=table_id,
                            column=name,
                            row=int(np.argmin(present)),
                        )
                    if not col["defined"] and present.any():
                        raise NativePreservationRefusal(
                            "verify-definedness",
                            "unexpected defined cell",
                            table=table_id,
                            column=name,
                            row=int(np.argmax(present)),
                        )
                    # A defined target column is read at the planned shape;
                    # any other shape refuses inside _verify_column.
                    columns.append(
                        {
                            "name": name,
                            "defined": col["defined"],
                            "shape": col["shape"],
                            "dtype": types[name],
                            "digest": _verify_column(tab, plan, item, col, pool)
                            if col["defined"]
                            else None,
                        }
                    )
                records.append({**meta, "columns": columns})
    if _native_tree_id(records, plan.native_model) != plan.native_logical_id:
        raise NativePreservationRefusal(
            "verify-native-id", "target native logical ID differs from the bundle"
        )


def materialize_exact_native(
    msv4: str | os.PathLike,
    outpath: str | os.PathLike,
    preservation: str | os.PathLike,
    *,
    writer=None,
    expected_native_logical_id: str | None = None,
):
    """Publish a fresh MSv2 only after complete independent native verification.

    Existing destinations are refused, even when mapped mode permits overwrite:
    a single rename can then publish the verified private table atomically.

    ``expected_native_logical_id`` binds the restoration to a native logical
    ID the caller holds independently of the bundle: a mismatch with the
    bundle's verified ID refuses with ``native-id-mismatch`` before anything
    is written. Without it, a manifest re-edited consistently with a tampered
    payload is outside what the bundle alone can detect.
    """
    if expected_native_logical_id is not None and not isinstance(expected_native_logical_id, str):
        raise TypeError("expected_native_logical_id must be a string")
    destination = Path(outpath)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    plan = plan_reconstruction(msv4, preservation)
    if (
        expected_native_logical_id is not None
        and plan.native_logical_id != expected_native_logical_id
    ):
        raise NativePreservationRefusal(
            "native-id-mismatch",
            f"bundle restores {plan.native_logical_id}, expected {expected_native_logical_id}",
        )
    _warn_not_preserved(
        plan.not_preserved,
        "The MS captured in %s held files that none of its tables reference (%.1f MB). The bundle "
        "does not hold them, so the restored MS lacks them: %s",
        preservation,
    )
    untyped = [name for item in plan.tables for name in _untyped_keywords(item)]
    if untyped:
        LOGGER.warning(
            "%s does not record the types of scalar keywords, so these are restored with "
            "casacore's widest type, such as Double for Float: %s. Recapture the bundle from its "
            "source MS to keep them.",
            preservation,
            ", ".join(untyped),
        )
    writer = ArcaeWriter() if writer is None else writer
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage_root = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    stage = stage_root / "candidate.ms"
    try:
        writer.write(plan, stage)
        _verify_target(plan, stage)
        from .info import msinfo

        result = msinfo(os.fspath(stage), level="full")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        _publish_new(stage, destination)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    result.path = os.fspath(destination)
    return result
