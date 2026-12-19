"""Materialise the correlated-interferometer part of MSv4 as an MSv2 table.

MSv4 is deliberately more expressive than MSv2: weights are per channel, and
processing sets may contain single-dish or mixed-polarisation data. This
writer is intentionally a narrow adapter. It writes the correlated
interferometer profile and refuses, before publishing anything, content an
MSv2 main table cannot represent.

:mod:`msutils._msv4plan` decides what to write; this module writes it. arcae
creates and fills the table in a private directory beside the destination,
python-casacore reads every MAIN cell back, and only then is the finished
table renamed into place. A failure at any point leaves the destination,
including one being overwritten, as it was.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import logging
import os
import shutil
import tempfile
import zlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ._msv4plan import MJD_UNIX_OFFSET, PartitionPlan, Plan, build_plan
from ._tables import open_table
from .info import _msv4

LOGGER = logging.getLogger(__name__)

#: Default ceiling on time samples held at once, and on the memory their
#: visibilities may take. Wide partitions get fewer samples.
_MAX_TIMES = 64
_MAX_CHUNK_BYTES = 256 * 1024**2

#: Target size of one storage tile.
_TILE_BYTES = 1024**2

# renameat2 flags; AT_FDCWD is -100.
_RENAME_NOREPLACE = 1
_RENAME_EXCHANGE = 2
_RENAME_UNSUPPORTED = (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP)


def to_msv2(
    msv4: str | os.PathLike,
    outpath: str | os.PathLike,
    *,
    overwrite: bool = False,
    weight_spectrum: bool = True,
    rowchunk: int | None = None,
):
    """Write ``msv4`` to a new MSv2 table and return its :class:`MSInfo`.

    The source is opened only with the plain zarr reader, so neither xradio
    nor xarray-ms is needed whichever of them exported it.
    """
    if rowchunk is not None and (
        not isinstance(rowchunk, int) or isinstance(rowchunk, bool) or rowchunk < 1
    ):
        raise ValueError("rowchunk must be a positive integer")
    destination = Path(outpath)
    _refuse_existing(destination, overwrite)
    try:
        import arcae  # noqa: F401
        import xarray  # noqa: F401  (needed by _msv4._open_zarr)
    except ImportError as exc:
        raise ImportError(
            "MSv4 materialisation needs arcae, xarray and zarr. "
            "Install with: pip install 'msutils[materialize]'"
        ) from exc

    nodes, labels, _ = _msv4._open(os.fspath(msv4), "zarr")
    try:
        plan = build_plan(nodes, labels)
        if plan.omitted:
            LOGGER.warning("%s: not carried to MSv2: %s", os.fspath(msv4), ", ".join(plan.omitted))
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage_root = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
        try:
            stage = stage_root / "candidate.ms"
            _create(plan, stage, weight_spectrum)
            _write_subtables(plan, stage)
            _verify_main(stage, _write_main(plan, stage, weight_spectrum, rowchunk))

            from .info import msinfo

            info = msinfo(os.fspath(stage), level="full")
            _publish(stage, destination, overwrite)
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)
    finally:
        for node in nodes:
            node.close()
    info.path = os.path.abspath(destination)
    return info


def _refuse_existing(destination: Path, overwrite: bool) -> None:
    if os.path.lexists(destination) and not overwrite:
        raise FileExistsError(f"{destination} already exists; pass overwrite=True to replace it")


# --------------------------------------------------------------------------
# creating the table


def _create(plan: Plan, stage: Path, weight_spectrum: bool) -> None:
    """An empty MSv2 whose array columns are tiled for this plan's shapes."""
    from arcae.lib.arrow_tables import Table, ms_descriptor

    complete = ms_descriptor("MAIN", complete=True)
    cells = sorted({part.cell for part in plan.partitions})
    correlations = sorted({(ncorr,) for _, ncorr in cells})
    shapes = {
        **dict.fromkeys((*plan.columns, "FLAG"), cells),
        "WEIGHT": correlations,
        "SIGMA": correlations,
        "UVW": [(3,)],
    }
    if weight_spectrum:
        shapes["WEIGHT_SPECTRUM"] = cells

    descriptor = ms_descriptor("MAIN")
    managers = {}
    for index, (column, column_shapes) in enumerate(shapes.items(), 1):
        # casacore lists axes fastest first, the reverse of numpy.
        largest = [int(n) for n in np.max(column_shapes, axis=0)[::-1]]
        fixed = len(column_shapes) == 1
        manager = "TiledColumnStMan" if fixed else "TiledShapeStMan"
        group = f"Tiled{column}"
        desc = {**complete[column], "dataManagerType": manager, "dataManagerGroup": group}
        desc.pop("_c_order", None)
        desc.pop("shape", None)
        desc.update(ndim=len(largest), option=4 if fixed else 0)
        if fixed:
            desc["shape"] = largest
        descriptor[column] = desc
        managers[f"*{index}"] = {
            "TYPE": manager,
            "NAME": group,
            "COLUMNS": [column],
            "SPEC": {"DEFAULTTILESHAPE": _tile(largest, _ITEM_BYTES[desc["valueType"].lower()])},
        }
    for (table, column), reference in plan.references.items():
        if table == "MAIN":
            descriptor[column] = {
                **descriptor[column],
                "keywords": _with_reference(descriptor[column]["keywords"], reference),
            }
    with Table.ms_from_descriptor(os.fspath(stage), table_desc=descriptor, dminfo=managers):
        pass


_ITEM_BYTES = {"complex": 8, "double": 8, "float": 4, "boolean": 1}


def _tile(cell: list[int], item_bytes: int) -> list[int]:
    """About :data:`_TILE_BYTES` per tile, splitting wide cells by channel."""
    tile = [cell[0], *(min(n, 64) for n in cell[1:])]
    rows = _TILE_BYTES // (int(np.prod(tile)) * item_bytes)
    return [*tile, min(max(rows, 1), 4096)]


def _with_reference(keywords: dict, reference: str) -> dict:
    return {**keywords, "MEASINFO": {**keywords["MEASINFO"], "Ref": reference}}


def _write_subtables(plan: Plan, stage: Path) -> None:
    from arcae.lib.arrow_tables import Table

    for name, columns in plan.subtables.items():
        if not columns:
            continue
        # SOURCE is optional, so it is created only when there is a source.
        # arcae links it into MAIN.
        if name == "SOURCE":
            table = Table.ms_from_descriptor(os.fspath(stage), name)
        else:
            table = Table.from_filename(os.fspath(stage / name), readonly=False)
        with table:
            for (owner, column), reference in plan.references.items():
                if owner == name:
                    keywords = table.getcolkeywords(column)
                    table.putcolkeywords(column, _with_reference(keywords, reference))
            table.addrows(len(next(iter(columns.values()))))
            for column, values in columns.items():
                # Row by row, because cells such as CHAN_FREQ vary in shape.
                for row, value in enumerate(values):
                    table.putcol(column, np.asarray(value)[None], index=(slice(row, row + 1),))


# --------------------------------------------------------------------------
# MAIN


def _write_main(
    plan: Plan, stage: Path, weight_spectrum: bool, rowchunk: int | None
) -> list[tuple[int, int, dict[str, int]]]:
    """Write every row; return ``(start, count, column -> checksum)`` per chunk."""
    from arcae.lib.arrow_tables import Table

    written = []
    row = 0
    with Table.from_filename(os.fspath(stage), readonly=False) as table:
        for part in plan.partitions:
            for columns in _chunks(part, weight_spectrum, rowchunk):
                count = len(columns["TIME"])
                table.addrows(count)
                for column, values in columns.items():
                    table.putcol(column, values, index=(slice(row, row + count),))
                written.append((row, count, {c: _checksum(v) for c, v in columns.items()}))
                row += count
    return written


def _checksum(values: np.ndarray) -> int:
    values = np.ascontiguousarray(values)
    header = f"{values.dtype.str}{values.shape}".encode()
    return zlib.crc32(values.reshape(-1).view(np.uint8), zlib.crc32(header))


def _verify_main(stage: Path, written: list[tuple[int, int, dict[str, int]]]) -> None:
    """Read MAIN back with casacore, independently of the library that wrote it."""
    with open_table(os.fspath(stage)) as table:
        expected_rows = sum(count for _, count, _ in written)
        if table.nrows() != expected_rows:
            raise RuntimeError(f"wrote {expected_rows} rows but the MSv2 has {table.nrows()}")
        for start, count, checksums in written:
            for column, expected in checksums.items():
                if _checksum(table.getcol(column, start, count)) != expected:
                    raise RuntimeError(
                        f"MSv2 column {column} rows {start}-{start + count - 1} do not read back "
                        "as written; nothing was published"
                    )


def _chunks(
    part: PartitionPlan, weight_spectrum: bool, rowchunk: int | None
) -> Iterator[dict[str, np.ndarray]]:
    """MAIN columns for successive blocks of times, rows ordered by time then baseline."""
    ds = part.ds
    nbase = len(part.antenna1)
    nchan, ncorr = part.cell
    if not nbase:
        return
    if rowchunk is None:
        # Every visibility column of a chunk is held at once.
        cells = nbase * nchan * ncorr * len(part.visibilities)
        per_time = cells * np.dtype(np.complex64).itemsize
        rowchunk = min(_MAX_TIMES, max(1, _MAX_CHUNK_BYTES // per_time))

    for start in range(0, len(part.time), rowchunk):
        chunk = slice(start, min(start + rowchunk, len(part.time)))
        times = part.time[chunk]
        count = len(times) * nbase

        def read(name: str, chunk=chunk, count=count) -> np.ndarray:
            values = np.asarray(ds[name].isel(time=chunk).data)
            return values.reshape(count, *values.shape[2:])

        def per_row(name: str, default, chunk=chunk, times=times, count=count) -> np.ndarray:
            """A (time,) or (time, baseline) float variable, one value per row."""
            if name not in ds:
                return np.repeat(np.broadcast_to(default, times.shape), nbase)
            values = np.asarray(ds[name].isel(time=chunk).data, dtype=float)
            return np.repeat(values, nbase) if values.ndim == 1 else values.reshape(count)

        uvw = read(part.uvw).astype(float, copy=False)
        centroid = per_row("TIME_CENTROID", times)
        exposure = per_row("EFFECTIVE_INTEGRATION_TIME", part.interval)
        _refuse_missing_rows(part, uvw, centroid, exposure)

        shape = (count, nchan, ncorr)
        flag = read(part.flag).astype(bool, copy=False) if part.flag else np.zeros(shape, bool)
        spectrum = _weights(part, read(part.weight), flag) if part.weight else None
        if spectrum is None:
            spectrum = np.ones(shape, dtype=np.float32)
        weight = _channel_mean(spectrum)
        sigma = np.zeros_like(weight)
        sigma[weight > 0] = 1.0 / np.sqrt(weight[weight > 0])

        columns = {
            "TIME": np.repeat(times + MJD_UNIX_OFFSET, nbase),
            "TIME_CENTROID": centroid + MJD_UNIX_OFFSET,
            "INTERVAL": np.full(count, part.interval),
            "EXPOSURE": exposure,
            "ANTENNA1": np.tile(part.antenna1, len(times)),
            "ANTENNA2": np.tile(part.antenna2, len(times)),
            "FIELD_ID": np.repeat(part.field_id[chunk], nbase),
            "SCAN_NUMBER": np.repeat(part.scan_number[chunk], nbase),
            "UVW": uvw,
            "FLAG": flag,
            "FLAG_ROW": flag.all(axis=(1, 2)),
            "WEIGHT": weight,
            "SIGMA": sigma,
            **{column: read(name) for column, name in part.visibilities},
        }
        if weight_spectrum:
            columns["WEIGHT_SPECTRUM"] = spectrum
        for column, value in (
            ("DATA_DESC_ID", part.data_desc_id),
            ("OBSERVATION_ID", part.observation_id),
            ("PROCESSOR_ID", part.processor_id),
            ("STATE_ID", part.state_id),
            ("ARRAY_ID", 0),
            ("FEED1", 0),
            ("FEED2", 0),
        ):
            columns[column] = np.full(count, value, dtype=np.int32)
        yield columns


def _refuse_missing_rows(part: PartitionPlan, uvw, centroid, exposure) -> None:
    """Refuse the NaN padding MSv4 uses where the MSv2 had no row.

    MSv4 stores a full time x baseline grid. Writing the padding as rows
    would give the MSv2 rows it never had, with NaN UVW.
    """
    bad = ~(np.isfinite(uvw).all(axis=1) & np.isfinite(centroid) & np.isfinite(exposure))
    if bad.any():
        raise ValueError(
            f"MSv4 partition {part.label!r} has {int(bad.sum())} or more time/baseline samples "
            "with no finite UVW, TIME_CENTROID or exposure. These are most likely rows missing "
            "from the original MSv2, which this writer does not support yet"
        )


def _weights(part: PartitionPlan, values: np.ndarray, flag: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        weights = values.astype(np.float32, copy=False)
    if np.any(~np.isfinite(weights) & ~flag):
        raise ValueError(
            f"MSv4 partition {part.label!r} has unflagged weights that are not finite float32"
        )
    return weights


def _channel_mean(spectrum: np.ndarray) -> np.ndarray:
    """Mean over the channels whose weight is finite; zero if none is."""
    finite = np.isfinite(spectrum)
    total = np.where(finite, spectrum, 0.0).sum(axis=1, dtype=float)
    count = finite.sum(axis=1)
    return np.divide(total, count, where=count > 0, out=np.zeros_like(total)).astype(np.float32)


# --------------------------------------------------------------------------
# publishing


def _publish(stage: Path, destination: Path, overwrite: bool) -> None:
    """Rename the finished table into place.

    With ``overwrite`` the old and new tables are exchanged in one step and
    the old one is then deleted with the staging directory. Some filesystems
    (NFS among them) cannot exchange; there the old table is moved aside
    first. Either way a table that another process creates at
    ``destination`` in the meantime is never replaced, and the old table is
    deleted only after the new one is in place.
    """
    if not (overwrite and os.path.lexists(destination)):
        _rename_new(stage, destination)
        return
    if _renameat2(stage, destination, _RENAME_EXCHANGE):
        return
    # Not inside the staging directory, which is deleted whatever happens.
    aside_root = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.replaced.", dir=destination.parent)
    )
    aside = aside_root / destination.name
    try:
        os.rename(destination, aside)
        _rename_new(stage, destination)
    except BaseException as exc:
        if os.path.lexists(aside):
            try:
                _rename_new(aside, destination)
            except OSError:
                raise RuntimeError(
                    f"could not replace {destination} or put it back; the original is at {aside}"
                ) from exc
        aside_root.rmdir()
        raise
    shutil.rmtree(aside_root, ignore_errors=True)


def _rename_new(source: Path, destination: Path) -> None:
    """Rename a directory to a path that must not exist, without a race."""
    if _renameat2(source, destination, _RENAME_NOREPLACE):
        return
    # mkdir claims the path atomically, and rename may replace only an empty
    # directory, so nothing another process puts here can be lost.
    try:
        os.mkdir(destination)
    except FileExistsError:
        raise FileExistsError(
            f"{destination} already exists; pass overwrite=True to replace it"
        ) from None
    try:
        os.rename(source, destination)
    except BaseException:
        with contextlib.suppress(OSError):
            os.rmdir(destination)
        raise


def _renameat2(source: Path, destination: Path, flag: int) -> bool:
    """Rename atomically; ``False`` if this platform or filesystem cannot."""
    renameat2 = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if renameat2 is None:
        return False
    if renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), flag) == 0:
        return True
    error = ctypes.get_errno()
    if error in _RENAME_UNSUPPORTED:
        return False
    if error == errno.EEXIST:
        raise FileExistsError(f"{destination} already exists; pass overwrite=True to replace it")
    raise OSError(error, os.strerror(error), os.fspath(destination))
