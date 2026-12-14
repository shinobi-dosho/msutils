"""Read DP3 scalar and diagonal H5Parm amplitude/phase solutions."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ._model import GainBlock, GainTable

if TYPE_CHECKING:
    from h5py import Group

_AXES = ("time", "freq", "ant", "dir", "pol")
_SOLTABS = ("amplitude000", "phase000")
_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def _text(value: str | bytes) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _solsets(root: Group) -> dict[str, Group]:
    return {
        name: group
        for name, group in root.items()
        if hasattr(group, "items") and "h5parm_version" in group.attrs
    }


def is_h5parm(path: str | Path) -> bool:
    """Recognise an HDF5 file containing H5Parm solution groups."""
    path = Path(path)
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        if stream.read(len(_HDF5_SIGNATURE)) != _HDF5_SIGNATURE:
            return False
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Reading H5Parm requires msutils[gains].") from exc

    with h5py.File(path, "r") as root:
        return bool(_solsets(root))


def _read_soltab(tab: Group) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    if not {"val", "weight"} <= tab.keys():
        raise ValueError(f"{tab.name}: expected val and weight arrays")
    val, weight = tab["val"], tab["weight"]
    if not hasattr(val, "shape") or not hasattr(weight, "shape"):
        raise ValueError(f"{tab.name}: expected val and weight arrays")
    axes = tuple(_text(val.attrs.get("AXES", "")).split(","))
    if len(axes) != val.ndim or len(axes) != len(set(axes)):
        raise ValueError(f"{tab.name}: missing or invalid val AXES")
    if not {"time", "freq", "ant"} <= set(axes) <= set(_AXES):
        raise ValueError(f"{tab.name}: unsupported axes {axes}")
    if weight.shape != val.shape or _text(weight.attrs.get("AXES", ",".join(axes))) != ",".join(
        axes
    ):
        raise ValueError(f"{tab.name}: weight layout does not match val")
    if val.dtype.kind not in "fiu" or weight.dtype.kind not in "fiu":
        raise ValueError(f"{tab.name}: expected real-valued solutions and weights")

    coords: dict[str, np.ndarray] = {}
    for axis, size in zip(axes, val.shape, strict=True):
        dataset = tab.get(axis)
        if getattr(dataset, "shape", None) != (size,) or not size:
            raise ValueError(f"{tab.name}: missing or invalid {axis!r} coordinates")
        raw = dataset[...]
        if axis in {"time", "freq"}:
            if raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
                raise ValueError(f"{tab.name}: invalid {axis!r} coordinates")
            coord = raw.astype(float)
        elif raw.dtype.kind in "SOU":
            coord = np.array([_text(value) for value in raw])
            if np.any(coord == ""):
                raise ValueError(f"{tab.name}: empty {axis!r} label")
        else:
            raise ValueError(f"{tab.name}: expected string labels for {axis!r}")
        if np.unique(coord).size != size:
            raise ValueError(f"{tab.name}: duplicate {axis!r} coordinates")
        coords[axis] = coord

    if "pol" in coords and set(coords["pol"]) not in ({"XX", "YY"}, {"RR", "LL"}):
        raise ValueError(f"{tab.name}: expected scalar or parallel-hand diagonal solutions")
    order = [axes.index(axis) for axis in _AXES if axis in coords]
    values, weights = val[...].transpose(order), weight[...].transpose(order)
    for index, axis in enumerate(_AXES):
        if axis not in coords:
            values, weights = np.expand_dims(values, index), np.expand_dims(weights, index)
    flags = (weights <= 0) | ~np.isfinite(weights) | ~np.isfinite(values)
    return coords, values, flags


def _align(reference: dict[str, np.ndarray], axes: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    if reference.keys() != axes.keys():
        raise ValueError("H5Parm amplitude and phase have different axes")
    indices = []
    for axis in _AXES:
        if axis not in axes:
            indices.append([0])
            continue
        lookup = {value: index for index, value in enumerate(axes[axis])}
        if lookup.keys() != set(reference[axis]):
            raise ValueError(f"H5Parm amplitude and phase have different {axis!r} coordinates")
        indices.append([lookup[value] for value in reference[axis]])
    return np.ix_(*indices)


def read_h5parm(path: str | Path, *, term: str | None = None) -> GainTable:
    """Read one DP3 H5Parm solset selected by name, producing complex gain blocks.

    The optional `term` selects a solset. A scalar soltab has no polarization
    axis. Field and spectral-window IDs are unknown because H5Parm carries
    coordinates, rather than MS IDs.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Reading H5Parm requires msutils[gains].") from exc

    with h5py.File(path, "r") as root:
        solsets = _solsets(root)
        if term is None and len(solsets) == 1:
            term = next(iter(solsets))
        if term not in solsets:
            raise ValueError(f"{path}: select one H5Parm solset with term (found {list(solsets)})")
        solset = solsets[term]
        tables = {name for name, item in solset.items() if hasattr(item, "keys")}
        if not tables or tables - set(_SOLTABS):
            raise ValueError(
                f"{solset.name}: expected only DP3 amplitude000 and/or phase000 soltabs"
            )
        grids = {}
        for name in _SOLTABS:
            if name not in tables:
                continue
            tab = solset[name]
            if _text(tab.attrs.get("TITLE", "")) != name.removesuffix("000"):
                raise ValueError(f"{tab.name}: unexpected solution type")
            grids[name] = _read_soltab(tab)

    coords, _, first_flags = next(iter(grids.values()))
    amplitude: float | np.ndarray = 1.0
    phase: float | np.ndarray = 0.0
    flags = np.zeros_like(first_flags)
    if "amplitude000" in grids:
        _, amplitude, amp_flags = grids["amplitude000"]
        flags |= amp_flags | (amplitude < 0)
    if "phase000" in grids:
        phase_coords, phase_values, phase_flags = grids["phase000"]
        index = _align(coords, phase_coords)
        phase = phase_values[index]
        flags |= phase_flags[index]
    with np.errstate(invalid="ignore"):
        gains = amplitude * np.exp(1j * phase)

    directions = coords.get("dir", [None])
    antennas = tuple(coords["ant"].tolist())
    corrs = tuple(coords["pol"].tolist()) if "pol" in coords else ("I",)
    blocks = [
        GainBlock(
            gains=gains[:, :, :, direction, :],
            flags=flags[:, :, :, direction, :],
            times=coords["time"],
            freqs=coords["freq"],
            antennas=antennas,
            corrs=corrs,
            direction=direction,
            direction_name=None if name is None else str(name),
        )
        for direction, name in enumerate(directions)
    ]
    return GainTable(
        blocks=blocks,
        term=term,
        gain_type="diag_complex",
        format="h5parm",
        path=str(path),
        antenna_names=antennas,
    )
