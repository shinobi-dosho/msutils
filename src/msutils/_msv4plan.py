"""Plan an MSv2 from an MSv4 processing set, without writing anything.

Everything that can be refused from metadata is refused here, before a
destination exists. The plan holds the rows of every MSv2 subtable and, for
each MSv4 partition, the ids its MAIN rows carry.

MSv4 has no row ids of its own, so they are rebuilt from content. Two
partitions share a FIELD, SPECTRAL_WINDOW or OBSERVATION row when, and only
when, every value that goes into that row is equal. Matching on the name
alone gave fields the wrong phase centre when names or partitions repeated.

Trees from both xradio and xarray-ms are accepted. They differ in what they
include (xradio has no effective dish diameter and a release date without a
timezone, for example), so optional metadata gets its MSv2 default when it is
absent, while metadata that is present but unusable is refused.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from .info._model import STOKES_TYPES
from .info._msv4 import _intents

#: Seconds between the MJD epoch casacore counts from and the unix epoch.
MJD_UNIX_OFFSET = 40587 * 86400

VISIBILITY_DIMS = ("time", "baseline_id", "frequency", "polarization")

#: Data groups with a conventional MSv2 column. Both xradio and xarray-ms
#: export these two columns under these group names.
GROUP_COLUMNS = {"base": "DATA", "corrected": "CORRECTED_DATA", "model": "MODEL_DATA"}

#: Wide-open validity for FEED and SOURCE rows: MSv4 records no interval.
ALWAYS = 1e30

_STOKES_CODES = {label: code for code, label in STOKES_TYPES.items()}

# MSv4 uses Astropy frame names while casacore stores a measure reference in
# the column keywords. A frame that cannot be labelled faithfully is refused,
# never written under casacore's default.
_DIRECTION_FRAMES = {
    "fk5": "J2000",
    "j2000": "J2000",
    "icrs": "ICRS",
    "fk4": "B1950",
    "b1950": "B1950",
    "fk4noterms": "B1950_VLA",
    "galactic": "GALACTIC",
    "supergalactic": "SUPERGAL",
    "altaz": "AZELGEO",
    "hadec": "HADEC",
}
_UVW_FRAMES = {"fk5": "J2000", "j2000": "J2000", "icrs": "ICRS", "app": "APP", "itrf": "ITRF"}
_TIME_SCALES = {"utc": "UTC", "tai": "TAI"}
_POSITION_FRAMES = {"itrs": "ITRF", "itrf": "ITRF"}
#: Spectral frame -> MEAS_FREQ_REF. ``gcrs`` is how both readers spell GEO.
_FREQUENCY_FRAMES = {
    "rest": 0,
    "lsrk": 1,
    "lsrd": 2,
    "bary": 3,
    "geo": 4,
    "gcrs": 4,
    "topo": 5,
    "galacto": 6,
    "lgroup": 7,
    "cmb": 8,
    "undefined": 64,
}


@dataclass(frozen=True)
class PartitionPlan:
    """One MSv4 partition and the ids its MAIN rows carry."""

    label: str
    ds: Any
    #: ``(MSv2 column, MSv4 variable)`` for every visibility column.
    visibilities: tuple[tuple[str, str], ...]
    flag: str | None
    weight: str | None
    uvw: str
    time: np.ndarray
    interval: float
    antenna1: np.ndarray
    antenna2: np.ndarray
    field_id: np.ndarray
    scan_number: np.ndarray
    data_desc_id: int
    observation_id: int
    processor_id: int
    state_id: int

    @property
    def cell(self) -> tuple[int, int]:
        """``(channels, correlations)`` of this partition's visibilities."""
        return self.ds.sizes["frequency"], self.ds.sizes["polarization"]

    @property
    def nsamples(self) -> int:
        """Size of the time x baseline grid, padding included."""
        return len(self.time) * len(self.antenna1)


@dataclass(frozen=True)
class Plan:
    """A complete, validated description of the MSv2 to write."""

    partitions: tuple[PartitionPlan, ...]
    #: Visibility columns, ``DATA`` first.
    columns: tuple[str, ...]
    #: ``table -> column -> one value per row``.
    subtables: dict[str, dict[str, list]]
    #: ``(table, column) -> casacore measure reference``.
    references: dict[tuple[str, str], str]
    #: MSv4 content that has no place in the MSv2 being written.
    omitted: tuple[str, ...]


class _Rows:
    """Rows of one subtable, numbered in the order they are first seen."""

    def __init__(self) -> None:
        self._ids: dict[Any, int] = {}
        self.values: list[dict[str, Any]] = []

    def add(self, **row: Any) -> int:
        key = tuple((name, _key(value)) for name, value in sorted(row.items()))
        if key not in self._ids:
            self._ids[key] = len(self.values)
            self.values.append(row)
        return self._ids[key]

    def columns(self) -> dict[str, list]:
        names = self.values[0] if self.values else ()
        return {name: [row[name] for row in self.values] for name in names}


def _identical(first, second) -> bool:
    """Equal values and equal units and frames, which ``equals`` ignores."""
    return first.equals(second) and all(
        first[name].variable.identical(second[name].variable) for name in first.data_vars
    )


def _key(value: Any) -> Any:
    """A hashable stand-in for a cell. Bytes, so that NaN equals itself."""
    array = np.asarray(value)
    return array.dtype.str, array.shape, array.tobytes()


class _References:
    """One measure reference per column; MSv2 cannot hold two."""

    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}
        self._labels: dict[tuple[str, str], str] = {}

    def set(self, table: str, column: str, reference: str, label: str) -> None:
        key = (table, column)
        previous = self.values.setdefault(key, reference)
        self._labels.setdefault(key, label)
        if previous != reference:
            raise ValueError(
                f"MSv4 partitions use different {table}::{column} frames, which one MSv2 column "
                f"cannot hold: {previous} in {self._labels[key]!r}, {reference} in {label!r}"
            )


def build_plan(nodes: list, labels: list[str]) -> Plan:
    """Validate MSv4 partitions and assign every MSv2 id.

    Args:
        nodes: One DataTree node per partition.
        labels: Their names, used in messages.
    """
    if not nodes:
        raise ValueError("MSv4 processing set has no partitions")
    views = [_View(node, label) for node, label in zip(nodes, labels, strict=True)]
    if not any(view.ds.sizes["baseline_id"] for view in views):
        raise ValueError("MSv4 processing set contains no correlated visibility rows")
    # Observing order, so that ids usually come out in the order the original
    # MSv2 used. Ties (spectral windows observed together) go by label, with
    # its numbers compared as numbers.
    views.sort(key=lambda view: (view.time[0], _natural(view.label)))

    columns = _visibility_columns(views)
    references = _References()
    antennas = _merge_antennas(views)
    antenna_ids = {name: index for index, name in enumerate(antennas)}
    tables = {
        name: _Rows()
        for name in (
            "FIELD",
            "SOURCE",
            "SPECTRAL_WINDOW",
            "POLARIZATION",
            "DATA_DESCRIPTION",
            "OBSERVATION",
            "PROCESSOR",
            "STATE",
        )
    }
    feeds: dict[tuple[int, int], dict[str, Any]] = {}
    time_ranges: dict[int, tuple[float, float]] = {}
    partitions = []
    for view in views:
        receptors, angles = view.receptors()
        spw_id = tables["SPECTRAL_WINDOW"].add(**view.spectral_window())
        pol_id = tables["POLARIZATION"].add(**view.polarization(receptors))
        _add_feeds(feeds, view, antenna_ids, spw_id, receptors, angles)
        observation_id = tables["OBSERVATION"].add(**view.observation())
        start = view.time[0] - view.interval / 2 + MJD_UNIX_OFFSET
        stop = view.time[-1] + view.interval / 2 + MJD_UNIX_OFFSET
        known = time_ranges.get(observation_id, (start, stop))
        time_ranges[observation_id] = (min(start, known[0]), max(stop, known[1]))
        view.add_references(references)
        partitions.append(
            PartitionPlan(
                label=view.label,
                ds=view.ds,
                visibilities=tuple(
                    (column, view.visibilities[column])
                    for column in columns
                    if column in view.visibilities
                ),
                flag=view.flag,
                weight=view.weight,
                uvw=view.uvw,
                time=view.time,
                interval=view.interval,
                antenna1=view.antenna_column("baseline_antenna1_name", antenna_ids),
                antenna2=view.antenna_column("baseline_antenna2_name", antenna_ids),
                field_id=view.field_column(tables["FIELD"], tables["SOURCE"]),
                scan_number=view.scan_numbers(),
                data_desc_id=tables["DATA_DESCRIPTION"].add(
                    SPECTRAL_WINDOW_ID=spw_id, POLARIZATION_ID=pol_id, FLAG_ROW=False
                ),
                observation_id=observation_id,
                processor_id=tables["PROCESSOR"].add(**view.processor()),
                state_id=tables["STATE"].add(**view.state()),
            )
        )

    subtables = {name: rows.columns() for name, rows in tables.items()}
    subtables["OBSERVATION"]["TIME_RANGE"] = [time_ranges[i] for i in range(len(time_ranges))]
    if subtables["SOURCE"]:
        subtables["SOURCE"]["SOURCE_ID"] = list(range(len(subtables["SOURCE"]["NAME"])))
    subtables["ANTENNA"] = _columns(list(antennas.values()))
    subtables["FEED"] = _columns([feeds[key] for key in sorted(feeds, key=lambda k: (k[1], k[0]))])
    return Plan(
        partitions=tuple(partitions),
        columns=columns,
        subtables=subtables,
        references=references.values,
        omitted=tuple(sorted({item for view in views for item in view.omitted()})),
    )


def _columns(rows: list[dict[str, Any]]) -> dict[str, list]:
    return {name: [row[name] for row in rows] for name in rows[0]}


def _natural(label: str) -> list:
    """Sort key placing ``obs_10`` after ``obs_9``."""
    return [(1, int(p), "") if p.isdigit() else (0, 0, p) for p in re.split(r"(\d+)", label) if p]


def _visibility_columns(views: list[_View]) -> tuple[str, ...]:
    """Columns every partition has. MSv2 cannot leave one out for some rows."""
    present = {column for view in views for column in view.visibilities}
    for view in views:
        if missing := sorted(present - set(view.visibilities)):
            raise ValueError(
                f"MSv4 partition {view.label!r} has no data for {missing}, which other "
                "partitions have; an MSv2 column needs a value in every row"
            )
    return tuple(column for column in GROUP_COLUMNS.values() if column in present)


def _merge_antennas(views: list[_View]) -> dict[str, dict[str, Any]]:
    """ANTENNA rows by name, in an order consistent with every partition.

    Baselines are written as stored, so reordering antennas would turn
    ``ANTENNA1 < ANTENNA2`` baselines into reversed ones. Each partition lists
    its antennas in the original order but may list only some of them, so the
    partial orders are merged. If they contradict each other there is no
    original order to recover, and first-seen order is used.
    """
    rows: dict[str, dict[str, Any]] = {}
    after: dict[str, set[str]] = {}
    for view in views:
        names = []
        for row in view.antennas():
            name = row["NAME"]
            if name in names:
                raise ValueError(
                    f"MSv4 partition {view.label!r} has two antennas named {name!r}; antenna "
                    "names must be unique to materialise MSv2"
                )
            known = rows.setdefault(name, row)
            if [_key(value) for value in known.values()] != [_key(v) for v in row.values()]:
                raise ValueError(
                    f"MSv4 partition {view.label!r} describes antenna {name!r} differently from "
                    "an earlier partition"
                )
            after.setdefault(name, set())
            if names:
                after[name].add(names[-1])
            names.append(name)
    order: list[str] = []
    pending = list(rows)
    while pending:
        ready = next((name for name in pending if not after[name] - set(order)), None)
        if ready is None:
            return rows
        order.append(ready)
        pending.remove(ready)
    return {name: rows[name] for name in order}


def _add_feeds(feeds, view, antenna_ids, spw_id, receptors, angles) -> None:
    """One FEED row per antenna and spectral window."""
    count = len(receptors)
    for name, angle in zip(view.antenna_names, angles, strict=True):
        key = (antenna_ids[name], spw_id)
        row = {
            "ANTENNA_ID": key[0],
            "FEED_ID": 0,
            "SPECTRAL_WINDOW_ID": spw_id,
            "NUM_RECEPTORS": count,
            "POLARIZATION_TYPE": np.asarray(receptors, dtype=object),
            "RECEPTOR_ANGLE": angle,
            "POSITION": np.zeros(3),
            "BEAM_ID": -1,
            "BEAM_OFFSET": np.zeros((count, 2)),
            "POL_RESPONSE": np.eye(count, dtype=np.complex64),
            "TIME": 0.0,
            "INTERVAL": ALWAYS,
        }
        known = feeds.setdefault(key, row)
        if list(known["POLARIZATION_TYPE"]) != list(receptors) or _key(
            known["RECEPTOR_ANGLE"]
        ) != _key(angle):
            raise ValueError(
                f"MSv4 partition {view.label!r}: antenna {name!r} has different feeds in one "
                "spectral window; MSv4 does not say which FEED_ID its baselines used"
            )


@dataclass
class _View:
    """Validated access to one partition."""

    node: Any
    label: str
    ds: Any = field(init=False)
    visibilities: dict[str, str] = field(init=False)
    flag: str | None = field(init=False)
    weight: str | None = field(init=False)
    uvw: str = field(init=False)
    field_xds: Any = field(init=False)
    time: np.ndarray = field(init=False)
    interval: float = field(init=False)
    antenna_names: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.ds = self.node.ds
        if str(self.ds.attrs.get("type", "visibility")) != "visibility":
            self._fail("only correlated-interferometer visibility data can be materialised")
        self._read_groups()
        self._check_coordinates()
        self._check_arrays()
        self._read_time()
        self.antenna_names = self._strings(self._antenna_xds(), "antenna_name")
        if not all(self.antenna_names):
            self._fail("antenna names must not be empty")

    def _fail(self, message: str) -> None:
        raise ValueError(f"MSv4 partition {self.label!r}: {message}")

    # ----------------------------------------------------------------------
    # structure

    def _read_groups(self) -> None:
        """Map data groups to MSv2 columns, refusing what MSv2 cannot hold.

        MSv2 has one FLAG, WEIGHT, UVW and FIELD_ID per row, shared by every
        visibility column, so groups that disagree on any of them cannot be
        written to one MS.
        """
        groups = self.ds.attrs.get("data_groups") or {"base": {}}
        if not isinstance(groups, Mapping) or not all(
            isinstance(group, Mapping) for group in groups.values()
        ):
            self._fail("data_groups must be a dictionary of dictionaries")
        if "base" not in groups:
            self._fail(f"data_groups has no 'base' group, only {sorted(groups)}")
        if unknown := sorted(set(groups) - set(GROUP_COLUMNS)):
            self._fail(
                f"data groups {unknown} have no conventional MSv2 column; expected any of "
                f"{sorted(GROUP_COLUMNS)}"
            )
        base = groups["base"]
        self.visibilities = {
            GROUP_COLUMNS[name]: str(
                group.get("correlated_data") or ("VISIBILITY" if name == "base" else "")
            )
            for name, group in groups.items()
        }
        self.uvw = str(base.get("uvw") or "UVW")
        for name in (*self.visibilities.values(), self.uvw):
            if name not in self.ds.data_vars:
                self._fail(f"has no required {name!r} variable")
        self.flag = self._optional(base, "flag", "FLAG")
        self.weight = self._optional(base, "weight", "WEIGHT")
        self.field_xds = self._field_xds(base.get("field_and_source"))
        for name, group in groups.items():
            for role, used in (("flag", self.flag), ("weight", self.weight), ("uvw", self.uvw)):
                other = group.get(role, used)
                if other != used:
                    self._fail(
                        f"data group {name!r} has its own {role} {other!r}; MSv2 shares one "
                        "between all visibility columns"
                    )
            reference = group.get("field_and_source")
            if reference is not None and not _identical(self._field_xds(reference), self.field_xds):
                self._fail(f"data group {name!r} has its own field and source metadata")

    def _optional(self, group: Mapping, role: str, default: str) -> str | None:
        """A role's variable. Absent is fine; named but missing is not."""
        name = group.get(role)
        if name is None:
            return default if default in self.ds.data_vars else None
        if name not in self.ds.data_vars:
            self._fail(f"data group 'base' names a missing {role} variable {name!r}")
        return str(name)

    def _field_xds(self, reference: Any):
        names = (
            [str(reference).rstrip("/").rsplit("/", 1)[-1]]
            if reference
            else ["field_and_source_base_xds", "field_and_source_xds"]
        )
        for name in names:
            if name in self.node.children:
                xds = self.node[name].ds
                if "FIELD_PHASE_CENTER_DIRECTION" not in xds:
                    self._fail(f"{name} has no FIELD_PHASE_CENTER_DIRECTION (ephemeris field?)")
                return xds
        self._fail(f"has no field and source metadata {names}")

    def _antenna_xds(self):
        if "antenna_xds" not in self.node.children:
            self._fail("has no antenna_xds metadata")
        return self.node["antenna_xds"].ds

    def _check_coordinates(self) -> None:
        for name, dim in (
            *((dim, dim) for dim in VISIBILITY_DIMS),
            ("baseline_antenna1_name", "baseline_id"),
            ("baseline_antenna2_name", "baseline_id"),
            ("field_name", "time"),
            ("scan_name", "time"),
        ):
            if name not in self.ds.coords or self.ds[name].dims != (dim,):
                self._fail(f"requires a {name!r} coordinate along {dim!r}")
        if "polarization_mixed" in self.ds.coords:
            self._fail("mixed-polarization data cannot be represented by one MSv2 POLARIZATION row")
        if not (self.ds.sizes["time"] and self.ds.sizes["frequency"]):
            self._fail("has no times or no frequency channels")

    def _check_arrays(self) -> None:
        for name in self.visibilities.values():
            self._check_dims(name, VISIBILITY_DIMS)
            dtype = np.dtype(self.ds[name].dtype)
            if dtype.kind != "c" or dtype.itemsize != 8:
                self._fail(
                    f"{name} dtype {dtype} cannot be represented losslessly by an MSv2 "
                    "complex64 column"
                )
        self._check_dims(self.uvw, ("time", "baseline_id", "uvw_label"))
        if self.ds.sizes["uvw_label"] != 3:
            self._fail(f"{self.uvw} must have exactly three coordinates")
        for name in (self.flag, self.weight):
            if name is not None:
                self._check_dims(name, VISIBILITY_DIMS)
        for name in ("TIME_CENTROID", "EFFECTIVE_INTEGRATION_TIME"):
            if name in self.ds and self.ds[name].dims not in (("time",), ("time", "baseline_id")):
                self._fail(f"{name} must have dimensions ('time', 'baseline_id')")

    def _check_dims(self, name: str, dims: tuple[str, ...]) -> None:
        if tuple(self.ds[name].dims) != dims:
            self._fail(f"{name} must have dimensions {dims}, got {tuple(self.ds[name].dims)}")

    def _read_time(self) -> None:
        self.time = np.asarray(self.ds.time.values, dtype=float)
        if not np.all(np.isfinite(self.time)) or np.any(np.diff(self.time) <= 0):
            self._fail("time must be finite and strictly increasing")
        attrs = self.ds.time.attrs
        if attrs.get("format", "unix") != "unix":
            self._fail(f"time format must be 'unix', got {attrs.get('format')!r}")
        self.interval = self._quantity(attrs.get("integration_time"), "integration_time")
        if not (math.isfinite(self.interval) and self.interval > 0):
            self._fail(
                f"integration_time is {self.interval}, so INTERVAL is unknown; partitions with "
                "mixed integration times are not supported"
            )

    # ----------------------------------------------------------------------
    # values

    @staticmethod
    def _strings(xds, name: str) -> list[str]:
        if name not in xds.variables:
            return []
        return [str(value) for value in np.atleast_1d(xds[name].values).reshape(-1)]

    def _quantity(self, value: Any, name: str) -> float:
        """A scalar MSv4 quantity: a bare number or a ``{"data": ...}`` dict."""
        data = np.asarray(value.get("data") if isinstance(value, Mapping) else value)
        if data.size != 1 or data.dtype.kind not in "iuf":
            self._fail(f"{name} must be one number, got {value!r}")
        return float(data.reshape(-1)[0])

    def _reference(self, frames: Mapping[str, Any], value: Any, what: str) -> Any:
        try:
            return frames[str(value).strip().casefold()]
        except KeyError:
            self._fail(f"{what} {value!r} has no supported MSv2 representation")

    def add_references(self, references: _References) -> None:
        scale = self._reference(_TIME_SCALES, self.ds.time.attrs.get("scale", "utc"), "time scale")
        if "TIME_CENTROID" in self.ds:
            centroid = self.ds.TIME_CENTROID.attrs.get("scale")
            if centroid is not None and centroid != self.ds.time.attrs.get("scale", "utc"):
                self._fail("TIME_CENTROID and time use different time scales")
        frame = self._reference(
            _DIRECTION_FRAMES,
            self.field_xds.FIELD_PHASE_CENTER_DIRECTION.attrs.get("frame", "fk5"),
            "direction frame",
        )
        uvw = self._reference(_UVW_FRAMES, self.ds[self.uvw].attrs.get("frame", "fk5"), "UVW frame")
        position = self._reference(
            _POSITION_FRAMES,
            self._antenna_xds().ANTENNA_POSITION.attrs.get("frame", "ITRS"),
            "antenna position frame",
        )
        for table, column, reference in (
            ("MAIN", "TIME", scale),
            ("MAIN", "TIME_CENTROID", scale),
            ("OBSERVATION", "TIME_RANGE", scale),
            ("MAIN", "UVW", uvw),
            ("ANTENNA", "POSITION", position),
            ("FIELD", "PHASE_DIR", frame),
            ("FIELD", "DELAY_DIR", frame),
            ("FIELD", "REFERENCE_DIR", frame),
        ):
            references.set(table, column, reference, self.label)
        if "SOURCE_DIRECTION" in self.field_xds:
            frame = self._reference(
                _DIRECTION_FRAMES,
                self.field_xds.SOURCE_DIRECTION.attrs.get("frame", "fk5"),
                "source direction frame",
            )
        references.set("SOURCE", "DIRECTION", frame, self.label)

    def antennas(self) -> list[dict[str, Any]]:
        xds = self._antenna_xds()
        count = len(self.antenna_names)
        if "ANTENNA_POSITION" not in xds:
            self._fail("antenna_xds has no ANTENNA_POSITION")
        position = np.asarray(xds.ANTENNA_POSITION.values, dtype=float).reshape(count, 3)
        diameter = (
            np.asarray(xds.ANTENNA_DISH_DIAMETER.values, dtype=float)
            if "ANTENNA_DISH_DIAMETER" in xds
            else np.zeros(count)
        )
        station = self._strings(xds, "station_name") or [""] * count
        mount = self._strings(xds, "mount") or [""] * count
        return [
            {
                "NAME": name,
                "STATION": station[i],
                "TYPE": "GROUND-BASED",
                "MOUNT": mount[i],
                "POSITION": position[i],
                "OFFSET": np.zeros(3),
                "DISH_DIAMETER": float(diameter[i]),
                "FLAG_ROW": False,
            }
            for i, name in enumerate(self.antenna_names)
        ]

    def antenna_column(self, coord: str, ids: Mapping[str, int]) -> np.ndarray:
        known = set(self.antenna_names)
        names = self._strings(self.ds, coord)
        if unknown := sorted(set(names) - known):
            self._fail(f"baselines refer to antennas missing from antenna_xds: {unknown}")
        return np.asarray([ids[name] for name in names], dtype=np.int32)

    def receptors(self) -> tuple[tuple[str, ...], np.ndarray]:
        """Receptor types, in feed order, and each antenna's receptor angles."""
        xds = self._antenna_xds()
        labels = self._strings(self.ds, "polarization")
        conventional = next(
            (pair for pair in (("X", "Y"), ("R", "L")) if set("".join(labels)) <= set(pair)), None
        )
        if conventional is None or any(len(label) != 2 for label in labels):
            self._fail(f"polarization {labels} has no MSv2 feed-receptor representation")
        count = len(self.antenna_names)
        receptors = conventional
        if "polarization_type" in xds.variables:
            types = np.asarray(xds.polarization_type.values, dtype=str).reshape(count, -1)
            unique = {tuple(row) for row in types.tolist()}
            if len(unique) != 1:
                self._fail("antennas have different receptor orders, so CORR_PRODUCT is ambiguous")
            receptors = next(iter(unique))
            if len(set(receptors)) != len(receptors) or not set("".join(labels)) <= set(receptors):
                self._fail(f"polarization {labels} does not match feed receptors {receptors}")
        angles = (
            np.asarray(xds.ANTENNA_RECEPTOR_ANGLE.values, dtype=float)
            if "ANTENNA_RECEPTOR_ANGLE" in xds
            else np.zeros((count, len(receptors)))
        )
        if angles.shape != (count, len(receptors)):
            self._fail("ANTENNA_RECEPTOR_ANGLE does not match the antennas and receptors")
        return receptors, angles

    def polarization(self, receptors: tuple[str, ...]) -> dict[str, Any]:
        labels = self._strings(self.ds, "polarization")
        return {
            "NUM_CORR": len(labels),
            "CORR_TYPE": np.asarray([_STOKES_CODES[label] for label in labels], dtype=np.int32),
            "CORR_PRODUCT": np.asarray(
                [[receptors.index(char) for char in label] for label in labels], dtype=np.int32
            ),
            "FLAG_ROW": False,
        }

    def spectral_window(self) -> dict[str, Any]:
        frequency = self.ds.frequency
        attrs = frequency.attrs
        values = np.asarray(frequency.values, dtype=float)
        # A scalar width is NaN when the channels are uneven; the widths are
        # then a variable. The sign is kept: it is negative for a descending
        # window.
        width = self._quantity(attrs.get("channel_width"), "channel_width")
        if math.isfinite(width):
            widths = np.full(len(values), width)
        elif "CHANNEL_WIDTH" in self.ds and self.ds.CHANNEL_WIDTH.dims == ("frequency",):
            widths = np.asarray(self.ds.CHANNEL_WIDTH.values, dtype=float)
        else:
            self._fail("has no usable channel widths")
        effective = attrs.get("effective_channel_width")
        effective_bw = (
            np.asarray(self.ds[effective].values, dtype=float)
            if isinstance(effective, str) and effective in self.ds.data_vars
            else np.abs(widths)
        )
        if not np.all(np.isfinite([values, widths, effective_bw])):
            self._fail("frequencies and channel widths must be finite")
        reference = attrs.get("reference_frequency")
        return {
            "NAME": str(attrs.get("spectral_window_name", "")),
            "NUM_CHAN": len(values),
            "CHAN_FREQ": values,
            "CHAN_WIDTH": widths,
            "EFFECTIVE_BW": effective_bw,
            "RESOLUTION": np.abs(widths),
            "REF_FREQUENCY": float(values[0])
            if reference is None
            else self._quantity(reference, "reference_frequency"),
            "TOTAL_BANDWIDTH": float(np.abs(widths).sum()),
            "MEAS_FREQ_REF": self._reference(
                _FREQUENCY_FRAMES, attrs.get("observer", "TOPO"), "spectral frame"
            ),
            "NET_SIDEBAND": 1,
            "IF_CONV_CHAIN": 0,
            "FREQ_GROUP": 0,
            "FREQ_GROUP_NAME": str(attrs.get("frequency_group_name") or ""),
            "FLAG_ROW": False,
        }

    def field_column(self, fields: _Rows, sources: _Rows) -> np.ndarray:
        """FIELD_ID per time, adding the FIELD and SOURCE rows this uses."""
        xds = self.field_xds
        names = self._strings(xds, "field_name")
        if len(set(names)) != len(names):
            self._fail("field names must be unique within a partition")
        shape = (len(names), 2)
        phase = np.asarray(xds.FIELD_PHASE_CENTER_DIRECTION.values, dtype=float)
        if phase.shape != shape or not np.all(np.isfinite(phase)):
            self._fail("FIELD_PHASE_CENTER_DIRECTION must be one finite direction per field")
        positions = phase
        if "SOURCE_DIRECTION" in xds:
            positions = np.asarray(xds.SOURCE_DIRECTION.values, dtype=float)
            if positions.shape != shape:
                self._fail("SOURCE_DIRECTION must be one direction per field")
        source_names = self._strings(xds, "source_name") or [""] * len(names)
        used = self._strings(self.ds, "field_name")
        if unknown := sorted(set(used) - set(names)):
            self._fail(f"fields {unknown} are missing from the field and source metadata")
        ids = {}
        for name in dict.fromkeys(used):
            i = names.index(name)
            source_id = -1
            # Both readers write a placeholder when the MSv2 had no SOURCE row.
            if source_names[i].casefold() not in ("", "unknown"):
                source_id = sources.add(
                    NAME=source_names[i],
                    DIRECTION=positions[i],
                    PROPER_MOTION=np.zeros(2),
                    SPECTRAL_WINDOW_ID=-1,
                    NUM_LINES=0,
                    CALIBRATION_GROUP=0,
                    CODE="",
                    TIME=0.0,
                    INTERVAL=ALWAYS,
                )
            ids[name] = fields.add(
                NAME=name,
                CODE="",
                TIME=0.0,
                NUM_POLY=0,
                PHASE_DIR=phase[i][None],
                DELAY_DIR=phase[i][None],
                REFERENCE_DIR=phase[i][None],
                SOURCE_ID=source_id,
                FLAG_ROW=False,
            )
        return np.asarray([ids[name] for name in used], dtype=np.int32)

    def scan_numbers(self) -> np.ndarray:
        numbers = []
        for name in self._strings(self.ds, "scan_name"):
            try:
                numbers.append(int(name))
            except ValueError:
                self._fail(f"scan name {name!r} is not an integer MSv2 scan number")
        return np.asarray(numbers, dtype=np.int32)

    def observation(self) -> dict[str, Any]:
        info = self.ds.attrs.get("observation_info") or {}
        observer = info.get("observer") or ""
        if not isinstance(observer, str):
            observer = ", ".join(str(name) for name in observer)
        xds = self._antenna_xds()
        telescopes = set(self._strings(xds, "telescope_name"))
        if len(telescopes) > 1:
            self._fail(f"has several telescope names {sorted(telescopes)}")
        return {
            "TELESCOPE_NAME": next(iter(telescopes), ""),
            "OBSERVER": observer,
            "PROJECT": str(info.get("project_UID") or ""),
            "RELEASE_DATE": self._release_date(info.get("release_date")),
            "SCHEDULE_TYPE": "",
            "FLAG_ROW": False,
        }

    def _release_date(self, value: Any) -> float:
        """MJD seconds. A date without a timezone (xradio's) is UTC."""
        if not value:
            return 0.0
        try:
            date = datetime.fromisoformat(str(value))
        except ValueError:
            self._fail(f"observation release_date {value!r} is not an ISO 8601 date")
        if date.tzinfo is None:
            date = date.replace(tzinfo=UTC)
        return date.timestamp() + MJD_UNIX_OFFSET

    def processor(self) -> dict[str, Any]:
        info = self.ds.attrs.get("processor_info") or {}
        return {
            "TYPE": str(info.get("type") or ""),
            "SUB_TYPE": str(info.get("sub_type") or ""),
            "TYPE_ID": -1,
            "MODE_ID": -1,
            "FLAG_ROW": False,
        }

    def state(self) -> dict[str, Any]:
        return {
            "OBS_MODE": ",".join(_intents(self.ds)),
            "SIG": True,
            "REF": False,
            "CAL": 0.0,
            "LOAD": 0.0,
            "SUB_SCAN": 0,
            "FLAG_ROW": False,
        }

    def omitted(self) -> set[str]:
        """Names of MSv4 variables and sub-datasets this writer leaves out."""
        written = {
            *self.visibilities.values(),
            self.flag,
            self.weight,
            self.uvw,
            "TIME_CENTROID",
            "EFFECTIVE_INTEGRATION_TIME",
            "CHANNEL_WIDTH",
            self.ds.frequency.attrs.get("effective_channel_width"),
        }
        children = {
            name
            for name in self.node.children
            if name != "antenna_xds" and not name.startswith("field_and_source")
        }
        fields = set(self.field_xds.data_vars) - {
            "FIELD_PHASE_CENTER_DIRECTION",
            "SOURCE_DIRECTION",
        }
        return {str(name) for name in set(self.ds.data_vars) - written} | children | fields
