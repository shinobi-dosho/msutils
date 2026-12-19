"""Build small MSv4 partitions by hand, without xradio or xarray-ms.

The exporters each produce only part of what the schema allows. Building the
tree directly lets a test state the one thing that is unusual about it, and
keeps the MSv2 writer's tests independent of both exporters' versions.
"""

from __future__ import annotations

import numpy as np

T0 = 1.7e9
ANTENNAS = ("m000", "m001", "m002")
ROLES = {"flag": "FLAG", "weight": "WEIGHT", "uvw": "UVW"}


def quantity(value, units, kind="quantity", **attrs):
    return {"data": value, "dims": [], "attrs": {"type": kind, "units": units, **attrs}}


def make_partition(
    *,
    antennas=ANTENNAS,
    baselines=None,
    fields=(("A", (0.1, -0.5)),),
    field_of_time=None,
    ntime=3,
    start=T0,
    interval=8.0,
    frequency=(1.0e9, 1.1e9, 1.2e9, 1.3e9),
    channel_width=1e8,
    spw="SPW0",
    labels=("XX", "XY", "YX", "YY"),
    receptors=("X", "Y"),
    angle=0.0,
    groups=("base",),
    project="P1",
    processor="CORRELATOR",
    intents=("OBSERVE_TARGET",),
    scan="1",
    direction_frame="fk5",
    source="unknown",
    seed=0,
):
    """One visibility partition as an ``xarray.DataTree``."""
    import xarray as xr

    if baselines is None:
        baselines = [(a, b) for i, a in enumerate(antennas) for b in antennas[i + 1 :]]
    names = [name for name, _ in fields]
    field_of_time = field_of_time or [names[i * len(names) // ntime] for i in range(ntime)]
    shape = (ntime, len(baselines), len(frequency), len(labels))
    dims = ("time", "baseline_id", "frequency", "polarization")
    rng = np.random.default_rng(seed)
    variables = {
        "base": "VISIBILITY",
        "corrected": "VISIBILITY_CORRECTED",
        "model": "VISIBILITY_MODEL",
    }
    data = {
        variables.get(group, group.upper()): (
            dims,
            (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64),
        )
        for group in groups
    }
    time = start + interval * np.arange(ntime)
    main = xr.Dataset(
        {
            **data,
            "FLAG": (dims, rng.random(shape) < 0.2),
            "WEIGHT": (dims, rng.uniform(1, 2, shape).astype(np.float32)),
            "UVW": (
                ("time", "baseline_id", "uvw_label"),
                rng.normal(size=(*shape[:2], 3)),
                {"type": "uvw", "units": "m", "frame": "fk5"},
            ),
        },
        coords={
            "time": (
                "time",
                time,
                {
                    "type": "time",
                    "units": "s",
                    "scale": "utc",
                    "format": "unix",
                    "integration_time": quantity(interval, "s"),
                },
            ),
            "baseline_id": np.arange(len(baselines)),
            "frequency": (
                "frequency",
                np.asarray(frequency, dtype=float),
                {
                    "type": "spectral_coord",
                    "units": "Hz",
                    "observer": "TOPO",
                    "spectral_window_name": spw,
                    "reference_frequency": quantity(
                        float(frequency[0]), "Hz", "spectral_coord", observer="TOPO"
                    ),
                    "channel_width": quantity(channel_width, "Hz"),
                },
            ),
            "polarization": list(labels),
            "uvw_label": ["u", "v", "w"],
            "baseline_antenna1_name": ("baseline_id", [a for a, _ in baselines]),
            "baseline_antenna2_name": ("baseline_id", [b for _, b in baselines]),
            "field_name": ("time", list(field_of_time)),
            "scan_name": ("time", [scan] * ntime, {"scan_intents": list(intents)}),
        },
        attrs={
            "type": "visibility",
            "data_groups": {
                group: {
                    "correlated_data": variables.get(group, group.upper()),
                    "field_and_source": f"field_and_source_{group}_xds",
                    **ROLES,
                }
                for group in groups
            },
            "observation_info": {
                "observer": ["someone"],
                "project_UID": project,
                "release_date": "2024-01-01T00:00:00",
            },
            "processor_info": {"type": processor, "sub_type": ""},
        },
    )
    # Positions depend on the name alone, as they would across partitions.
    position = [[5e6 + sum(map(ord, name)), 2e6, -3e6] for name in antennas]
    antenna = xr.Dataset(
        {
            "ANTENNA_POSITION": (
                ("antenna_name", "cartesian_pos_label"),
                position,
                {"type": "location", "units": "m", "frame": "ITRS"},
            ),
            "ANTENNA_DISH_DIAMETER": ("antenna_name", [13.5] * len(antennas)),
            "ANTENNA_RECEPTOR_ANGLE": (
                ("antenna_name", "receptor_label"),
                np.full((len(antennas), 2), angle),
            ),
        },
        coords={
            "antenna_name": list(antennas),
            "station_name": ("antenna_name", list(antennas)),
            "mount": ("antenna_name", ["ALT-AZ"] * len(antennas)),
            "telescope_name": ("antenna_name", ["MEERKAT"] * len(antennas)),
            "cartesian_pos_label": ["x", "y", "z"],
            "receptor_label": ["pol_0", "pol_1"],
            "polarization_type": (
                ("antenna_name", "receptor_label"),
                [list(receptors)] * len(antennas),
            ),
        },
        attrs={"type": "antenna"},
    )
    field = xr.Dataset(
        {
            "FIELD_PHASE_CENTER_DIRECTION": (
                ("field_name", "sky_dir_label"),
                [list(direction) for _, direction in fields],
                {"type": "sky_coord", "units": "rad", "frame": direction_frame},
            )
        },
        coords={
            "field_name": names,
            "source_name": ("field_name", [source] * len(names)),
            "sky_dir_label": ["ra", "dec"],
        },
        attrs={"type": "field_and_source"},
    )
    children = {f"field_and_source_{group}_xds": field for group in groups}
    return xr.DataTree.from_dict({"/": main, "antenna_xds": antenna, **children})


def edit(tree, **variables):
    """A copy of ``tree`` with variables of its main dataset replaced."""
    tree = tree.copy()
    tree.dataset = tree.to_dataset(inherit=False).assign(variables)
    return tree


def pad(tree, *samples, flagged=True):
    """Make ``(time, baseline)`` samples look like rows the MSv2 did not have.

    Both exporters fill them with NaN. xarray-ms flags them, xradio does not.
    """
    ds = tree.ds
    grid = ("time", "baseline_id")
    shape = (ds.sizes["time"], ds.sizes["baseline_id"])
    variables = {
        "TIME_CENTROID": (grid, np.repeat(ds.time.values[:, None], shape[1], axis=1)),
        "EFFECTIVE_INTEGRATION_TIME": (grid, np.full(shape, 8.0)),
        **{name: (ds[name].dims, ds[name].values.copy(), ds[name].attrs) for name in ds.data_vars},
    }
    for time, baseline in samples:
        for name, (_, values, *_) in variables.items():
            values[time, baseline] = flagged if name == "FLAG" else np.nan
    return edit(tree, **variables)


def write_set(path, **partitions):
    """Store partitions as a processing set at ``path`` and return the path."""
    path.mkdir()
    for name, tree in partitions.items():
        tree.to_zarr(path / name)
    return str(path)
