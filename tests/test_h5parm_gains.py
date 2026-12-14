"""DP3 H5Parm normalization through the public gain reader."""

from __future__ import annotations

import numpy as np
import pytest

from msutils.gains import detect_format, read_gains, write_gains


def _soltab(solset, title, coords, values, weights):
    tab = solset.create_group(f"{title}000")
    tab.attrs["TITLE"] = np.bytes_(title)
    for name, axis in coords.items():
        tab[name] = np.asarray(axis)
    axes = np.bytes_(",".join(coords))
    tab.create_dataset("val", data=values).attrs["AXES"] = axes
    tab.create_dataset("weight", data=weights).attrs["AXES"] = axes


def _solset(file, name="sol000"):
    solset = file.create_group(name)
    solset.attrs["h5parm_version"] = np.bytes_("1.0")
    return solset


def test_dp3_reconstructs_complex_gains_by_axis_labels_and_unions_flags(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "solutions"
    coords = {
        "time": [5e9, 5e9 + 60],
        "freq": [1.4e9],
        "ant": [b"A", b"B"],
        "dir": [b"[west]", b"[east]"],
        "pol": [b"XX", b"YY"],
    }
    amplitude = 1 + np.arange(16).reshape(2, 1, 2, 2, 2) / 20
    phase = -amplitude / 3
    amp_weights, phase_weights = np.ones_like(amplitude), np.ones_like(phase)
    amp_weights[0, 0, 0, 1, 0] = 0
    phase_weights[1, 0, 1, 1, 1] = 0
    # Reorder both the axes and their labels, with a different flag in each soltab.
    phase_coords = dict(reversed(list(coords.items())))
    phase_coords["pol"] = coords["pol"][::-1]
    with h5py.File(path, "w") as file:
        solset = _solset(file)
        _soltab(solset, "amplitude", coords, amplitude, amp_weights)
        _soltab(solset, "phase", phase_coords, phase[..., ::-1].T, phase_weights[..., ::-1].T)

    assert detect_format(path) == "h5parm"
    table = read_gains(path)
    assert [block.direction_name for block in table.blocks] == ["[west]", "[east]"]
    east = table.blocks[1]
    assert east.key == (None, None, 1)
    assert east.antennas == ("A", "B")
    assert east.corrs == ("XX", "YY")
    np.testing.assert_array_equal(east.times, coords["time"])
    np.testing.assert_allclose(east.gains, (amplitude * np.exp(1j * phase))[:, :, :, 1, :])
    np.testing.assert_array_equal(east.flags, ((amp_weights * phase_weights) == 0)[:, :, :, 1, :])
    with pytest.raises(ValueError, match="read-only"):
        write_gains(table, tmp_path / "out.h5")


@pytest.mark.parametrize("title", ["amplitude", "phase"])
@pytest.mark.parametrize(
    ("component", "invalid"),
    [
        ("values", np.nan),
        ("values", np.inf),
        ("values", -np.inf),
        ("weights", -1.0),
        ("weights", np.nan),
        ("weights", np.inf),
        ("weights", -np.inf),
    ],
)
def test_dp3_flags_invalid_samples_and_preserves_valid_neighbors(
    tmp_path, title, component, invalid
):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "invalid.h5"
    coords = {"time": [5e9, 5e9 + 60, 5e9 + 120], "freq": [1.4e9], "ant": [b"A"]}
    shape = (3, 1, 1)
    samples = {
        "amplitude": {
            "values": np.array([2.0, 3.0, 4.0]).reshape(shape),
            "weights": np.ones(shape),
        },
        "phase": {"values": np.full(shape, 0.25), "weights": np.ones(shape)},
    }
    samples[title][component][1, 0, 0] = invalid
    with h5py.File(path, "w") as file:
        solset = _solset(file)
        for name, data in samples.items():
            _soltab(solset, name, coords, **data)

    block = read_gains(path).blocks[0]
    np.testing.assert_array_equal(block.flags[:, 0, 0, 0], [False, True, False])
    np.testing.assert_allclose(block.masked().compressed(), np.array([2.0, 4.0]) * np.exp(0.25j))


def test_dp3_scalar_phase_and_explicit_solset_selection(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "scalar.h5"
    coords = {"time": [5e9], "freq": [1.4e9], "ant": [b"A"]}
    with h5py.File(path, "w") as file:
        for i in (0, 1):
            solset = _solset(file, f"sol00{i}")
            _soltab(solset, "phase", coords, np.full((1, 1, 1), i * np.pi / 2), np.ones((1, 1, 1)))
    with pytest.raises(ValueError, match="select one H5Parm solset"):
        read_gains(path)
    block = read_gains(path, term="sol001").blocks[0]
    assert block.corrs == ("I",)
    assert block.direction_name is None
    assert block.shape == (1, 1, 1, 1)
    np.testing.assert_allclose(block.gains, 1j)


def test_dp3_rejects_amplitude_phase_grid_mismatch(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "mismatch.h5"
    coords = {"time": [5e9], "freq": [1.4e9], "ant": [b"A"]}
    values = np.ones((1, 1, 1))
    with h5py.File(path, "w") as file:
        solset = _solset(file)
        _soltab(solset, "amplitude", coords, values, values)
        _soltab(solset, "phase", {**coords, "ant": [b"B"]}, values, values)
    with pytest.raises(ValueError, match="different 'ant' coordinates"):
        read_gains(path)
