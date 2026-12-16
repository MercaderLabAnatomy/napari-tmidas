"""Run the real HOCT on a tiny movie, where it is installed.

The other HOCT tests replace the ``hoct`` command with a stand-in. They can
check which values are passed to HOCT, but not what HOCT makes of them: the
frame interval in seconds was once passed as the time scale, HOCT counted it
as distance, and the tests agreed with the code.

Skipped unless HOCT's environment and its model are on this machine already;
nothing is installed or downloaded.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import tifffile

import napari_tmidas.processing_functions.hoct_tracking as mod

pytestmark = pytest.mark.slow

N_FRAMES = 5
# Centres (y, x) in frame 0; every cell moves 1 pixel in x per frame.
CENTRES = [(16, 16), (16, 76), (76, 16), (76, 76)]


@pytest.fixture(scope="module", autouse=True)
def _needs_hoct():
    # HOCT's cache folder on Linux; elsewhere, set HOCT_CACHE_DIR to run this.
    cache = os.environ.get("HOCT_CACHE_DIR") or Path.home() / ".cache/hoct"
    if not (Path(cache) / "general_v1.pt").is_file():
        pytest.skip("HOCT's model has not been downloaded")
    env = mod._hoct_env
    if not (env.is_env_created() and env._hoct_cli_ready()):
        pytest.skip("HOCT is not installed")


def _cell_masks():
    """Boolean mask of every cell in every frame: (cell, t, z, y, x)."""
    z, y, x = np.ogrid[:5, :96, :96]
    return np.array(
        [
            [
                ((z - 2) * 3) ** 2 + (y - cy) ** 2 + (x - cx - t) ** 2 <= 36
                for t in range(N_FRAMES)
            ]
            for cy, cx in CENTRES
        ]
    )


@pytest.mark.parametrize("allow_divisions", [True, False])
def test_slow_cells_are_linked_despite_a_long_frame_interval(
    tmp_path, allow_divisions
):
    """Cells that move 0.5 µm per frame keep their track at 15 min/frame."""
    cells = _cell_masks()
    raw = np.random.default_rng(0).integers(
        90, 110, cells.shape[1:], dtype=np.uint16
    )
    labels = np.zeros(cells.shape[1:], np.uint32)
    for i, cell in enumerate(cells):
        raw[cell] += 1000
        for t in range(N_FRAMES):
            # A different ID in every frame, so only HOCT can link them.
            labels[t][cell[t]] = t * len(cells) + i + 1
    tifffile.imwrite(
        tmp_path / "movie.tif",
        raw,
        ome=True,
        metadata={
            "axes": "TZYX",
            "PhysicalSizeX": 0.5,
            "PhysicalSizeY": 0.5,
            "PhysicalSizeZ": 1.5,
            "TimeIncrement": 15,
            "TimeIncrementUnit": "min",
        },
    )
    label_path = tmp_path / "movie_labels.tif"
    tifffile.imwrite(label_path, labels, ome=True, metadata={"axes": "TZYX"})

    result = mod.hoct_tracking(
        None,
        device="cpu",
        allow_divisions=allow_divisions,
        _source_filepath=str(label_path),
    )

    assert result is not None, "HOCT wrote no output"
    tracked = tifffile.imread(result).reshape(labels.shape)
    ids_per_cell = [set(np.unique(tracked[cell]).tolist()) for cell in cells]
    assert all(len(ids) == 1 for ids in ids_per_cell), ids_per_cell
    track_ids = set.union(*ids_per_cell)
    assert len(track_ids) == len(cells)
    assert 0 not in track_ids
