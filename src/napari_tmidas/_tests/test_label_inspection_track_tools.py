"""Click tools through the whole-track views of the label inspector.

Split and Add need an exact source voxel, so a click on a track view —
which restacks (``Stack T along Z``) or projects (``Max-project Z per T``)
the movie — has to be mapped back to ``(t, z, y, x)``.  Also pins that
every click mode keeps its Ctrl+Z undo on the freshly built view layer.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import napari_tmidas._label_inspection as mod
from napari_tmidas._label_inspection import (
    LabelInspector,
    _DaskFancyIndexWrapper,
    _MaxProjTrackView,
    _StackedTrackView,
)


class _FakeLabels:
    def __init__(self, data, scale=None, **_kwargs):
        self.data = data
        self.scale = list(scale or [1.0] * data.ndim)
        self.selected_label = 1
        self.visible = True
        self.bound_keys = {}

    def refresh(self):
        pass

    def bind_key(self, key, handler, overwrite=False):
        self.bound_keys[key] = handler

    def world_to_data(self, position):
        return np.asarray(position, dtype=float)


class _FakeViewer:
    def __init__(self, layers=()):
        self.layers = list(layers)
        self.status = ""
        self.mouse_drag_callbacks = []
        self.bound_keys = {}
        self.dims = SimpleNamespace(ndisplay=2)

    def bind_key(self, key, handler, overwrite=False):
        self.bound_keys[key] = handler

    def add_labels(self, data, **kwargs):
        layer = _FakeLabels(data, **kwargs)
        self.layers.append(layer)
        return layer


@pytest.fixture(autouse=True)
def _fake_labels_cls(monkeypatch):
    monkeypatch.setattr(mod, "Labels", _FakeLabels)


def _wrap(base):
    import dask.array as da

    return _DaskFancyIndexWrapper(
        da.from_array(base, chunks=(1, *base.shape[1:]))
    )


def _click(position, dims_displayed=(1, 2), modifiers=()):
    return SimpleNamespace(
        position=tuple(float(p) for p in position),
        dims_displayed=list(dims_displayed),
        view_direction=None,
        modifiers=modifiers,
    )


def _inspector(base, mode):
    wrapper = _wrap(base)
    viewer = _FakeViewer([_FakeLabels(wrapper)])
    inspector = LabelInspector(viewer)
    inspector.set_track_view_mode(mode)
    return inspector, wrapper, inspector._track_view_layer


def _dumbbell_movie(n_t=3, n_z=2):
    """TZYX with one dumbbell-shaped label 1 on every (t, z) plane."""
    data = np.zeros((n_t, n_z, 8, 8), dtype=np.uint32)
    data[:, :, 1:4, 1:4] = 1
    data[:, :, 1:4, 5:8] = 1
    data[:, :, 2, 4] = 1  # the constriction the watershed cuts
    return data


class TestToSource:
    def test_stacked_view_maps_plane_to_t_and_z(self):
        view = _StackedTrackView(np.zeros((3, 4, 10, 10), np.uint32))
        assert view.to_source((9, 5, 6)) == (2, range(1, 2), 5, 6)

    def test_subsampled_view_scales_yx_back(self):
        view = _StackedTrackView(
            np.zeros((2, 2, 10, 10), np.uint32), yx_step=3
        )
        # plane[::3] shows source pixel 3*i, so that is where it maps.
        assert view.to_source((1, 2, 3)) == (0, range(1, 2), 6, 9)

    def test_max_view_leaves_z_open(self):
        view = _MaxProjTrackView(np.zeros((3, 4, 10, 10), np.uint32))
        assert view.to_source((2, 5, 6)) == (2, range(4), 5, 6)

    def test_tyx_source_has_no_z(self):
        assert _StackedTrackView(np.zeros((3, 8, 8), np.uint32)).to_source(
            (1, 2, 3)
        ) == (1, None, 2, 3)
        assert _MaxProjTrackView(np.zeros((3, 8, 8), np.uint32)).to_source(
            (1, 2, 3)
        ) == (1, None, 2, 3)


class TestSplitThroughTrackView:
    def test_split_in_the_stacked_view(self):
        inspector, wrapper, view_layer = _inspector(_dumbbell_movie(), "stack")
        # Plane 3 is t=1, z=1: one seed per lobe of the dumbbell.
        inspector._on_click_split(view_layer, 1, _click((3, 2, 2)))
        inspector._on_click_split(view_layer, 1, _click((3, 2, 6)))
        assert inspector._split_seeds["t"] == 1
        assert inspector._split_seeds["coords"] == [(1, 2, 2), (1, 2, 6)]

        inspector.commit_split()

        out = np.asarray(wrapper)
        new_id = int(out[1, 1, 2, 6])
        assert new_id not in (0, 1)
        assert out[1, 1, 2, 2] == 1
        # Only the clicked timepoint is split, and the view shows it.
        assert set(np.unique(out[0])) == {0, 1}
        assert set(np.unique(out[2])) == {0, 1}
        assert view_layer.data[3][2, 6] == new_id

        inspector._on_undo_key()
        assert set(np.unique(np.asarray(wrapper))) == {0, 1}

    def test_split_in_the_max_projection_view(self):
        # Label 1 lives on z = 1..3 of four planes; the projection hides that.
        base = np.zeros((2, 4, 8, 8), dtype=np.uint32)
        base[:, 1:4] = _dumbbell_movie(n_t=2, n_z=3)
        inspector, wrapper, view_layer = _inspector(base, "max")

        inspector._on_click_split(view_layer, 1, _click((1, 2, 2)))
        inspector._on_click_split(view_layer, 1, _click((1, 2, 6)))
        # Z is recovered as the middle of the label's run in that column.
        assert inspector._split_seeds["coords"] == [(2, 2, 2), (2, 2, 6)]

        inspector.commit_split()

        out = np.asarray(wrapper)
        assert out[1, 2, 2, 6] not in (0, 1)
        assert set(np.unique(out[0])) == {0, 1}

    def test_seed_off_the_label_is_not_resolved(self):
        """A stale ID (column no longer holds it) yields no seed."""
        base = np.zeros((1, 3, 4, 4), dtype=np.uint32)
        view = _MaxProjTrackView(base)
        assert LabelInspector._track_view_voxel(view, (0, 1, 1), 7) is None


def _recording(base, mode, raw=None):
    """Track-view inspector whose add / raw-read calls are recorded."""
    inspector, _wrapper, view_layer = _inspector(base, mode)
    calls, reads = [], []
    inspector.add_label_at_timepoint = lambda c, t, raw_t=None: (
        calls.append((tuple(c), t, raw_t is not None))
    )

    def _raw(_data, t, _channel):
        reads.append(t)
        return raw

    inspector._raw_slice_at = _raw
    return inspector, view_layer, calls, reads


class TestAddThroughTrackView:

    def test_stacked_view_maps_the_click_exactly(self):
        base = np.zeros((2, 3, 6, 6), dtype=np.uint32)
        inspector, view_layer, calls, reads = _recording(base, "stack")

        inspector._on_click_add(view_layer, 0, _click((5, 2, 4)))

        assert calls == [((2, 2, 4), 1, False)]
        assert reads == []  # exact mapping, no raw read needed

    def test_max_view_seeds_on_the_brightest_voxel_of_the_column(self):
        base = np.zeros((2, 4, 6, 6), dtype=np.uint32)
        raw = np.zeros((4, 6, 6), dtype=np.uint16)
        raw[2, 3, 1] = 500
        inspector, view_layer, calls, reads = _recording(
            base, "max", raw
        )

        inspector._on_click_add(view_layer, 0, _click((1, 3, 1)))

        assert calls == [((2, 3, 1), 1, True)]  # raw slice handed on
        assert reads == [1]

    def test_click_on_a_label_is_refused(self):
        base = np.zeros((1, 2, 4, 4), dtype=np.uint32)
        inspector, view_layer, calls, _ = _recording(base, "max")

        inspector._on_click_add(view_layer, 5, _click((0, 1, 1)))

        assert not calls
        assert "already belongs to label 5" in inspector.viewer.status

    def test_3d_display_is_sent_back_to_2d(self):
        base = np.zeros((1, 2, 4, 4), dtype=np.uint32)
        inspector, view_layer, calls, _ = _recording(base, "stack")

        inspector._on_click_add(view_layer, None, _click((0, 1, 1), (0, 1, 2)))

        assert not calls
        assert "switch to 2D display" in inspector.viewer.status


@pytest.mark.parametrize(
    "mode", ["delete", "relabel", "split", "merge", "grow", "add"]
)
def test_every_click_mode_keeps_ctrl_z_on_the_track_view(mode):
    """The view layer is rebuilt (on every pair) after the mode was set,
    and must still route Ctrl+Z to the inspector's undo."""
    wrapper = _wrap(np.zeros((2, 2, 4, 4), dtype=np.uint32))
    viewer = _FakeViewer([_FakeLabels(wrapper)])
    inspector = LabelInspector(viewer)
    getattr(inspector, f"enable_click_{mode}")(True)

    inspector.set_track_view_mode("max")

    bound = inspector._track_view_layer.bound_keys.get("Control-Z")
    assert bound == inspector._on_undo_key


class TestTrackViewEdges:
    def test_base_view_leaves_the_mapping_to_subclasses(self):
        view = mod._TrackView(np.zeros((2, 4, 4), np.uint32))
        with pytest.raises(NotImplementedError):
            view.t_of_plane(0)
        with pytest.raises(NotImplementedError):
            view._z_candidates(0)

    def test_tyx_voxel_has_no_z(self):
        view = _StackedTrackView(np.zeros((3, 8, 8), np.uint32))
        assert LabelInspector._track_view_voxel(view, (1, 2, 3), 1) == (
            1,
            (2, 3),
        )

    def test_projected_background_needs_the_raw_column(self):
        view = _MaxProjTrackView(np.zeros((1, 3, 4, 4), np.uint32))
        assert LabelInspector._track_view_voxel(view, (0, 1, 1), 0) is None


class TestAddThroughTrackViewEdges:
    def test_off_canvas_click_does_nothing(self):
        base = np.zeros((1, 2, 4, 4), dtype=np.uint32)
        inspector, view_layer, calls, _ = _recording(base, "stack")

        inspector._on_click_add(view_layer, None, _click((0, 1, 1)))

        assert not calls

    @pytest.mark.parametrize(
        "world_to_data",
        [lambda _p: np.zeros(2), lambda _p: 1 / 0],
        ids=["wrong-rank", "raises"],
    )
    def test_unresolvable_click_is_reported(self, world_to_data):
        base = np.zeros((1, 2, 4, 4), dtype=np.uint32)
        inspector, view_layer, calls, _ = _recording(base, "stack")
        view_layer.world_to_data = world_to_data

        inspector._on_click_add(view_layer, 0, _click((0, 1, 1)))

        assert not calls
        assert "could not resolve the clicked voxel" in (
            inspector.viewer.status
        )

    def test_unreadable_raw_stops_the_add(self):
        base = np.zeros((1, 2, 4, 4), dtype=np.uint32)
        # _raw_slice_at returns None (and sets its own status) on failure.
        inspector, view_layer, calls, reads = _recording(base, "max")

        inspector._on_click_add(view_layer, 0, _click((0, 1, 1)))

        assert reads == [0]
        assert not calls
