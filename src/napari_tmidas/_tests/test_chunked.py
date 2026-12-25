"""
Tests for the @chunked decorator that makes processing functions block-wise.

The failure mode being guarded against is silent: a function that stops being
lazy still produces correct output, it just materialises the whole stack again
and OOMs on a big file.  So these check the wiring (does the worker see it as
lazy-capable, does a lazy input stay lazy, is it actually split into more than
one block) as well as the results.
"""

import inspect

import dask.array as da
import numpy as np
import pytest

from napari_tmidas._registry import BatchProcessingRegistry
from napari_tmidas.processing_functions import (
    discover_and_load_processing_functions,
)
from napari_tmidas.processing_functions._chunked import (
    _block_chunks,
    chunked,
    independent_leading,
    plane_wise_only,
)

discover_and_load_processing_functions()

# (registry name, fixture kind, params) for every function converted so far.
CONVERTED = [
    ("Labels to Binary", "labels", {}),
    ("Invert Binary Labels", "labels", {}),
    ("Filter Label by ID", "labels", {"label_id": 3}),
    ("Gamma Correction", "intensity", {"gamma": 1.4}),
    ("Invert Image", "intensity", {}),
    ("Manual Thresholding (8-bit)", "intensity", {}),
    ("Rolling Ball Background Subtraction", "intensity", {"radius": 8}),
]

SHAPE = (6, 3, 64, 64)


@pytest.fixture(scope="module")
def images():
    rng = np.random.default_rng(0)
    intensity = rng.integers(0, 4000, SHAPE, dtype=np.uint16)
    labels = np.zeros(SHAPE, dtype=np.uint32)
    for label in range(1, 9):
        t, z = rng.integers(0, SHAPE[0]), rng.integers(0, SHAPE[1])
        y, x = rng.integers(0, 40), rng.integers(0, 40)
        labels[t, z, y : y + 20, x : x + 20] = label
    return {"intensity": intensity, "labels": labels}


def _func(name):
    return BatchProcessingRegistry.get_function_info(name)["func"]


class TestConvertedFunctions:
    @pytest.mark.parametrize("name,kind,params", CONVERTED)
    def test_lazy_result_is_identical_to_dense(
        self, name, kind, params, images
    ):
        """
        Blocks are cut along leading axes only, so each block holds whole YX
        planes and the body sees exactly what it saw densely.  That makes
        byte-identity the correct expectation, not approximate equality.

        dtype is asserted separately because assert_array_equal ignores it,
        and the lazy dtype is only *declared* from a one-block probe.  A
        divergence there would silently narrow a label result past the uint32
        floor -- which loads as grayscale instead of labels -- with the value
        comparison still green.
        """
        dense_in = images[kind]
        expected = _func(name)(dense_in, **params)

        lazy = da.from_array(dense_in, chunks=(1, 1, -1, -1))
        result = _func(name)(lazy, _source_filepath="x.zarr", **params)

        assert hasattr(result, "compute"), "lazy input must stay lazy"
        assert result.dtype == expected.dtype, "declared dtype must match"
        computed = np.asarray(result.compute())
        assert computed.dtype == expected.dtype, "computed dtype must match"
        np.testing.assert_array_equal(computed, expected)

    @pytest.mark.parametrize("name,kind,params", CONVERTED)
    def test_worker_sees_it_as_lazy_capable(self, name, kind, params):
        """
        The worker decides whether to keep the input lazy by looking for
        _source_filepath in the signature.  functools.wraps sets __wrapped__,
        which inspect.signature follows, so without an explicit __signature__
        the decorator would be invisible here and the input densified.
        """
        assert "_source_filepath" in inspect.signature(_func(name)).parameters

    @pytest.mark.parametrize("name,kind,params", CONVERTED)
    def test_dense_input_passes_straight_through(
        self, name, kind, params, images
    ):
        """Small inputs must keep the fast dense path, not build a graph."""
        result = _func(name)(images[kind], **params)
        assert not hasattr(result, "compute")

    @pytest.mark.parametrize("name,kind,params", CONVERTED)
    def test_result_is_split_into_several_blocks(
        self, name, kind, params, images
    ):
        """
        A single-block result would be correct but would still materialise
        everything at once -- the bug this decorator exists to prevent.
        """
        lazy = da.from_array(images[kind], chunks=(1, 1, -1, -1))
        result = _func(name)(lazy, _source_filepath="x.zarr", **params)

        assert result.numblocks[0] > 1
        # The spatial plane must never be split.
        assert result.numblocks[-2:] == (1, 1)


class TestDimensionOrderSensitive:
    """
    Functions whose behaviour depends on the dimension_order hint may only be
    split along axes that hint says are independent -- and the sets differ
    per function.  Otsu treats ZYX as per-plane (it thresholds each YX slice
    of a Z stack); Gaussian treats the same hint as a 3D blur, which couples
    Z.  Getting this wrong changes results rather than crashing, so each case
    asserts both the laziness decision and byte-identity.
    """

    # (name, ndim, dimension_order, must_be_lazy)
    CASES = [
        ("Gaussian Blur", 4, "TZYX", True),
        ("Gaussian Blur", 3, "TYX", True),
        ("Gaussian Blur", 3, "ZYX", False),  # 3D blur couples Z
        ("Gaussian Blur", 4, "Auto", False),  # couples every axis
        ("Otsu Thresholding (semantic)", 4, "TZYX", True),
        ("Otsu Thresholding (semantic)", 3, "ZYX", True),  # per-plane here
        ("Otsu Thresholding (semantic)", 4, "Auto", False),  # global threshold
        ("Otsu Thresholding (instance)", 4, "TZYX", True),
        ("Otsu Thresholding (instance)", 3, "ZYX", False),  # Z kept whole
        ("Binary to Labels", 4, "TZYX", True),
        ("Semantic to Instance Segmentation", 4, "TZYX", True),
    ]

    @pytest.mark.parametrize("name,ndim,order,must_be_lazy", CASES)
    def test_matches_dense_and_makes_the_right_choice(
        self, name, ndim, order, must_be_lazy
    ):
        rng = np.random.default_rng(1)
        shape = (6, 3, 48, 48) if ndim == 4 else (6, 48, 48)
        image = rng.integers(0, 4000, shape, dtype=np.uint16)

        expected = _func(name)(image, dimension_order=order)
        lazy = da.from_array(image, chunks=(1,) * (ndim - 2) + (-1, -1))
        result = _func(name)(
            lazy, _source_filepath="x.zarr", dimension_order=order
        )

        assert hasattr(result, "compute") is must_be_lazy
        got = np.asarray(
            result.compute() if hasattr(result, "compute") else result
        )
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)

    def test_a_stale_channel_in_the_hint_splits_like_the_body(self):
        """
        Picking one channel extracts it upstream but leaves the hint at
        TCZYX on what is now a TZYX array.  The body (_iter_dimension_blocks)
        strips that C and labels per timepoint, so the resolver must split
        exactly there too: lazy, and identical to dense.  Falling back to
        dense here made every single-channel run of these functions
        materialise the stack.
        """
        rng = np.random.default_rng(2)
        image = rng.integers(0, 255, (4, 2, 32, 32), dtype=np.uint32)
        lazy = da.from_array(image, chunks=(1, 1, -1, -1))

        expected = _func("Binary to Labels")(image, dimension_order="TCZYX")
        result = _func("Binary to Labels")(
            lazy, _source_filepath="x.zarr", dimension_order="TCZYX"
        )
        assert hasattr(result, "compute")
        assert result.numblocks[0] > 1 and result.numblocks[1] == 1
        np.testing.assert_array_equal(result.compute(), expected)

    def test_hint_of_the_wrong_rank_is_not_trusted(self):
        """A hint that stripping C cannot reconcile is not split on: it
        reaches the body, which refuses it rather than guess."""
        rng = np.random.default_rng(2)
        image = rng.integers(0, 255, (4, 32, 32), dtype=np.uint32)
        lazy = da.from_array(image, chunks=(1, -1, -1))

        with pytest.raises(ValueError, match="dimension_order='TZYX'"):
            _func("Binary to Labels")(
                lazy, _source_filepath="x.zarr", dimension_order="TZYX"
            )


class TestShapeChangingFunctions:
    """
    Two different shapes of "the output isn't the input shape", which need
    two different mechanisms.

    A per-plane *resize* still computes each block independently, so it maps
    block-for-block — only the output chunking has to state the new trailing
    extent.  A *projection* reduces along an axis blocks are cut on, so its
    answer combines blocks; that one needs Dask's own tree reduction, which
    is why those functions are only opted in to a lazy input rather than
    wrapped.
    """

    @pytest.mark.parametrize("scale", [0.5, 2.0])
    def test_resize_matches_dense_and_stays_lazy(self, scale):
        rng = np.random.default_rng(0)
        image = rng.integers(0, 4000, (4, 3, 32, 32), dtype=np.uint16)
        name = "Resize Image by YX Scale (skimage)"

        expected = _func(name)(image, scale_factor=scale)
        lazy = da.from_array(image, chunks=(1, 1, -1, -1))
        result = _func(name)(
            lazy, _source_filepath="x.zarr", scale_factor=scale
        )

        assert hasattr(result, "compute")
        assert result.shape == expected.shape
        # Leading axes stay split; the resized plane stays in one piece.
        assert result.numblocks[0] > 1
        assert result.numblocks[-2:] == (1, 1)
        assert result.dtype == expected.dtype
        computed = np.asarray(result.compute())
        assert computed.dtype == expected.dtype
        np.testing.assert_array_equal(computed, expected)

    @pytest.mark.parametrize(
        "name,shape",
        [
            ("Max Z Projection", (5, 32, 32)),
            ("Max Z Projection (TZYX)", (4, 5, 32, 32)),
        ],
    )
    def test_projection_reduces_lazily(self, name, shape):
        rng = np.random.default_rng(1)
        image = rng.integers(0, 4000, shape, dtype=np.uint16)

        expected = _func(name)(image)
        lazy = da.from_array(image, chunks=(1,) * (len(shape) - 2) + (-1, -1))
        result = _func(name)(lazy, _source_filepath="x.zarr")

        assert hasattr(result, "compute"), "projection must stay lazy"
        assert result.shape == expected.shape
        assert result.dtype == expected.dtype
        computed = np.asarray(result.compute())
        assert computed.dtype == expected.dtype
        np.testing.assert_array_equal(computed, expected)

    @pytest.mark.parametrize(
        "name",
        [
            "Max Z Projection",
            "Max Z Projection (TZYX)",
            "Resize Image by YX Scale (skimage)",
        ],
    )
    def test_worker_sees_it_as_lazy_capable(self, name):
        assert "_source_filepath" in inspect.signature(_func(name)).parameters

    def test_axis_dropping_body_still_falls_back(self):
        """
        @chunked must not try to map a body that removes an axis: it cannot
        know *which* axis went, and guessing would mis-assemble the result.
        """

        @chunked(trailing_whole=3)
        def drop_one(image):
            return image.max(axis=-3)

        lazy = da.from_array(np.ones((8, 4, 8, 8), dtype=np.uint8), chunks=1)
        assert not hasattr(drop_one(lazy, _source_filepath="x"), "compute")


class TestIndependentLeading:
    """Mirrors _iter_dimension_blocks: T/C independent, Z stays with YX."""

    @pytest.mark.parametrize(
        "order,ndim,expected",
        [
            ("TZYX", 4, 3),  # split T only
            ("TCZYX", 5, 3),  # split T and C
            ("TYX", 3, 2),
            ("CYX", 3, 2),
            ("ZYX", 3, 3),  # Z is not independent -> dense
            ("ZCYX", 4, 4),  # C is independent but not leading -> dense
            ("Auto", 4, 4),
            ("TCZYX", 4, 3),  # stale C after extraction: TZYX, split T
            ("TCYX", 3, 2),  # likewise TYX
            ("TZYX", 3, 3),  # no C to strip: wrong rank, dense
        ],
    )
    def test_resolves(self, order, ndim, expected):
        assert independent_leading()(order, ndim) == expected

    def test_never_splits_z(self):
        """The regression this guards: one label per Z slice instead of one
        label per 3D object."""
        assert independent_leading()("TZYX", 4) >= 3


class TestBlockChunks:
    def test_trailing_axes_are_kept_whole(self):
        chunks = _block_chunks((10, 8, 256, 256), 2, keep=2, block_bytes=10**6)
        assert chunks[-2:] == (-1, -1)

    def test_keep_three_leaves_z_intact(self):
        chunks = _block_chunks((10, 8, 256, 256), 2, keep=3, block_bytes=10**6)
        assert chunks[-3:] == (-1, -1, -1)
        assert chunks[0] >= 1

    def test_block_fits_the_budget(self):
        shape, itemsize = (100, 8, 256, 256), 2
        budget = 4 * 1024 * 1024
        chunks = _block_chunks(shape, itemsize, keep=2, block_bytes=budget)
        plane = 256 * 256 * itemsize
        assert chunks[0] * chunks[1] * plane <= budget

    def test_single_leading_axis_is_not_collapsed_into_one_block(self):
        """
        With only one leading axis to split (keep=3 on TZYX), sizing purely
        by the byte budget grew that axis to cover the whole array whenever
        the array was smaller than the budget.  One block materialises
        everything at once and leaves Dask a single task to schedule, which
        is the opposite of the point.
        """
        shape, itemsize = (40, 8, 128, 128), 4
        chunks = _block_chunks(
            shape, itemsize, keep=3, block_bytes=64 * 1024 * 1024
        )
        assert chunks[0] < shape[0]
        assert shape[0] // chunks[0] >= 8

    def test_budget_still_caps_large_inputs(self):
        """The >=8 blocks target must never override the memory budget."""
        shape, itemsize = (4000, 8, 512, 512), 2
        budget = 16 * 1024 * 1024
        chunks = _block_chunks(shape, itemsize, keep=3, block_bytes=budget)
        volume = 8 * 512 * 512 * itemsize
        assert chunks[0] * volume <= max(budget, volume)

    def test_oversized_unit_still_yields_one_unit(self):
        """A single plane larger than the budget cannot be split further."""
        chunks = _block_chunks((10, 4096, 4096), 2, keep=2, block_bytes=1024)
        assert chunks == (1, -1, -1)


class TestPlaneWiseOnly:
    ORDERS = frozenset({"TYX", "TZYX"})

    def test_per_plane_hint_allows_splitting(self):
        assert plane_wise_only(self.ORDERS)("TZYX", 4) == 2

    @pytest.mark.parametrize("order", ["ZYX", "Auto", "", None])
    def test_coupled_or_unknown_hint_keeps_everything(self, order):
        """
        A 3D or unresolved hint means the filter may couple the axes it would
        be split along, so it must fall back to the dense path rather than
        silently change the result.
        """
        assert plane_wise_only(self.ORDERS)(order, 4) == 4

    def test_hint_of_the_wrong_rank_keeps_everything(self):
        assert plane_wise_only(self.ORDERS)("TZYX", 3) == 3


class TestChunkedFallbacks:
    def test_shape_changing_body_falls_back_to_dense(self):
        """
        map_blocks would reassemble a projection into the wrong shape, so a
        body whose output shape differs must not be mapped block-wise.
        """

        @chunked(trailing_whole=2)
        def project(image):
            return image.max(axis=0)

        lazy = da.from_array(np.ones((4, 8, 8), dtype=np.uint8), chunks=1)
        result = project(lazy, _source_filepath="x.zarr")

        assert not hasattr(result, "compute")
        assert result.shape == (8, 8)

    def test_body_is_still_callable_directly(self):
        @chunked(trailing_whole=2)
        def double(image, factor=2):
            return image * factor

        assert double.__chunked_body__(np.ones((2, 2)), factor=3)[0, 0] == 3

    def test_keeping_every_axis_computes_densely(self):
        @chunked(trailing_whole=3)
        def identity(image):
            return image

        lazy = da.from_array(np.ones((4, 8, 8), dtype=np.uint8), chunks=1)
        assert not hasattr(identity(lazy, _source_filepath="x"), "compute")


class TestWholeStackRemaps:
    """
    Functions that need one whole-stack quantity (per-slice areas, a max
    label) and are otherwise an index remap or mask.  They stay lazy by
    computing those few numbers in one pass and expressing the rest as Dask
    ops, so the cost of getting it wrong is an off-by-one slice -- which
    byte-identity against the dense path catches.
    """

    @staticmethod
    def _labels(shape, dtype=np.uint32, seed=0):
        rng = np.random.default_rng(seed)
        labels = np.zeros(shape, dtype=dtype)
        # Objects of different sizes in different slices along every axis, so
        # the largest-area slice is unique and off-centre.
        for label in range(1, 7):
            starts = [int(rng.integers(0, s - 2)) for s in shape]
            sizes = [int(rng.integers(1, max(2, s // 2))) for s in shape]
            index = tuple(slice(a, a + b) for a, b in zip(starts, sizes, strict=False))
            labels[index] = label
        return labels

    @staticmethod
    def _run(name, dense, **params):
        expected = _func(name)(dense, **params)
        lazy = da.from_array(
            dense, chunks=(1,) * (dense.ndim - 2) + (-1, -1)
        )
        result = _func(name)(lazy, _source_filepath="x.zarr", **params)
        assert hasattr(result, "compute"), "lazy input must stay lazy"
        assert result.shape == expected.shape
        assert result.dtype == expected.dtype
        computed = np.asarray(result.compute())
        assert computed.dtype == expected.dtype
        np.testing.assert_array_equal(computed, expected)
        return lazy, result

    @pytest.mark.parametrize("axis", [0, 1, 2, -1])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_mirror_matches_dense(self, axis, seed):
        self._run(
            "Mirror Labels",
            self._labels((7, 5, 24, 20), seed=seed),
            axis=axis,
        )

    @pytest.mark.parametrize("k", [0, 1, 4, 8, 9])
    def test_mirror_at_every_pivot(self, k):
        """The pivot slice decides how much of the output is zero padding on
        each side; the edges (k=0, k=n-1) leave padding on one side only."""
        labels = np.zeros((10, 16, 16), dtype=np.uint16)
        labels[k, 2:14, 2:14] = 1
        labels[(k + 3) % 10, 4:6, 4:6] = 2
        self._run("Mirror Labels", labels, axis=0)

    def test_mirror_offset_wraps_like_dense(self):
        """The label offset is added in the label dtype; uint8 overflow must
        wrap the same way on both paths rather than promote."""
        labels = np.zeros((6, 8, 8), dtype=np.uint8)
        labels[2, :, :] = 200
        labels[3, :2, :2] = 100
        self._run("Mirror Labels", labels, axis=0)

    def test_mirror_of_empty_labels(self):
        self._run("Mirror Labels", np.zeros((4, 8, 8), np.uint32), axis=0)

    def test_mirror_keeps_input_chunking(self):
        """
        A reversed slice keeps one block per input block; da.take with an
        out-of-order index would not, and zero padding built as one block
        would materialise every padded slice at once when written.
        """
        labels = np.zeros((40, 16, 16), dtype=np.uint32)
        labels[5, 2:14, 2:14] = 1  # pivot near the start: 30 padded slices
        lazy, result = self._run("Mirror Labels", labels, axis=0)
        assert max(result.chunks[0]) <= max(lazy.chunks[0])
        assert result.numblocks[-2:] == (1, 1)

    @pytest.mark.parametrize("axis", [0, 1, -3])
    @pytest.mark.parametrize("seed", [0, 3])
    def test_keep_slice_range_matches_dense(self, axis, seed):
        self._run(
            "Keep Slice Range by Area",
            self._labels((8, 6, 20, 20), seed=seed),
            axis=axis,
        )

    @pytest.mark.parametrize(
        "areas",
        [
            [3, 1, 4, 9, 2, 5],  # min before max: keep slices 1..3
            [3, 9, 4, 1, 2, 5],  # max before min: same range, other way
        ],
    )
    def test_keep_slice_range_edges(self, areas):
        """Content on both sides of the kept range, so an off-by-one at
        either end changes the result.  Random fixtures rarely do this."""
        labels = np.zeros((len(areas), 4, 4), dtype=np.uint32)
        for z, area in enumerate(areas):
            labels[z].flat[:area] = z + 1
        self._run("Keep Slice Range by Area", labels, axis=0)

    def test_keep_slice_range_with_uniform_areas(self):
        labels = np.ones((5, 8, 8), dtype=np.uint32)
        self._run("Keep Slice Range by Area", labels, axis=0)

    @pytest.mark.parametrize("rgb_chunk", [-1, 1])
    def test_rgb_to_labels_matches_dense(self, rgb_chunk):
        """rgb_chunk=1 splits the colour axis, so the per-pixel all() has
        to combine blocks rather than see each pixel whole."""
        rng = np.random.default_rng(0)
        palette = np.array(
            [[0, 0, 0], [0, 0, 255], [0, 255, 0], [255, 0, 0], [255, 255, 0]],
            dtype=np.uint8,
        )
        image = palette[rng.integers(0, len(palette), (4, 3, 24, 24))]
        params = {"blue_label": 5, "green_label": 0, "red_label": 255}

        expected = _func("RGB to Labels")(image, **params)
        lazy = da.from_array(image, chunks=(1, 1, -1, -1, rgb_chunk))
        result = _func("RGB to Labels")(
            lazy, _source_filepath="x.zarr", **params
        )
        assert hasattr(result, "compute")
        assert result.numblocks[0] > 1
        assert result.dtype == expected.dtype
        computed = np.asarray(result.compute())
        assert computed.dtype == expected.dtype
        np.testing.assert_array_equal(computed, expected)

    def test_rgb_to_labels_still_rejects_non_rgb(self):
        lazy = da.zeros((4, 8, 8, 4), dtype=np.uint8, chunks=1)
        with pytest.raises(ValueError, match="RGB"):
            _func("RGB to Labels")(lazy, _source_filepath="x.zarr")

    def test_compression_passes_a_lazy_image_through(self):
        lazy = da.zeros((4, 8, 8), dtype=np.uint16, chunks=1)
        func = _func("Compress with Zstandard")
        assert func(lazy, _source_filepath="x.zarr") is lazy

    @pytest.mark.parametrize(
        "name",
        [
            "Mirror Labels",
            "Keep Slice Range by Area",
            "RGB to Labels",
            "Compress with Zstandard",
        ],
    )
    def test_worker_sees_it_as_lazy_capable(self, name):
        assert "_source_filepath" in inspect.signature(_func(name)).parameters


class TestWorkerStreamsRemaps:
    """
    End to end through ProcessingWorker: a large TIFF must be opened
    lazily, stay lazy through the function, and be streamed to disk.  A
    function that is lazy in isolation can still be densified by the worker
    (a name it mistakes for a folder function, a signature it cannot read),
    so the unit tests above do not prove this on their own.

    Sizing matters for the memory check to mean anything.  The lazy TIFF is
    one Dask task per page at ~28 KB of graph each, so with tiny pages that
    per-task overhead dominates and grows with page count.  256x256 uint32
    pages (256 KB) keep the measurement on pixel data, and Dask is held to
    two threads so pages in flight -- roughly one or two per thread -- do
    not depend on the machine's core count.
    """

    @staticmethod
    def _process(
        tmp_path, name, data, axes, params, src_name="stack.tif", extras=()
    ):
        """
        Run `name` on `data` through ProcessingWorker; return the saved
        result and the peak traced memory.  `extras` are (filename, array,
        axes) written next to the input first -- the paired files of
        functions that read one.
        """
        import gc
        import tracemalloc

        import dask
        import tifffile

        import napari_tmidas._file_selector as fs
        import napari_tmidas.processing_functions.ome_output_utils as ou
        from napari_tmidas._file_selector import ProcessingWorker

        src = tmp_path / src_name
        for path, array, array_axes in [(src_name, data, axes), *extras]:
            tifffile.imwrite(
                str(tmp_path / path),
                array,
                ome=True,
                photometric="rgb" if array_axes.endswith("S") else "minisblack",
                compression="zlib",
                metadata={"axes": array_axes},
            )
        out = tmp_path / "out"
        out.mkdir()

        # Label results are written by ome_output_utils, not the worker, so
        # its budget has to shrink too or a stack this small is one block.
        budget, threshold = fs._STREAM_BLOCK_BYTES, fs._LAZY_TIFF_MIN_BYTES
        label_budget = ou.STREAM_BLOCK_BYTES
        fs._STREAM_BLOCK_BYTES = ou.STREAM_BLOCK_BYTES = 2 * 1024 * 1024
        fs._LAZY_TIFF_MIN_BYTES = 1024 * 1024
        try:
            worker = ProcessingWorker(
                file_list=[str(src)],
                processing_func=_func(name),
                param_values=params,
                output_folder=str(out),
                input_suffix=".tif",
                output_suffix="_out",
                output_format="tiff",
            )
            with dask.config.set(num_workers=2):
                tracemalloc.start()
                try:
                    gc.collect()
                    tracemalloc.reset_peak()
                    baseline, _ = tracemalloc.get_traced_memory()
                    result = worker.process_file(str(src))
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
        finally:
            fs._STREAM_BLOCK_BYTES = budget
            fs._LAZY_TIFF_MIN_BYTES = threshold
            ou.STREAM_BLOCK_BYTES = label_budget

        if result is None:
            # A folder function wrote its own output and saved nothing here.
            return None, peak - baseline
        return tifffile.imread(result["processed_file"]), peak - baseline

    @pytest.mark.parametrize(
        "name,params",
        [
            ("Mirror Labels", {"axis": 1}),
            ("Mirror Labels", {"axis": 0}),
            ("Keep Slice Range by Area", {"axis": 1}),
        ],
    )
    def test_label_remaps_stream(self, tmp_path, name, params):
        rng = np.random.default_rng(7)
        data = np.zeros((24, 8, 256, 256), dtype=np.uint32)
        for t in range(24):
            for z in range(8):
                side = int(rng.integers(8, 250))
                data[t, z, :side, :side] = z + 1

        got, peak = self._process(tmp_path, name, data, "TZYX", params)

        np.testing.assert_array_equal(got, _func(name)(data, **params))
        # Dense would be >= 1x (the input alone); streaming measures ~0.1x.
        assert (
            peak < data.nbytes * 0.3
        ), f"peak {peak/1e6:.1f} MB vs dense {data.nbytes/1e6:.1f} MB"

    def test_rgb_to_labels_streams(self, tmp_path):
        """Also pins the lazy TIFF loader on RGB pages: it used to assume
        every page was one YX plane and read RGB stacks densely."""
        rng = np.random.default_rng(8)
        palette = np.array(
            [[0, 0, 0], [0, 0, 255], [0, 255, 0], [255, 0, 0]], np.uint8
        )
        data = palette[rng.integers(0, 4, (120, 256, 256))]

        got, peak = self._process(
            tmp_path, "RGB to Labels", data, "TYXS", {}
        )

        np.testing.assert_array_equal(got, _func("RGB to Labels")(data))
        # The uint32 result is 4/3 the size of the RGB input, so budget
        # against the larger of the two.
        dense = max(data.nbytes, got.nbytes)
        assert (
            peak < dense * 0.3
        ), f"peak {peak/1e6:.1f} MB vs {dense/1e6:.1f} MB"


class TestWholeStackStatistic:
    """
    Functions whose only coupling across planes is one whole-stack number
    -- the min and max for Convert to 8-bit, a percentile for Percentile
    Threshold.  They compute it in a reduction pass, then map per block.
    The number has to be *exactly* the dense one: a threshold one grey level
    off changes which pixels survive, with nothing to flag it.
    """

    @staticmethod
    def _lazy_vs_dense(name, dense, chunks, **params):
        expected = _func(name)(dense, **params)
        lazy = da.from_array(dense, chunks=chunks)
        result = _func(name)(lazy, _source_filepath="x.zarr", **params)
        assert hasattr(result, "compute"), "lazy input must stay lazy"
        assert result.dtype == expected.dtype
        computed = np.asarray(result.compute())
        assert computed.dtype == expected.dtype
        np.testing.assert_array_equal(computed, expected)
        return result

    @pytest.mark.parametrize(
        "dtype,low,high",
        [
            (np.uint16, 100, 4000),
            (np.int16, -3000, 3000),
            (np.uint8, 3, 200),
            (np.float32, -1.5, 7.25),
        ],
    )
    @pytest.mark.parametrize(
        "chunks", [(1, 1, -1, -1), (2, 3, 16, 64)], ids=["planes", "tiles"]
    )
    def test_uint8_conversion_matches_dense(self, dtype, low, high, chunks):
        """'tiles' also splits YX: the arithmetic is per pixel, so blocks
        need not hold whole planes once min and max are global."""
        rng = np.random.default_rng(0)
        image = rng.uniform(low, high, (4, 3, 32, 64)).astype(dtype)
        result = self._lazy_vs_dense(
            "Convert to 8-bit (uint8)", image, chunks
        )
        assert result.numblocks[0] > 1

    @pytest.mark.parametrize("value,expected", [(0, 0), (-5, 0), (7, 255)])
    def test_uint8_conversion_of_a_constant_image(self, value, expected):
        image = np.full((4, 16, 16), value, dtype=np.int16)
        result = self._lazy_vs_dense(
            "Convert to 8-bit (uint8)", image, (1, -1, -1)
        )
        assert int(result[0, 0, 0].compute()) == expected

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int8, np.int16])
    @pytest.mark.parametrize("percentile", [0.0, 12.5, 50.0, 90.0, 99.9, 100.0])
    @pytest.mark.parametrize("output_type", ["original", "binary"])
    def test_percentile_matches_dense(self, dtype, percentile, output_type):
        info = np.iinfo(dtype)
        rng = np.random.default_rng(1)
        image = rng.integers(
            info.min, int(info.max) + 1, (5, 3, 24, 24), dtype=dtype
        )
        self._lazy_vs_dense(
            "Percentile Threshold (Keep Brightest)",
            image,
            (1, 1, -1, -1),
            percentile=percentile,
            output_type=output_type,
        )

    def test_percentile_on_ties_and_rank_boundaries(self):
        """
        Few distinct values make most percentiles fall exactly on a tie or
        between two equal order statistics -- where an off-by-one rank, or
        interpolating from the wrong side, moves the cut.  n = 11 makes
        (n - 1) * 0.9 a float that is not exactly 9.
        """
        from napari_tmidas.processing_functions.skimage_filters import (
            _exact_percentile_lazy,
        )

        rng = np.random.default_rng(2)
        for n in (1, 2, 11, 101, 4097):
            data = rng.integers(0, 4, n).astype(np.uint16)
            lazy = da.from_array(data, chunks=max(1, n // 4))
            for q in (0, 10, 25, 33.3, 50, 66.6, 90, 100):
                assert _exact_percentile_lazy(lazy, q) == np.percentile(
                    data, q
                ), (n, q)

    def test_percentile_wraps_like_numpy_at_int8_extremes(self):
        """numpy takes b - a in the input dtype, so -128..127 wraps; the
        exact path must reproduce that, not 'fix' it."""
        from napari_tmidas.processing_functions.skimage_filters import (
            _exact_percentile_lazy,
        )

        data = np.array([-128, 127] * 8, dtype=np.int8)
        lazy = da.from_array(data, chunks=4)
        with np.errstate(over="ignore"):
            for q in (10, 40, 50, 60, 90):
                assert _exact_percentile_lazy(lazy, q) == np.percentile(
                    data, q
                )

    def test_percentile_rejects_out_of_range(self):
        lazy = da.zeros((4, 8, 8), dtype=np.uint16, chunks=1)
        with pytest.raises(ValueError, match="range"):
            _func("Percentile Threshold (Keep Brightest)")(
                lazy, _source_filepath="x.zarr", percentile=101.0
            )

    @pytest.mark.parametrize("dtype", [np.float32, np.uint32])
    def test_percentile_without_an_exact_lazy_path_stays_correct(self, dtype):
        """Floats and wide integers have no exact bounded-memory percentile,
        so they take the dense path -- correct, just not streamed."""
        rng = np.random.default_rng(3)
        image = (rng.random((4, 16, 16)) * 1000).astype(dtype)
        name = "Percentile Threshold (Keep Brightest)"
        lazy = da.from_array(image, chunks=(1, -1, -1))
        result = _func(name)(lazy, _source_filepath="x.zarr", percentile=75.0)
        assert not hasattr(result, "compute")
        np.testing.assert_array_equal(
            result, _func(name)(image, percentile=75.0)
        )

    @pytest.mark.parametrize(
        "name",
        ["Convert to 8-bit (uint8)", "Percentile Threshold (Keep Brightest)"],
    )
    def test_worker_sees_it_as_lazy_capable(self, name):
        assert "_source_filepath" in inspect.signature(_func(name)).parameters

    @pytest.mark.parametrize(
        "name,params",
        [
            ("Convert to 8-bit (uint8)", {}),
            ("Percentile Threshold (Keep Brightest)", {"percentile": 90.0}),
            (
                "Percentile Threshold (Keep Brightest)",
                {"percentile": 90.0, "output_type": "binary"},
            ),
        ],
    )
    def test_worker_streams_it(self, tmp_path, name, params):
        rng = np.random.default_rng(4)
        data = rng.integers(0, 4000, (24, 8, 256, 256), dtype=np.uint16)

        got, peak = TestWorkerStreamsRemaps._process(
            tmp_path, name, data, "TZYX", params
        )

        np.testing.assert_array_equal(got, _func(name)(data, **params))
        assert (
            peak < data.nbytes * 0.3
        ), f"peak {peak/1e6:.1f} MB vs dense {data.nbytes/1e6:.1f} MB"


class TestPairedFileFunctions:
    """
    Functions that combine the input with a second file -- Intersect Label
    Images with its paired label, Label-Based Cropping with a label mask.
    Both are per voxel once the two are aligned, so they stream; the second
    file is opened lazily too where its format allows (memory-mapped .npy,
    page-wise TIFF), and a 2D or per-frame label is broadcast, never
    repeated up to the image's size.
    """

    @staticmethod
    def _labels(shape, seed, dtype=np.uint32):
        rng = np.random.default_rng(seed)
        labels = np.zeros(shape, dtype=dtype)
        for label in range(1, 9):
            index = tuple(
                slice(a, a + max(1, s // 3))
                for a, s in zip(
                    (int(rng.integers(0, max(1, s - s // 3))) for s in shape),
                    shape, strict=False,
                )
            )
            labels[index] = label
        return labels

    # -- Intersect Label Images -------------------------------------------

    @pytest.mark.parametrize("pair_ext", [".npy", ".tif"])
    @pytest.mark.parametrize(
        "pair_dtype", [np.uint32, np.uint16], ids=["u32", "u16"]
    )
    def test_intersect_matches_dense(self, tmp_path, pair_ext, pair_dtype):
        import tifffile

        primary = self._labels((6, 4, 32, 32), seed=0, dtype=np.uint16)
        paired = self._labels((6, 4, 32, 32), seed=1, dtype=pair_dtype)
        src = tmp_path / "cell_a.tif"
        tifffile.imwrite(str(src), primary)
        pair_path = tmp_path / f"cell_b{pair_ext}"
        if pair_ext == ".npy":
            np.save(str(pair_path), paired)
        else:
            tifffile.imwrite(str(pair_path), paired)
        params = {"primary_suffix": "_a.tif", "secondary_suffix": "_b" + pair_ext}

        func = _func("Intersect Label Images")
        expected = func(primary, _source_filepath=str(src), **params)
        lazy = da.from_array(primary, chunks=(1, 1, -1, -1))
        result = func(lazy, _source_filepath=str(src), **params)

        assert hasattr(result, "compute"), "lazy input must stay lazy"
        assert result.dtype == expected.dtype == np.promote_types(
            np.uint16, pair_dtype
        )
        np.testing.assert_array_equal(np.asarray(result.compute()), expected)
        assert expected.any(), "fixture must actually overlap"

    def test_intersect_squeezes_a_singleton_pair_lazily(self, tmp_path):
        """_match_ndim used to np.asarray the pair, reading it whole."""
        primary = self._labels((6, 32, 32), seed=2)
        paired = self._labels((6, 32, 32), seed=3)[:, np.newaxis]
        src = tmp_path / "x_a.tif"
        np.save(str(tmp_path / "x_b.npy"), paired)
        params = {"primary_suffix": "_a.tif", "secondary_suffix": "_b.npy"}

        func = _func("Intersect Label Images")
        lazy = da.from_array(primary, chunks=(1, -1, -1))
        result = func(lazy, _source_filepath=str(src), **params)

        assert hasattr(result, "compute")
        np.testing.assert_array_equal(
            result.compute(),
            func(primary, _source_filepath=str(src), **params),
        )

    def test_intersect_with_differing_shapes_stays_correct(self, tmp_path):
        """Alignment by object centres needs both arrays whole: dense."""
        primary = self._labels((6, 32, 32), seed=4)
        paired = self._labels((6, 28, 30), seed=5)
        src = tmp_path / "y_a.tif"
        np.save(str(tmp_path / "y_b.npy"), paired)
        params = {"primary_suffix": "_a.tif", "secondary_suffix": "_b.npy"}

        func = _func("Intersect Label Images")
        lazy = da.from_array(primary, chunks=(1, -1, -1))
        result = func(lazy, _source_filepath=str(src), **params)

        assert not hasattr(result, "compute")
        np.testing.assert_array_equal(
            result, func(primary, _source_filepath=str(src), **params)
        )

    def test_intersect_uses_source_filepath_over_the_stack(self, tmp_path):
        """The worker's _source_filepath must win over any `filepath` local
        an unrelated caller frame happens to hold."""
        primary = self._labels((4, 16, 16), seed=6)
        np.save(str(tmp_path / "z_b.npy"), primary)
        filepath = str(tmp_path / "unrelated_b.npy")  # noqa: F841
        result = _func("Intersect Label Images")(
            primary,
            primary_suffix="_a.tif",
            secondary_suffix="_b.npy",
            _source_filepath=str(tmp_path / "z_a.tif"),
        )
        np.testing.assert_array_equal(result, primary)

    def test_intersect_skips_the_secondary_lazily(self, tmp_path):
        lazy = da.zeros((4, 8, 8), dtype=np.uint32, chunks=1)
        with pytest.warns(UserWarning, match="Skipping secondary"):
            result = _func("Intersect Label Images")(
                lazy, _source_filepath=str(tmp_path / "c_b.tif")
            )
        assert result is None

    # -- Label-Based Cropping ---------------------------------------------

    CROP_CASES = [
        # (image shape, label shape, params)
        ((6, 4, 32, 32), (6, 4, 32, 32), {}),
        ((5, 32, 32), (32, 32), {"expand_z": True}),
        ((4, 3, 32, 32), (32, 32), {"expand_z": True, "expand_time": True}),
        ((4, 3, 32, 32), (4, 32, 32), {"expand_z": True}),
    ]

    @pytest.mark.parametrize(
        "image_shape,label_shape,params",
        CROP_CASES,
        ids=["same", "2d-on-zyx", "2d-on-tzyx", "per-frame"],
    )
    @pytest.mark.parametrize("dtype", [np.uint16, np.float32])
    def test_cropping_matches_dense(
        self, tmp_path, image_shape, label_shape, params, dtype
    ):
        import tifffile

        from napari_tmidas.processing_functions.label_based_cropping import (
            _crop_image_with_label,
        )

        rng = np.random.default_rng(7)
        image = (rng.random(image_shape) * 4000).astype(dtype)
        label = self._labels(label_shape, seed=8)
        label_path = tmp_path / "mask.tif"
        tifffile.imwrite(str(label_path), label)
        params = {"label_image_path": str(label_path), **params}

        func = _func("Label-Based Cropping")
        expected = func(image, **params)
        lazy = da.from_array(
            image, chunks=(1,) * (len(image_shape) - 2) + (-1, -1)
        )
        result = func(lazy, _source_filepath="x.zarr", **params)

        assert hasattr(result, "compute"), "lazy input must stay lazy"
        assert result.numblocks[0] > 1
        assert result.dtype == expected.dtype == image.dtype
        np.testing.assert_array_equal(np.asarray(result.compute()), expected)

        # Against the original repeat-then-mask behaviour, written out.
        repeated = np.broadcast_to(
            label.reshape(
                {
                    "same": label.shape,
                    "2d-on-zyx": (1,) + label.shape,
                    "2d-on-tzyx": (1, 1) + label.shape,
                    "per-frame": (label.shape[0], 1) + label.shape[1:],
                }[
                    "same"
                    if label.shape == image.shape
                    else "2d-on-zyx"
                    if image.ndim == 3
                    else "2d-on-tzyx"
                    if label.ndim == 2
                    else "per-frame"
                ]
            ),
            image.shape,
        )
        np.testing.assert_array_equal(
            expected, _crop_image_with_label(image, np.array(repeated))
        )

    @pytest.mark.parametrize(
        "image_shape,label_shape,params,match",
        [
            ((5, 32, 32), (32, 32), {}, "Enable expand_z"),
            ((4, 3, 32, 32), (32, 32), {"expand_z": True}, "expand_time"),
            ((4, 3, 32, 32), (5, 32, 32), {"expand_z": True}, "must match"),
            ((5, 32, 32), (5, 32, 30), {}, "spatial dimensions"),
            ((5, 32, 32), (4, 32, 32), {}, "does not match label shape"),
        ],
    )
    def test_cropping_errors_are_unchanged(
        self, tmp_path, image_shape, label_shape, params, match
    ):
        import tifffile

        label_path = tmp_path / "mask.tif"
        tifffile.imwrite(str(label_path), np.ones(label_shape, np.uint16))
        for image in (
            np.ones(image_shape, np.uint16),
            da.ones(image_shape, dtype=np.uint16, chunks=1),
        ):
            with pytest.raises(ValueError, match=match):
                _func("Label-Based Cropping")(
                    image, label_image_path=str(label_path), **params
                )

    def test_dense_cropping_no_longer_repeats_the_label(self, tmp_path):
        """
        A 2D label on a TZYX stack was np.repeat-ed to the stack's full size
        (uint32: 2x a uint16 stack) before masking.  Broadcasting leaves the
        output as the only full-size allocation.
        """
        import gc
        import tracemalloc

        import tifffile

        image = np.ones((16, 8, 128, 128), dtype=np.uint16)
        label = np.zeros((128, 128), dtype=np.uint32)
        label[20:100, 20:100] = 1
        label_path = tmp_path / "mask.tif"
        tifffile.imwrite(str(label_path), label)

        gc.collect()
        tracemalloc.start()
        try:
            _func("Label-Based Cropping")(
                image,
                label_image_path=str(label_path),
                expand_z=True,
                expand_time=True,
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < image.nbytes * 1.3, f"peak {peak / image.nbytes:.2f}x"

    @pytest.mark.parametrize(
        "name", ["Intersect Label Images", "Label-Based Cropping"]
    )
    def test_worker_sees_it_as_lazy_capable(self, name):
        assert "_source_filepath" in inspect.signature(_func(name)).parameters

    # -- End to end through the worker ------------------------------------

    def test_worker_streams_intersect_with_a_large_pair(self, tmp_path):
        """Both stacks above the lazy-TIFF threshold: neither is read whole."""
        primary = self._labels((24, 8, 256, 256), seed=9)
        paired = self._labels((24, 8, 256, 256), seed=10)
        name = "Intersect Label Images"
        params = {"primary_suffix": "_a.tif", "secondary_suffix": "_b.tif"}

        got, peak = TestWorkerStreamsRemaps._process(
            tmp_path,
            name,
            primary,
            "TZYX",
            params,
            src_name="cell_a.tif",
            extras=[("cell_b.tif", paired, "TZYX")],
        )

        expected = np.where((primary != 0) & (paired != 0), primary, 0)
        np.testing.assert_array_equal(got, expected)
        assert (
            peak < primary.nbytes * 0.3
        ), f"peak {peak/1e6:.1f} MB vs one dense stack {primary.nbytes/1e6:.1f} MB"

    @pytest.mark.parametrize(
        "label_shape,params",
        [((24, 8, 256, 256), {}), ((256, 256), {"expand_z": True, "expand_time": True})],
        ids=["full-size-label", "2d-label"],
    )
    def test_worker_streams_cropping(self, tmp_path, label_shape, params):
        rng = np.random.default_rng(11)
        image = rng.integers(0, 4000, (24, 8, 256, 256), dtype=np.uint16)
        label = self._labels(label_shape, seed=12)
        label_axes = "TZYX" if len(label_shape) == 4 else "YX"
        params = {"label_image_path": str(tmp_path / "mask.tif"), **params}

        got, peak = TestWorkerStreamsRemaps._process(
            tmp_path,
            "Label-Based Cropping",
            image,
            "TZYX",
            params,
            extras=[("mask.tif", label, label_axes)],
        )

        mask = np.broadcast_to(label > 0, image.shape)
        np.testing.assert_array_equal(got, np.where(mask, image, 0))
        assert (
            peak < image.nbytes * 0.3
        ), f"peak {peak/1e6:.1f} MB vs dense {image.nbytes/1e6:.1f} MB"


class TestFolderFunctions:
    """
    Functions that read a whole folder themselves.  The worker calls them
    once per file, so loading the input for them -- which they never use --
    cost one full read per file in the folder.  And Merge Timepoints, whose
    output is the folder's size, must not build that output in memory.
    """

    @staticmethod
    def _series(folder, shape, n, dtype=np.uint16):
        import tifffile

        folder.mkdir()
        for t in range(n):
            tifffile.imwrite(
                str(folder / f"img_t{t:03d}.tif"),
                np.full(shape, t + 1, dtype=dtype),
            )
        return sorted(str(p) for p in folder.iterdir())

    @staticmethod
    def _worker(files, name, params, out):
        from napari_tmidas._file_selector import ProcessingWorker
        from napari_tmidas.processing_functions.timepoint_merger import (
            reset_timepoint_merger_cache,
        )

        reset_timepoint_merger_cache()
        return ProcessingWorker(
            file_list=files,
            processing_func=_func(name),
            param_values=params,
            output_folder=str(out),
            input_suffix=".tif",
            output_suffix="_merged",
            output_format="tiff",
        )

    def test_merge_streams_the_series(self, tmp_path):
        """Peak is one input file plus a plane, not the merged series."""
        import gc
        import tracemalloc

        import tifffile

        files = self._series(tmp_path / "series", (8, 256, 256), 40)
        series_bytes = 40 * 8 * 256 * 256 * 2
        out = tmp_path / "out"
        out.mkdir()
        worker = self._worker(
            files, "Merge Timepoints", {"dimension_order": "ZYX"}, out
        )

        gc.collect()
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            baseline, _ = tracemalloc.get_traced_memory()
            worker.process_file(files[0])
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        (merged,) = out.iterdir()
        data = tifffile.imread(str(merged))
        assert data.shape == (40, 8, 256, 256)
        np.testing.assert_array_equal(data[:, 0, 0, 0], np.arange(1, 41))
        assert (
            peak - baseline < series_bytes * 0.2
        ), f"peak {(peak - baseline)/1e6:.1f} MB vs series {series_bytes/1e6:.1f} MB"

    @pytest.mark.parametrize(
        "name,params",
        [
            ("Merge Timepoints", {"dimension_order": "ZYX"}),
            ("Grid View: Intensity + Labels Overlay", {"label_suffix": ""}),
        ],
    )
    def test_the_worker_never_loads_their_input(
        self, tmp_path, monkeypatch, name, params
    ):
        import napari_tmidas._file_selector as fs

        files = self._series(tmp_path / "series", (3, 16, 16), 3)
        out = tmp_path / "out"
        out.mkdir()

        def refuse(*args, **kwargs):
            raise AssertionError("the worker loaded the input")

        from napari_tmidas.processing_functions.grid_view_overlay import (
            reset_grid_cache,
        )

        monkeypatch.setattr(fs, "load_image_file", refuse)
        worker = self._worker(files, name, params, out)
        # Grid View remembers "already created" module-wide.
        reset_grid_cache()
        try:
            for path in files:
                worker.process_file(path)
        finally:
            reset_grid_cache()

        assert any(out.iterdir()), "the folder function produced nothing"


class TestRegionpropsStreaming:
    """
    Both Regionprops functions recurse over the leading axes and measure
    one plane (or one volume) at a time, so a lazy label image -- and its
    lazily opened intensity image -- need only be read at the leaf.  The CSV
    a streamed run writes must be the dense run's, byte for byte.
    """

    @pytest.mark.parametrize(
        "name,csv_suffix",
        [
            ("Extract Regionprops to CSV", "_regionprops.csv"),
            ("Regionprops Summary Statistics", "_regionprops_summary.csv"),
        ],
    )
    @pytest.mark.parametrize("max_spatial_dims", [2, 3])
    def test_streamed_csv_matches_dense(
        self, tmp_path, name, csv_suffix, max_spatial_dims
    ):
        from napari_tmidas.processing_functions.regionprops_analysis import (
            reset_regionprops_cache,
        )

        rng = np.random.default_rng(13)
        labels = TestPairedFileFunctions._labels((12, 8, 256, 256), seed=13)
        intensity = rng.integers(0, 4000, labels.shape, dtype=np.uint16)
        folder = tmp_path / "plate"
        folder.mkdir()
        params = {
            "label_suffix": "_labels.tif",
            "dimension_order": "TZYX",
            "max_spatial_dims": max_spatial_dims,
        }
        csv = tmp_path / f"plate{csv_suffix}"

        # Dense reference: the same files, called directly with arrays.
        import tifffile

        tifffile.imwrite(str(folder / "cell_labels.tif"), labels)
        tifffile.imwrite(str(folder / "cell.tif"), intensity)
        reset_regionprops_cache()
        # Named the way direct callers always have -- a `filepath` local
        # found by the stack lookup -- so the reference does not depend on
        # the _source_filepath this change adds.
        filepath = str(folder / "cell_labels.tif")  # noqa: F841
        _func(name)(labels, **params)
        expected = csv.read_text()
        csv.unlink()
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()

        reset_regionprops_cache()
        folder.mkdir()
        _, peak = TestWorkerStreamsRemaps._process(
            folder,
            name,
            labels,
            "TZYX",
            params,
            src_name="cell_labels.tif",
            extras=[("cell.tif", intensity, "TZYX")],
        )
        reset_regionprops_cache()

        assert csv.read_text() == expected
        # One row per region, or one summary row per file.
        rows = expected.count("\n") - 1
        assert rows > (10 if csv_suffix == "_regionprops.csv" else 0), rows
        assert (
            peak < labels.nbytes * 0.3
        ), f"peak {peak/1e6:.1f} MB vs dense labels {labels.nbytes/1e6:.1f} MB"

    @pytest.mark.parametrize(
        "name",
        ["Extract Regionprops to CSV", "Regionprops Summary Statistics"],
    )
    def test_worker_sees_it_as_lazy_capable(self, name):
        assert "_source_filepath" in inspect.signature(_func(name)).parameters


class TestPerVolumeLabelZoom:
    """
    Resize Labels and Subdivide Labels zoom each (Z)YX volume on its own,
    split along the leading T/C axes exactly as _iter_dimension_blocks
    splits them -- so a lazy stack maps over those blocks.  Subdivide's
    layer IDs and dtype come from the whole stack's maximum label, taken in
    one pass first; a block holding only empty frames must still produce
    that dtype.
    """

    @staticmethod
    def _stack(shape, seed=0, empty=()):
        labels = TestPairedFileFunctions._labels(shape, seed=seed)
        for t in empty:
            labels[t] = 0
        return labels

    @pytest.mark.parametrize(
        "order,shape",
        [
            ("TZYX", (6, 8, 32, 32)),
            ("TYX", (6, 32, 32)),
            ("TCZYX", (6, 8, 32, 32)),  # stale C after extraction
        ],
    )
    @pytest.mark.parametrize("scale", [0.5, 2.0])
    def test_resize_matches_dense(self, order, shape, scale):
        labels = self._stack(shape, seed=1)
        func = _func("Resize Labels (Nearest, SciPy)")
        params = {"scale_factor": scale, "dimension_order": order}

        expected = func(labels, **params)
        lazy = da.from_array(labels, chunks=(1,) * (len(shape) - 2) + (-1, -1))
        result = func(lazy, _source_filepath="x.zarr", **params)

        assert hasattr(result, "compute"), "lazy input must stay lazy"
        assert result.numblocks[0] > 1
        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(np.asarray(result.compute()), expected)

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"is_half_body": True, "cut_axis": 0},
        ],
        ids=["full", "half-body"],
    )
    def test_subdivide_matches_dense_with_empty_frames(self, params):
        """Frames 0 and 3 are empty; with one frame per block, each is a
        Dask block on its own, and must come back in the stack's dtype."""
        labels = self._stack((6, 8, 32, 32), seed=2, empty=(0, 3))
        func = _func("Subdivide Labels into 3 Layers")
        params = {**params, "dimension_order": "TZYX"}

        expected = func(labels, **params)
        lazy = da.from_array(labels, chunks=(1, -1, -1, -1))
        result = func(lazy, _source_filepath="x.zarr", **params)

        assert hasattr(result, "compute")
        assert result.numblocks[0] == 6
        assert result.dtype == expected.dtype
        computed = np.asarray(result.compute())
        assert computed.dtype == expected.dtype
        np.testing.assert_array_equal(computed, expected)

    def test_subdivide_offset_is_the_stacks_on_a_lazy_input(self):
        """A block holding only small labels must still offset its shells
        by the stack's maximum, not its own."""
        labels = np.zeros((4, 6, 24, 24), dtype=np.uint16)
        labels[0, 1:5, 4:20, 4:20] = 1
        labels[3, 1:5, 4:20, 4:20] = 9
        lazy = da.from_array(labels, chunks=(1, -1, -1, -1))

        result = _func("Subdivide Labels into 3 Layers")(
            lazy, _source_filepath="x.zarr", dimension_order="TZYX"
        ).compute()

        assert set(np.unique(result[0]).tolist()) == {0, 1, 1 + 9, 1 + 18}

    @pytest.mark.parametrize(
        "name",
        ["Resize Labels (Nearest, SciPy)", "Subdivide Labels into 3 Layers"],
    )
    def test_an_unresolvable_order_is_refused_before_reading(self, name):
        """Refusing "Auto" after reading the stack would mean reading a
        52 GB stack only to report a setting."""

        def unreadable(block):
            raise AssertionError("pixels were read")

        lazy = da.map_blocks(
            unreadable,
            da.zeros((4, 6, 16, 16), dtype=np.uint16, chunks=1),
            dtype=np.uint16,
            meta=np.empty((0, 0, 0, 0), dtype=np.uint16),
        )
        params = {"scale_factor": 0.5} if name.startswith("Resize") else {}
        with pytest.raises(ValueError, match="dimension order"):
            _func(name)(
                lazy, _source_filepath="x.zarr", dimension_order="Auto", **params
            )

    def test_a_non_leading_channel_stays_correct(self):
        """ZCYX: C is independent but not leading, so blocks cannot be cut
        on it -- the dense path runs, and must still match."""
        labels = self._stack((6, 3, 32, 32), seed=3)
        func = _func("Resize Labels (Nearest, SciPy)")
        params = {"scale_factor": 0.5, "dimension_order": "ZCYX"}
        lazy = da.from_array(labels, chunks=(1, 1, -1, -1))
        result = func(lazy, _source_filepath="x.zarr", **params)
        np.testing.assert_array_equal(
            np.asarray(result), func(labels, **params)
        )

    @pytest.mark.parametrize(
        "name",
        ["Resize Labels (Nearest, SciPy)", "Subdivide Labels into 3 Layers"],
    )
    def test_worker_sees_it_as_lazy_capable(self, name):
        assert "_source_filepath" in inspect.signature(_func(name)).parameters

    @pytest.mark.parametrize(
        "name,params",
        [
            ("Resize Labels (Nearest, SciPy)", {"scale_factor": 0.5}),
            ("Subdivide Labels into 3 Layers", {}),
        ],
    )
    def test_worker_streams_it(self, tmp_path, name, params):
        labels = self._stack((24, 8, 256, 256), seed=4)
        params = {**params, "dimension_order": "TZYX"}

        got, peak = TestWorkerStreamsRemaps._process(
            tmp_path, name, labels, "TZYX", params
        )

        np.testing.assert_array_equal(got, _func(name)(labels, **params))
        # Looser than the 0.3x elsewhere, for a measured reason: below the
        # 64 MB cap _block_chunks sizes a block at total/8, and a zoom holds
        # ~3 block-sized temporaries, so at test size the peak is ~0.5x and
        # scales with the stack until the cap.  Dense is >= 2x (input +
        # output + temporaries), which this still fails loudly.
        assert (
            peak < labels.nbytes * 0.75
        ), f"peak {peak/1e6:.1f} MB vs dense {labels.nbytes/1e6:.1f} MB"
