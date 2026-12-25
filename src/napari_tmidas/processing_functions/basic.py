# processing_functions/basic.py
"""
Basic image processing functions
"""
import concurrent.futures
import contextlib
import inspect
import json
import os
import shutil
import threading
import traceback
import warnings
from pathlib import Path

import numpy as np

from napari_tmidas._registry import BatchProcessingRegistry
from napari_tmidas.processing_functions._chunked import (
    _is_lazy,
    chunked,
    lazy_capable,
)
from napari_tmidas.processing_functions.ome_output_utils import (
    _extract_source_physical_scale,
)

# Lazy imports for optional heavy dependencies
try:
    import dask.array as da

    _HAS_DASK = True
except ImportError:
    da = None
    _HAS_DASK = False

try:
    import tifffile

    _HAS_TIFFFILE = True
except ImportError:
    tifffile = None
    _HAS_TIFFFILE = False


# ============================================================================
# Helper functions for timepoint sorting
# ============================================================================


def _read_zarr_root_attrs(image_path, root=None):
    """Read Zarr root attributes from v2 (.zattrs) and v3 (zarr.json)."""
    attrs = {}

    if root is not None and hasattr(root, "attrs"):
        with contextlib.suppress(TypeError, ValueError):
            attrs.update(dict(root.attrs))

    zattrs_path = os.path.join(image_path, ".zattrs")
    if os.path.exists(zattrs_path):
        try:
            with open(zattrs_path) as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                attrs.update(loaded)
        except (OSError, json.JSONDecodeError):
            pass

    zarr_json_path = os.path.join(image_path, "zarr.json")
    if os.path.exists(zarr_json_path):
        try:
            with open(zarr_json_path) as f:
                loaded = json.load(f)
            zarr_attrs = (
                loaded.get("attributes", {}) if isinstance(loaded, dict) else {}
            )
            if isinstance(zarr_attrs, dict):
                attrs.update(zarr_attrs)
        except (OSError, json.JSONDecodeError):
            pass

    return attrs


def _get_ome_multiscales(attrs):
    """Return multiscales from either root attrs or nested OME attrs."""
    multiscales = attrs.get("multiscales", [])
    if isinstance(multiscales, list) and multiscales:
        return multiscales

    ome = attrs.get("ome")
    if isinstance(ome, dict):
        ome_multiscales = ome.get("multiscales", [])
        if isinstance(ome_multiscales, list) and ome_multiscales:
            return ome_multiscales

    return []


def _resolve_dataset_path(root, preferred_path=None):
    """Resolve first available dataset path, supporting both 0 and s0 naming."""
    candidates = []
    if preferred_path:
        candidates.append(preferred_path)
    candidates.extend(["0", "s0", "data"])

    for candidate in candidates:
        try:
            root[candidate]
            return candidate
        except Exception:  # noqa: BLE001 - not a readable dataset, try the next candidate
            continue

    if hasattr(root, "arrays"):
        arrays_list = list(root.arrays())
        if arrays_list:
            return arrays_list[0][0]

    return None


def get_timepoint_count(image_path):
    """
    Read image metadata and determine the number of timepoints without loading image data.

    Parameters
    ----------
    image_path : str or Path
        Path to the image file

    Returns
    -------
    int or None
        Number of timepoints, or None if unable to determine
    """
    image_path = str(image_path)

    # Handle OME-Zarr (directory stores) without requiring tifffile.
    if image_path.lower().endswith(".zarr") or (
        os.path.isdir(image_path)
        and os.path.exists(os.path.join(image_path, ".zattrs"))
    ):
        try:
            import zarr

            root = zarr.open(image_path, mode="r")
            attrs = _read_zarr_root_attrs(image_path, root=root)
            multiscales = _get_ome_multiscales(attrs)
            if multiscales:
                ms = multiscales[0]
                axes = ms.get("axes", [])
                datasets = ms.get("datasets", [])

                t_axis = None
                for i, axis in enumerate(axes):
                    if isinstance(axis, dict):
                        axis_name = axis.get("name", "").lower()
                        axis_type = axis.get("type", "").lower()
                    else:
                        axis_name = str(axis).lower()
                        axis_type = ""

                    if axis_name in {"t", "time"} or axis_type == "time":
                        t_axis = i
                        break

                path = datasets[0].get("path") if datasets else None
                path = _resolve_dataset_path(root, path)
                if path is None:
                    return 1
                arr = root[path]

                if t_axis is not None and t_axis < len(arr.shape):
                    return int(arr.shape[t_axis])

                # OME metadata present but no time axis declared.
                return 1

            # Non-OME zarr fallback: inspect top-level array shape.
            arr = None
            if hasattr(root, "shape"):
                arr = root
            elif hasattr(root, "arrays"):
                arrays_list = list(root.arrays())
                if arrays_list:
                    arr = arrays_list[0][1]

            if arr is not None and len(arr.shape) >= 1:
                # Conservative fallback for unknown axis semantics.
                return int(arr.shape[0]) if arr.shape[0] > 1 else 1

            return 1

        except (ValueError, TypeError, OSError, KeyError, json.JSONDecodeError) as e:
            print(f"Warning: Could not read zarr metadata for {image_path}: {e}")
            return None

    if not _HAS_TIFFFILE:
        print("Warning: tifffile not available, cannot determine timepoints")
        return 1

    try:
        with tifffile.TiffFile(image_path) as tif:
            # Get shape from metadata without loading the image data
            if len(tif.series) > 0:
                series = tif.series[0]
                shape = series.shape
                axes = series.axes

                # Check if axes information is available
                if "T" in axes:
                    t_idx = axes.index("T")
                    if t_idx < len(shape):
                        return shape[t_idx]

            # Fallback: get shape from first page
            if len(tif.pages) > 0:
                # Check ImageJ metadata for axis information
                if hasattr(tif, "imagej_metadata") and tif.imagej_metadata:
                    metadata = tif.imagej_metadata
                    if "frames" in metadata:
                        return metadata["frames"]

                # For multi-page TIFF, infer from structure
                num_pages = len(tif.pages)

                # If no explicit T axis found, assume single timepoint
                if num_pages == 1:
                    return 1  # Single timepoint

                # If we can't determine, assume single timepoint
                return 1

    except (OSError, ValueError, AttributeError) as e:
        print(f"Warning: Could not read {image_path}: {e}")
        return None

    return None


def sort_files_by_timepoints(
    file_list: list[str], output_folder: str
) -> dict[int, list[str]]:
    """
    Sort a list of image files into timepoint subfolders.

    Parameters
    ----------
    file_list : List[str]
        List of image file paths to sort
    output_folder : str
        Base output folder where timepoint subfolders will be created

    Returns
    -------
    Dict[int, List[str]]
        Dictionary mapping timepoint counts to lists of sorted file paths
        Format: {num_timepoints: [file_path1, file_path2, ...]}
    """
    output_folder = Path(output_folder)
    timepoint_map = {}

    print(f"\n{'='*60}")
    print("SORTING FILES BY TIMEPOINTS")
    print(f"{'='*60}")

    for img_path in file_list:
        print(f"Processing: {Path(img_path).name}...", end=" ")

        # Get timepoint count
        num_timepoints = get_timepoint_count(img_path)

        if num_timepoints is None:
            print("SKIPPED (could not determine timepoints)")
            continue

        # Create output folder for this timepoint count
        timepoint_folder = output_folder / f"T{num_timepoints}"
        timepoint_folder.mkdir(parents=True, exist_ok=True)

        # Copy the file/folder
        dest_path = timepoint_folder / Path(img_path).name

        try:
            if os.path.isdir(img_path):
                if dest_path.exists():
                    shutil.rmtree(dest_path)
                shutil.copytree(img_path, dest_path)
            else:
                shutil.copy2(img_path, dest_path)
            print(f"COPIED to T{num_timepoints}/")

            # Add to map
            if num_timepoints not in timepoint_map:
                timepoint_map[num_timepoints] = []
            timepoint_map[num_timepoints].append(str(dest_path))

        except OSError as e:
            print(f"ERROR: {e}")

    # Print summary
    print(f"\n{'='*60}")
    print("SORTING COMPLETE")
    print(f"{'='*60}")
    for timepoints, files in sorted(timepoint_map.items()):
        print(f"T{timepoints}: {len(files)} files")
    print(f"{'='*60}\n")

    return timepoint_map


# ============================================================================
# Basic processing functions
# ============================================================================


def _to_array(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data)
    if arr.ndim == 0:
        raise ValueError("Label images must have at least one dimension")
    return arr


def _nonzero_bounds(arr: np.ndarray) -> list[tuple[int, int]]:
    if not np.any(arr):
        return [(0, size) for size in arr.shape]

    bounds: list[tuple[int, int]] = []
    dims = range(arr.ndim)
    for axis in dims:
        reduction_axes = tuple(i for i in dims if i != axis)
        axis_any = np.any(arr, axis=reduction_axes)
        nonzero_idx = np.flatnonzero(axis_any)
        if nonzero_idx.size == 0:
            bounds.append((0, arr.shape[axis]))
        else:
            bounds.append((int(nonzero_idx[0]), int(nonzero_idx[-1]) + 1))
    return bounds


def _match_ndim(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    # np.squeeze and indexing dispatch to Dask, so a lazy candidate stays
    # lazy; np.asarray would read it whole.
    result = candidate if _is_lazy(candidate) else np.asarray(candidate)
    if result.ndim > reference.ndim:
        axes = [idx for idx, size in enumerate(result.shape) if size == 1]
        while axes and result.ndim > reference.ndim:
            result = np.squeeze(result, axis=axes.pop())
    if result.ndim > reference.ndim:
        raise ValueError(
            "Unable to align label images with differing numbers of non-singleton dimensions"
        )
    while result.ndim < reference.ndim:
        result = result[np.newaxis, ...]
    return result


def _align_candidate(
    reference: np.ndarray, candidate: np.ndarray
) -> np.ndarray:
    candidate = _match_ndim(reference, candidate)
    if candidate.shape == reference.shape:
        return candidate

    aligned = np.zeros_like(reference)
    if not np.any(candidate):
        return aligned

    ref_bounds = _nonzero_bounds(reference)
    cand_bounds = _nonzero_bounds(candidate)

    shifts: list[int] = []
    for axis in range(reference.ndim):
        ref_min, ref_max = ref_bounds[axis]
        cand_min, cand_max = cand_bounds[axis]
        ref_center = (ref_min + ref_max) / 2.0
        cand_center = (cand_min + cand_max) / 2.0
        shifts.append(int(round(ref_center - cand_center)))

    target_slices: list[slice] = []
    source_slices: list[slice] = []
    for axis, shift in enumerate(shifts):
        ref_len = reference.shape[axis]
        cand_len = candidate.shape[axis]
        ref_start = max(0, shift)
        cand_start = max(0, -shift)
        length = min(ref_len - ref_start, cand_len - cand_start)
        if length <= 0:
            return aligned
        target_slices.append(slice(ref_start, ref_start + length))
        source_slices.append(slice(cand_start, cand_start + length))

    aligned[tuple(target_slices)] = candidate[tuple(source_slices)]
    return aligned


@BatchProcessingRegistry.register(
    name="Labels to Binary",
    suffix="_binary",
    description="Convert a label image to a binary mask (255 for non-zero, 0 otherwise)",
    parameters={},
)
@chunked(trailing_whole=2)
def labels_to_binary(image: np.ndarray) -> np.ndarray:
    """Turn a label image into a binary mask.

    Parameters
    ----------
    image : np.ndarray
        Label image of any dimensionality.

    Returns
    -------
    np.ndarray
        ``uint8`` mask of the same shape: 255 where ``image`` is non-zero.

    Notes
    -----
    Every pixel/voxel with a non-zero label becomes 255 and background (0)
    stays 0. The output is 8-bit, with the input's shape. Each pixel is
    converted on its own, so the dimension order doesn't matter.

    All labels become one foreground, so objects that touch can no longer be
    told apart. **Binary to Labels** numbers the connected regions again.
    """
    arr = _to_array(image)
    result = np.zeros(arr.shape, dtype=np.uint8)
    np.copyto(result, 255, where=arr != 0)
    return result


@BatchProcessingRegistry.register(
    name="Invert Binary Labels",
    suffix="_inverted",
    description="Invert a binary label image (non-zero becomes 0, zero becomes 255)",
    parameters={},
)
@chunked(trailing_whole=2)
def invert_binary_labels(image: np.ndarray) -> np.ndarray:
    """Swap foreground and background of a binary or label image.

    Parameters
    ----------
    image : np.ndarray
        Binary mask or label image of any dimensionality.

    Returns
    -------
    np.ndarray
        ``uint8`` mask of the same shape: 255 where ``image`` is zero.

    Notes
    -----
    Background (0) becomes 255 and every non-zero pixel/voxel becomes 0,
    whatever its value. The output is 8-bit, with the input's shape. Each
    pixel is converted on its own, so the dimension order doesn't matter.

    On a label image this gives the space between the objects as one mask.
    The label IDs are lost: inverting twice gives the mask that **Labels to
    Binary** makes, not the original labels.
    """
    arr = _to_array(image)
    result = np.zeros(arr.shape, dtype=np.uint8)
    np.copyto(result, 255, where=arr == 0)
    return result


@BatchProcessingRegistry.register(
    name="Filter Label by ID",
    suffix="_filtered",
    description="Keep only the specified label ID, set all other labels to background (0)",
    parameters={
        "label_id": {
            "type": int,
            "default": 1,
            "min": 1,
            "description": "Label ID to keep (all others become background)",
        }
    },
)
@chunked(trailing_whole=2)
def filter_label_by_id(image: np.ndarray, label_id: int = 1) -> np.ndarray:
    """
    Filter a label image to keep only the specified label ID.
    All other label IDs are set to background (0).

    Parameters
    ----------
    image : np.ndarray
        Input label image
    label_id : int
        The label ID to keep (default: 1)

    Returns
    -------
    np.ndarray
        Filtered label image with only the specified label ID preserved

    Notes
    -----
    Pixels/voxels whose value is ``label_id`` keep it; everything else
    becomes 0. The data type and shape stay the same. Each pixel is checked
    on its own, so the dimension order doesn't matter, and in a time series
    the label is kept in every timepoint: with tracked labels, whose ID stays
    the same over time, this extracts one track.

    If no pixel has the ID, the output is empty (all 0) and is still saved.
    Hover over an object in napari to see its ID.
    """
    arr = _to_array(image)
    result = np.where(arr == label_id, arr, 0).astype(arr.dtype)
    return result


@BatchProcessingRegistry.register(
    name="Mirror Labels",
    suffix="_mirrored",
    description="Mirror labels at their largest slice area along an axis, keeping original image shape",
    parameters={
        "axis": {
            "type": int,
            "default": 0,
            "description": "Axis along which to mirror the labels",
        }
    },
)
@lazy_capable
def mirror_labels(image: np.ndarray, axis: int = 0) -> np.ndarray:
    """Reflect a label image at its slice with the largest area.

    Parameters
    ----------
    image : np.ndarray
        Label image with at least one dimension.
    axis : int
        Array axis to mirror along; negative values count from the end.

    Returns
    -------
    np.ndarray
        The reflected labels, with IDs offset by the input's largest ID, in
        an array of the input's shape and data type.

    Notes
    -----
    1. **Find the mirror plane.** Count the non-zero pixels in each slice
       along ``axis`` (0 is the first axis, e.g. Z of a ZYX stack, but T of
       a TZYX stack). The slice with the most is the mirror plane; if
       several share the maximum, the first one.
    2. **Reflect.** Output slice *i* is input slice *2k - i*, where *k* is
       the mirror plane, so the stack is flipped about slice *k*, which
       stays in place. Output slices whose reflection falls outside the
       stack are empty.
    3. **Offset the IDs.** Every label is increased by the largest label ID
       in the input (with largest ID 3, label 1 becomes 4), so the mirrored
       labels don't clash with the original ones.

    The output contains only the reflected labels, not the original ones,
    and keeps the input's shape. An image without labels is returned
    unchanged.

    The offset is added in the input's data type: with 8-bit labels, IDs
    above 255 wrap around (200 + 200 gives 144). Use 16-bit or 32-bit labels
    if twice the largest ID doesn't fit in 255.
    """
    if _is_lazy(image):
        return _mirror_labels_lazy(image, axis)

    arr = _to_array(image)
    if arr.ndim == 0:
        raise ValueError("Cannot mirror a scalar")
    if not isinstance(axis, int):
        raise TypeError("axis must be an integer")
    if axis >= arr.ndim or axis < -arr.ndim:
        raise ValueError(
            f"Axis {axis} is out of bounds for an image with {arr.ndim} dimensions"
        )

    axis = axis % arr.ndim

    # Find the slice with the largest area (most non-zero pixels)
    reduction_axes = tuple(i for i in range(arr.ndim) if i != axis)
    slice_areas = np.sum(arr != 0, axis=reduction_axes, dtype=np.int64)

    if slice_areas.size == 0 or np.max(slice_areas) == 0:
        # No labels to mirror, return copy
        return arr.copy()

    # Find the index of the slice with maximum area
    max_area_idx = int(np.argmax(slice_areas))

    # Create result array (same shape as input)
    result = np.zeros_like(arr)

    # Get max label value for offset
    max_label = int(np.max(arr)) if arr.size else 0

    # Mirror labels from the max_area_idx position
    for i in range(arr.shape[axis]):
        # Calculate the mirrored position relative to max_area_idx
        mirrored_i = 2 * max_area_idx - i

        # Create slicers for current position i and mirrored position
        slicer_i = [slice(None)] * arr.ndim
        slicer_i[axis] = i
        slicer_i = tuple(slicer_i)

        # If mirrored position is within bounds, copy and offset the labels
        if 0 <= mirrored_i < arr.shape[axis]:
            slicer_mirrored = [slice(None)] * arr.ndim
            slicer_mirrored[axis] = mirrored_i
            slicer_mirrored = tuple(slicer_mirrored)

            # Copy mirrored slice with offset labels
            mirrored_slice = arr[slicer_mirrored]
            result[slicer_i] = np.where(
                mirrored_slice != 0, mirrored_slice + max_label, 0
            )

    return result.astype(arr.dtype, copy=False)


def _mirror_labels_lazy(arr, axis: int):
    """
    `mirror_labels` for a Dask input, without materialising the stack.

    Mirroring looks global but is not: output slice ``i`` is input slice
    ``2k - i`` (``k`` being the largest-area slice) with every label offset
    by the global maximum.  So the only whole-stack quantities are the
    per-slice areas and that maximum -- two reductions computed in one pass
    -- and the output itself is an index remap along a single axis.

    The remap is assembled as zeros + reversed slice + zeros rather than
    with ``da.take``: an out-of-order index makes Dask emit one chunk per
    index, while a ``[::-1]`` slice keeps the input's chunking.
    """
    if arr.ndim == 0:
        raise ValueError("Cannot mirror a scalar")
    if not isinstance(axis, int):
        raise TypeError("axis must be an integer")
    if axis >= arr.ndim or axis < -arr.ndim:
        raise ValueError(
            f"Axis {axis} is out of bounds for an image with {arr.ndim} dimensions"
        )
    axis = axis % arr.ndim

    if arr.size == 0:
        return arr

    reduction_axes = tuple(i for i in range(arr.ndim) if i != axis)
    slice_areas, max_label = da.compute(
        (arr != 0).sum(axis=reduction_axes, dtype=np.int64), arr.max()
    )
    if slice_areas.max() == 0:
        # Nothing to mirror.  A Dask array is never written through, so the
        # dense path's defensive copy has no counterpart here.
        return arr

    n = arr.shape[axis]
    k = int(np.argmax(slice_areas))
    # Output positions whose mirror 2k - i lands inside the array.
    lo, hi = max(0, 2 * k - n + 1), min(n - 1, 2 * k)

    def take(start, stop):
        index = [slice(None)] * arr.ndim
        index[axis] = slice(start, stop)
        return arr[tuple(index)]

    # Input slices 2k-hi .. 2k-lo, reversed, fill output positions lo .. hi.
    mirrored = take(2 * k - hi, 2 * k - lo + 1)
    index = [slice(None)] * arr.ndim
    index[axis] = slice(None, None, -1)
    mirrored = mirrored[tuple(index)]

    # Same arithmetic as the dense path: the offset is added in the label
    # dtype, so an overflow wraps identically.
    zero = np.zeros((), dtype=arr.dtype)
    mirrored = da.where(
        mirrored != 0, mirrored + arr.dtype.type(max_label), zero
    ).astype(arr.dtype, copy=False)

    def zeros(length):
        shape = list(arr.shape)
        shape[axis] = length
        chunks = list(arr.chunks)
        # Chunked like the input along `axis` too: one (length,) block would
        # materialise every zero slice at once when it is written.
        chunks[axis] = min(length, arr.chunksize[axis])
        return da.zeros(tuple(shape), dtype=arr.dtype, chunks=tuple(chunks))

    parts = [zeros(lo)] if lo > 0 else []
    parts.append(mirrored)
    if hi < n - 1:
        parts.append(zeros(n - 1 - hi))
    return da.concatenate(parts, axis=axis) if len(parts) > 1 else mirrored


def _open_paired_labels(path: str, like):
    """
    Open the paired label file of `intersect_label_images` without reading
    it whole where the format allows: ``.npy`` memory-mapped, TIFF page-wise
    (above the worker's lazy-TIFF threshold, as for the primary).  Anything
    else, and small TIFFs, are read densely -- the same rule the worker
    applies to the primary input.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        mapped = np.load(path, mmap_mode="r")
        chunks = like.chunks if mapped.shape == like.shape else "auto"
        return da.from_array(mapped, chunks=chunks)
    if _HAS_TIFFFILE and ext in {".tif", ".tiff"}:
        from napari_tmidas._file_selector import _lazy_load_tiff

        lazy = _lazy_load_tiff(path)
        return lazy if lazy is not None else tifffile.imread(path)

    from skimage.io import imread

    return imread(path)


@BatchProcessingRegistry.register(
    name="Intersect Label Images",
    suffix="_intersected",
    description="Compute the voxel-wise intersection of paired label images identified by suffix",
    parameters={
        "primary_suffix": {
            "type": str,
            "default": "_a.tif",
            "description": "Suffix (including extension) of the primary label image",
        },
        "secondary_suffix": {
            "type": str,
            "default": "_b.tif",
            "description": "Suffix (including extension) of the paired label image",
        },
    },
)
def intersect_label_images(
    image: np.ndarray,
    primary_suffix: str = "_a.tif",
    secondary_suffix: str = "_b.tif",
    _source_filepath: str | None = None,
) -> np.ndarray:
    """Return the intersection of two paired label images.

    The function expects two label files that share a base name but differ by suffix.
    When overlap occurs, the label IDs from the primary image are retained anywhere both
    volumes contain non-zero voxels. Each pair is processed exactly once by treating the
    file with ``primary_suffix`` as the active entry point; secondary label files are
    skipped and left unchanged.

    ``_source_filepath`` is passed by the batch worker.  It names the current
    file directly, and declaring it is also what lets the worker hand over a
    lazy input: a lazy primary is intersected with a lazily opened pair voxel
    by voxel, so neither stack is read whole.  It is a plain parameter rather
    than ``@lazy_capable``, which would strip it before the body sees it.

    Notes
    -----
    Works on pairs of label files in the same folder that share a base name,
    e.g. ``cell01_a.tif`` and ``cell01_b.tif`` with the default suffixes.
    The suffixes include the file extension.

    1. **Pick the pairs.** Only files ending with ``primary_suffix`` are
       processed. Files ending with ``secondary_suffix`` are skipped with a
       warning and give no output. Any other selected file is an error, and
       so is a primary file whose pair is missing.
    2. **Intersect.** The output keeps the primary image's label IDs where
       both images are non-zero, and is 0 everywhere else. The secondary
       image only acts as a mask: its IDs are not used. A primary label that
       partly overlaps is cut to the overlap; one that doesn't overlap
       disappears.
    3. **Data type.** The output has the larger of the two data types, e.g.
       16-bit for an 8-bit and a 16-bit image.

    The two images normally have the same shape. If not, axes of size 1 are
    dropped or added to match the number of dimensions. If the shapes still
    differ, the secondary image is shifted so that the centre of its
    non-zero content lies on the centre of the primary's, then cropped or
    padded to the primary's shape. Check the result in that case: centring
    the content is not image registration.
    """

    if not primary_suffix or not secondary_suffix:
        raise ValueError(
            "Both primary_suffix and secondary_suffix must be provided"
        )

    def _load_label_file(path: str) -> np.ndarray:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".npy":
            return np.load(path)
        if _HAS_TIFFFILE and ext in {".tif", ".tiff", ".ome.tif", ".ome.tiff"}:
            return tifffile.imread(path)

        try:
            from skimage.io import imread
        except (
            ImportError
        ) as exc:  # pragma: no cover - optional dependency path
            raise ImportError(
                "Install 'tifffile' or 'scikit-image' to load paired label images"
            ) from exc

        return imread(path)

    current_file = _source_filepath
    if current_file is None:
        # Direct calls (outside the worker) name the file in a caller's
        # local `filepath`.
        for frame_info in inspect.stack():
            frame_locals = frame_info.frame.f_locals
            if "filepath" in frame_locals:
                current_file = frame_locals["filepath"]
                break

    if current_file is None:
        raise ValueError(
            "Could not determine current file path for paired label lookup"
        )

    current_file = os.fspath(current_file)
    folder_path = os.path.dirname(current_file)
    filename = os.path.basename(current_file)

    if filename.endswith(primary_suffix):
        base_name = filename[: -len(primary_suffix)]
        paired_suffix = secondary_suffix
    elif filename.endswith(secondary_suffix):
        warnings.warn(
            (
                f"Skipping secondary label image '{filename}'; only files ending with "
                f"'{primary_suffix}' are processed by the 'Intersect Label Images' function."
            ),
            stacklevel=2,
        )
        return None
    else:
        raise ValueError(
            f"Filename '{filename}' does not end with either '{primary_suffix}' or '{secondary_suffix}'"
        )

    paired_name = base_name + paired_suffix
    paired_path = os.path.abspath(os.path.join(folder_path, paired_name))

    if not os.path.exists(paired_path):
        raise FileNotFoundError(f"Paired label image not found: {paired_path}")

    if _is_lazy(image):
        if image.ndim == 0:
            raise ValueError("Label images must have at least one dimension")
        paired = _match_ndim(image, _open_paired_labels(paired_path, image))
        if paired.shape == image.shape:
            # The usual case, and purely per voxel.  Same values and dtype as
            # the dense copyto below: primary IDs where both are non-zero.
            result_dtype = np.promote_types(image.dtype, paired.dtype)
            overlap = (image != 0) & (paired != 0)
            return da.where(
                overlap,
                image.astype(result_dtype, copy=False),
                np.zeros((), dtype=result_dtype),
            )
        # Differing shapes are aligned by object centres (_align_candidate),
        # which needs both arrays whole.  Rare enough to stay dense.
        current_array = _to_array(image)
        paired_array = _to_array(paired)
    else:
        current_array = _to_array(image)
        paired_array = _to_array(_load_label_file(paired_path))

    paired_aligned = _align_candidate(current_array, paired_array)

    overlap_mask = (current_array != 0) & (paired_aligned != 0)
    if not np.any(overlap_mask):
        result_dtype = np.promote_types(
            current_array.dtype, paired_aligned.dtype
        )
        return np.zeros(current_array.shape, dtype=result_dtype)

    result_dtype = np.promote_types(current_array.dtype, paired_aligned.dtype)
    result = np.zeros(current_array.shape, dtype=result_dtype)
    np.copyto(
        result,
        current_array.astype(result_dtype, copy=False),
        where=overlap_mask,
    )

    return result


@BatchProcessingRegistry.register(
    name="Keep Slice Range by Area",
    suffix="_area_range",
    description="Zero out label content outside the min/max area slice range (preserves image shape for alignment)",
    parameters={
        "axis": {
            "type": int,
            "default": 0,
            "description": "Axis index representing the slice dimension (negative values count from the end)",
        }
    },
)
@lazy_capable
def keep_slice_range_by_area(image: np.ndarray, axis: int = 0) -> np.ndarray:
    """Keep label content only between the minimum-area and maximum-area slices (inclusive).

    The per-slice area is measured as the number of non-zero pixels in the slice. When all slices
    share the same area, the original volume is returned unchanged. This function preserves the
    original image dimensions but zeros out label content outside the detected range, ensuring
    alignment with corresponding image data is maintained.

    Parameters
    ----------
    image:
        3D (or higher dimensional) label image as a NumPy array.
    axis:
        Axis index corresponding to the slice dimension that should be evaluated.

    Returns
    -------
    numpy.ndarray
        Volume with the same shape as input, but with label content zeroed outside the
        minimum and maximum area slice range (inclusive).

    Notes
    -----
    1. **Measure.** Count the non-zero pixels in each slice along ``axis``
       (0 is the first axis, e.g. Z of a ZYX stack). Empty slices have area
       0.
    2. **Find the range.** Find the slice with the smallest area and the
       slice with the largest. If several slices share the smallest (or
       largest) area, the first one counts.
    3. **Trim.** Keep the slices between the two, both included, and set
       every other slice to 0. The image keeps its shape, so it still lines
       up with the intensity image.

    If all slices have the same area, the image is returned unchanged. The
    input needs at least 3 dimensions.

    Which part is kept depends on where the first smallest slice is, so
    check the result. Examples, with the area of each slice:

    | Slice areas | Smallest, largest | Slices kept |
    |---|---|---|
    | 0 0 0 1 2 4 2 1 0 0 | slice 0, slice 5 | 0 to 5: the object up to its largest slice |
    | 3 4 6 8 5 2 | slice 5, slice 3 | 3 to 5: from the largest slice on |

    When empty slices lie before the object, as in the first example, the
    smallest area is the first empty slice, and the function keeps the
    object from its start up to its largest slice.
    """

    if image.ndim < 3:
        raise ValueError(
            "Slice range trimming requires an array with at least 3 dimensions"
        )
    if not isinstance(axis, int):
        raise TypeError("axis must be provided as an integer")
    if axis >= image.ndim or axis < -image.ndim:
        raise ValueError(
            f"Axis {axis} is out of bounds for an image with {image.ndim} dimensions"
        )

    axis = axis % image.ndim

    if image.shape[axis] == 0:
        raise ValueError(
            "Cannot determine slice range on an axis with zero length"
        )

    lazy = _is_lazy(image)
    reduction_axes = tuple(i for i in range(image.ndim) if i != axis)
    # Count non-zero pixels per slice to determine occupied area per slice.
    # On a Dask input this is the only whole-stack pass: the areas are one
    # number per slice, and everything after them is a per-slice mask.
    slice_areas = (image != 0).sum(axis=reduction_axes, dtype=np.int64)
    if lazy:
        slice_areas = slice_areas.compute()

    if slice_areas.size == 0 or slice_areas.min() == slice_areas.max():
        # A Dask array is never written through, so it needs no copy.
        return image if lazy else image.copy()

    min_idx = int(np.argmin(slice_areas))
    max_idx = int(np.argmax(slice_areas))

    start = min(min_idx, max_idx)
    end = max(min_idx, max_idx)

    if lazy:
        keep = np.zeros(image.shape[axis], dtype=bool)
        keep[start : end + 1] = True
        keep = keep.reshape(
            [-1 if i == axis else 1 for i in range(image.ndim)]
        )
        return da.where(keep, image, np.zeros((), dtype=image.dtype))

    # Create a copy of the full image to preserve shape
    result = image.copy()

    # Zero out slices before the start
    if start > 0:
        before_slicer = [slice(None)] * image.ndim
        before_slicer[axis] = slice(0, start)
        result[tuple(before_slicer)] = 0

    # Zero out slices after the end
    if end < image.shape[axis] - 1:
        after_slicer = [slice(None)] * image.ndim
        after_slicer[axis] = slice(end + 1, None)
        result[tuple(after_slicer)] = 0

    return result


@BatchProcessingRegistry.register(
    name="Gamma Correction",
    suffix="_gamma",
    description="Apply gamma correction to the image (>1: enhance bright regions, <1: enhance dark regions). For multichannel images, select which channel(s) to process.",
    parameters={
        "gamma": {
            "type": float,
            "default": 1.0,
            "min": 0.1,
            "max": 10.0,
            "description": "Gamma correction factor",
        },
        "channel": {
            "type": str,
            "default": "all",
            "widget_type": "channel_selector",
            "description": "Select which channel to process (automatically detected from multichannel images)",
        },
    },
)
@chunked(trailing_whole=2)
def gamma_correction(image: np.ndarray, gamma: float = 1.0, channel: str = "all") -> np.ndarray:
    """
    Apply gamma correction to the image
    """
    # Determine maximum value based on dtype
    max_val = (
        np.iinfo(image.dtype).max
        if np.issubdtype(image.dtype, np.integer)
        else 1.0
    )

    # Process one YX plane at a time, reusing a single float32 scratch buffer.
    # The naive chain (astype → divide → power → multiply → clip → astype)
    # holds five full-size temporaries at once; on a large stack that is the
    # difference between running and being OOM-killed.
    result = np.empty(image.shape, dtype=image.dtype)
    leading = image.shape[:-2] if image.ndim > 2 else ()
    scratch = np.empty(image.shape[-2:] if image.ndim >= 2 else image.shape,
                       dtype=np.float32)

    for index in (np.ndindex(*leading) if leading else [()]):
        np.divide(image[index], max_val, out=scratch, casting="unsafe")
        np.power(scratch, gamma, out=scratch)
        np.multiply(scratch, max_val, out=scratch)
        np.clip(scratch, 0, max_val, out=scratch)
        result[index] = scratch

    return result


@BatchProcessingRegistry.register(
    name="Max Z Projection",
    suffix="_max_z",
    description="Maximum intensity projection along the z-axis. For multichannel images, select which channel(s) to process.",
    parameters={
        "channel": {
            "type": str,
            "default": "all",
            "widget_type": "channel_selector",
            "description": "Select which channel to process (automatically detected from multichannel images)",
        },
    },
)
@lazy_capable
def max_z_projection(image: np.ndarray, channel: str = "all") -> np.ndarray:
    """
    Maximum intensity projection along the z-axis
    """
    # A maximum is unchanged by scaling into [0, 1] and back, so project
    # directly: the round trip through float32 cost a full-size copy of the
    # stack (4x for uint8) plus three more temporaries, and could shift
    # values by one unit for wide integer ranges that float32 cannot hold.
    return np.max(image, axis=0)


@BatchProcessingRegistry.register(
    name="Max Z Projection (TZYX)",
    suffix="_maxZ_tzyx",
    description="Maximum intensity projection along the Z-axis for TZYX data. For multichannel images, select which channel(s) to process.",
    parameters={
        "channel": {
            "type": str,
            "default": "all",
            "widget_type": "channel_selector",
            "description": "Select which channel to process (automatically detected from multichannel images)",
        },
    },
)
@lazy_capable
def max_z_projection_tzyx(image: np.ndarray, channel: str = "all") -> np.ndarray:
    """
    Memory-efficient maximum intensity projection along the Z-axis for TZYX data.

    This function intelligently chooses the most memory-efficient approach
    based on the input data size and available system memory.

    Parameters:
    -----------
    image : numpy.ndarray
        Input 4D image with TZYX dimensions

    Returns:
    --------
    numpy.ndarray
        3D image with TYX dimensions after max projection
    """
    # Validate input dimensions
    if image.ndim != 4:
        raise ValueError(f"Expected 4D image (TZYX), got {image.ndim}D image")

    # A lazy input gets Dask's tree reduction over Z, which is bounded and
    # parallel; the hand-rolled loop below is the dense equivalent.
    if hasattr(image, "chunks") and hasattr(image, "compute"):
        return image.max(axis=1)

    # Get dimensions
    t_size, z_size, y_size, x_size = image.shape

    # For Z projection, we only need one Z plane in memory at a time
    # so we can process this plane by plane to minimize memory usage

    # Create output array with appropriate dimensions and same dtype
    result = np.zeros((t_size, y_size, x_size), dtype=image.dtype)

    # Process each time point separately to minimize memory usage
    for t in range(t_size):
        # If data type allows direct max, use it
        if np.issubdtype(image.dtype, np.integer) or np.issubdtype(
            image.dtype, np.floating
        ):
            # Process Z planes efficiently
            # Start with the first Z plane
            z_max = image[t, 0].copy()

            # Compare with each subsequent Z plane
            for z in range(1, z_size):
                # Use numpy's maximum function to update max values in-place
                np.maximum(z_max, image[t, z], out=z_max)

            # Store result for this time point
            result[t] = z_max
        else:
            # For unusual data types, fall back to numpy's max function
            result[t] = np.max(image[t], axis=0)

    return result


@BatchProcessingRegistry.register(
    name="Split Color Channels",
    suffix="_split",
    description="Splits the color channels of the image",
    parameters={
        "num_channels": {
            "type": int,
            "default": 3,
            "min": 2,
            "max": 4,
            "description": "Number of color channels in the image",
        },
        "time_steps": {
            "type": int,
            "default": 0,
            "min": 0,
            "max": 1000,
            "description": "Number of time steps - leave at 0 if: (1) not a time series, (2) using sort_by_timepoints, or (3) timepoints vary per image",
        },
        "output_format": {
            "type": str,
            "default": "python",
            "options": ["python", "fiji"],
            "description": "Output dimension order: python (standard) or fiji (ImageJ/Fiji compatible)",
        },
        "sort_by_timepoints": {
            "type": bool,
            "default": False,
            "description": "Auto-organize images by timepoint count into T1/, T10/, etc. subfolders (leave time_steps at 0 when using this)",
        },
    },
)
def split_channels(
    image: np.ndarray,
    num_channels: int = 3,
    time_steps: int = 0,
    output_format: str = "python",
    sort_by_timepoints: bool = False,
    _source_filepath: str | None = None,
) -> np.ndarray:
    """
    Split the image into separate channels based on the specified number of channels.
    Can handle various dimensional orderings including time series data.

    Args:
        image: Input image array (at least 3D: XYC or higher dimensions)
        num_channels: Number of channels in the image (default: 3)
        time_steps: Number of time steps if time series (default: 0, meaning not a time series)
        output_format: Dimension order format, either "python" (standard) or "fiji" (ImageJ compatible)
        sort_by_timepoints: If True, files are first organized into timepoint subfolders before splitting

    Returns:
        Stacked array of channels with shape (num_channels, ...)

    Note:
        When sort_by_timepoints is enabled:
        - Files are copied into T1/, T10/, T50/ etc. subfolders based on their timepoint count
        - The split operation then processes files within each timepoint subfolder
        - This is useful when your dataset contains images with varying timepoint counts
    """
    # Handle timepoint sorting if requested
    if sort_by_timepoints:
        # Get current file context from processing worker
        file_list = None
        output_folder = None

        for frame_info in inspect.stack():
            frame_locals = frame_info.frame.f_locals
            if "file_list" in frame_locals:
                file_list = frame_locals.get("file_list")
            if "output_folder" in frame_locals:
                output_folder = frame_locals.get("output_folder")

        # Check if we need to perform sorting (only on first file)
        # Use a module-level flag to track if sorting has been done for this batch
        if not hasattr(split_channels, "_timepoint_sorted_output"):
            split_channels._timepoint_sorted_output = None

        if (
            file_list
            and output_folder
            and split_channels._timepoint_sorted_output != output_folder
        ):
            print("\n" + "=" * 70)
            print("TIMEPOINT SORTING ENABLED")
            print("=" * 70)
            print(f"Input files: {len(file_list)}")
            print(f"Output folder: {output_folder}")

            # Sort files by timepoints
            sort_files_by_timepoints(file_list, output_folder)

            # Mark that we've sorted for this output folder
            split_channels._timepoint_sorted_output = output_folder

            print(
                "\nTimepoint subfolders created. Files will be split within each subfolder."
            )
            print("=" * 70 + "\n")

    # Validate input
    if image.ndim < 3:
        raise ValueError(
            "Input must be an array with at least 3 dimensions (XYC or higher)"
        )

    print(f"Image shape: {image.shape}")
    is_timelapse = time_steps > 0

    # Better heuristic: if we have 5+ dimensions, first dimension is likely T
    # even if time_steps=0 (e.g., when using sort_by_timepoints with varying timepoints)
    if (
        not is_timelapse
        and image.ndim >= 5
        and (
            image.shape[0] > 16
            or (1 < image.shape[0] <= 16 and image.shape[0] != num_channels)
        )
    ):
        # Check if first dimension could be time (typically has reasonable size, not 1-16 like channels)
        is_timelapse = True
        print(
            f"Auto-detected time dimension: T={image.shape[0]} (time_steps parameter was 0)"
        )

    is_3d = (
        image.ndim > 3
    )  # More than 3 dimensions likely means 3D + channels or time series

    # Find channel axis based on provided channel count
    channel_axis = None
    for axis, dim_size in enumerate(image.shape):
        if dim_size == num_channels:
            # Found a dimension matching the specified channel count
            channel_axis = axis
            # If we have multiple matching dimensions, prefer the one that's not likely spatial
            if (
                axis < image.ndim - 2
            ):  # Not one of the last two dimensions (likely spatial)
                break

    # If channel axis is not found with exact match, look for other possibilities
    if channel_axis is None:
        # Try to infer channel axis using heuristics
        ndim = image.ndim

        # Check dimensions for a small value (1-16) that could be channels
        for i, dim_size in enumerate(image.shape):
            # Skip dimensions that are likely spatial (Y,X) - typically the last two
            if i >= ndim - 2:
                continue
            # Skip first dimension if this is a time series
            if is_timelapse and i == 0:
                continue
            # A dimension with size 1-16 is likely channels
            if 1 <= dim_size <= 16:
                channel_axis = i
                break

        # If still not found, check even the spatial dimensions (for RGB images)
        if channel_axis is None and image.shape[-1] <= 16:
            channel_axis = ndim - 1

    if channel_axis is None:
        raise ValueError(
            f"Could not identify a channel axis. Please check if the number of channels ({num_channels}) "
            f"matches any dimension in your image shape {image.shape}"
        )

    print(f"Channel axis identified: {channel_axis}")

    # Generate dimensional understanding for better handling
    # Create axes string to understand dimension ordering
    axes = [""] * image.ndim

    # Assign channel axis
    axes[channel_axis] = "C"

    # Assign time axis if present
    if is_timelapse and 0 not in [
        channel_axis
    ]:  # If channel is not at position 0
        axes[0] = "T"

    # Assign remaining spatial dimensions
    remaining_dims = [i for i in range(image.ndim) if axes[i] == ""]
    spatial_axes = []
    if is_3d and len(remaining_dims) > 2:
        # We have Z dimension
        spatial_axes.append("Z")

    # Add Y and X
    spatial_axes.extend(["Y", "X"])

    # Assign remaining dimensions
    for i, dim in enumerate(remaining_dims):
        if i < len(spatial_axes):
            axes[dim] = spatial_axes[i]
        else:
            axes[dim] = "A"  # Anonymous dimension

    axes_str = "".join(axes)
    print(f"Inferred dimension order: {axes_str}")

    # Split along the channel axis
    actual_channels = image.shape[channel_axis]
    if actual_channels != num_channels:
        print(
            f"Warning: Specified {num_channels} channels but found {actual_channels} in the data. Using {actual_channels}."
        )
        num_channels = actual_channels

    # Move channel axis to the front. This is a view and avoids allocating
    # another full-sized output buffer for typical numpy inputs.
    result = np.moveaxis(image, channel_axis, 0)

    # For fiji format, reorganize remaining dimensions to TZYX order when
    # we can do so unambiguously without dropping dimensions.
    if output_format.lower() == "fiji":
        axes_without_channel = axes.copy()
        del axes_without_channel[channel_axis]
        axes_without_channel_str = "".join(axes_without_channel)

        dim_indices = {
            dim: i for i, dim in enumerate(axes_without_channel_str)
        }

        target_order = ""
        target_indices = []

        if "T" in dim_indices:
            target_order += "T"
            target_indices.append(dim_indices["T"])

        if "Z" in dim_indices:
            target_order += "Z"
            target_indices.append(dim_indices["Z"])

        if "Y" in dim_indices and "X" in dim_indices:
            target_order += "YX"
            target_indices.append(dim_indices["Y"])
            target_indices.append(dim_indices["X"])

        if (
            axes_without_channel_str != target_order
            and len(target_indices) > 1
            and len(target_indices) == len(axes_without_channel)
        ):
            print(
                f"Transposing channels from {axes_without_channel_str} to {target_order}"
            )
            # Keep channel axis first and reorder only non-channel axes.
            transpose_indices = [0] + [idx + 1 for idx in target_indices]
            result = np.transpose(result, transpose_indices)

    return result


@BatchProcessingRegistry.register(
    name="Merge Color Channels",
    suffix="_merged_colors",
    description="Merges separate channel images from a folder into a single multi-channel image",
    parameters={
        "channel_substring": {
            "type": str,
            "default": "_channel_",
            "description": "Substring before channel number",
        },
    },
)
def merge_channels(
    image: np.ndarray,
    channel_substring: str = "_channel_",
    _source_filepath: str = None,
    _output_folder: str = None,
    _output_suffix: str = None,
    _output_format: str = "tiff",
) -> "str | np.ndarray":
    """
    Merge multiple single-channel images from a folder into one multi-channel image.

    Identifies channel files by finding a substring followed by a 1-2 digit number.
    Adds channels as the last dimension regardless of input dimensionality.

    Memory-efficient implementation
    --------------------------------
    When *both* ``_output_folder`` and ``_output_suffix`` are provided (injected
    by the processing worker), this function **writes its own output** using a
    temporary on-disk Zarr store as an intermediate buffer and never holds the
    fully-merged array in RAM.  The write path is:

        primary channel (already in RAM)
            ↓  written slice-by-slice → temp Zarr store  (on disk)
        each sibling channel (read via tifffile.memmap, OS-paged)
            ↓  written slice-by-slice → same Zarr store
        Zarr store
            ↓  read slice-by-slice → tifffile.TiffWriter  (output TIFF)

    Peak RAM ≈ 1 slice of the merged volume (Y × X × C × dtype_bytes),
    regardless of Z/T depth or channel count.

    The saved file path is returned as a string so the worker knows it has
    already been saved and emits the correct UI update without a second write.

    If ``_output_folder`` / ``_output_suffix`` are not provided the merged array
    is returned as a numpy ndarray (legacy / test path).
    """
    import re

    # ------------------------------------------------------------------
    # 1. Resolve the current file path
    # ------------------------------------------------------------------
    current_file = _source_filepath

    if current_file is None:
        import inspect as _inspect
        for frame_info in _inspect.stack():
            frame_locals = frame_info.frame.f_locals
            if "filepath" in frame_locals:
                current_file = frame_locals["filepath"]
                break

    if current_file is None:
        raise ValueError(
            "Could not determine current file path. "
            "Pass _source_filepath or call from a context with 'filepath'."
        )

    folder_path = os.path.dirname(current_file)
    filename    = os.path.basename(current_file)

    # ------------------------------------------------------------------
    # 2. Parse the channel number from this filename
    # ------------------------------------------------------------------
    pattern = re.compile(rf"({re.escape(channel_substring)})(\d{{1,2}})")
    match = pattern.search(filename)

    if not match:
        print(f"⚠️  No channel pattern '{channel_substring}[number]' found in filename")
        return image

    channel_num = int(match.group(2))
    # Keep base_name for output naming (remove only '<channel_substring><num>').
    base_name = filename[: match.start()] + filename[match.end() :]
    filename_prefix = filename[: match.start()]
    filename_ext = os.path.splitext(filename)[1].lower()

    # ------------------------------------------------------------------
    # Derive shape / dtype from file header when image was not loaded
    # (skip_load path).  TiffFile reads only IFD tags — zero pixel data.
    # ------------------------------------------------------------------
    if image is None:
        try:
            with tifffile.TiffFile(_source_filepath) as _tf:
                _series = _tf.series[0]
                _hdr_shape = tuple(_series.shape)
                _hdr_dtype = np.dtype(_series.dtype)
        except Exception as _e:  # noqa: BLE001 - re-raised with the file name
            raise ValueError(
                f"merge_channels: cannot read header from {_source_filepath}: {_e}"
            ) from _e
    else:
        _hdr_shape = image.shape
        _hdr_dtype = image.dtype

    print(f"\n📐 Current image shape: {_hdr_shape}")
    print(f"✅ Found channel {channel_num} in file: {filename}")

    # ------------------------------------------------------------------
    # 3. Discover all sibling channel files
    # ------------------------------------------------------------------
    all_files: list = os.listdir(folder_path)
    channel_files: dict = {}

    for file in all_files:
        file_match = pattern.search(file)
        if not file_match:
            continue

        file_prefix = file[: file_match.start()]
        file_ext = os.path.splitext(file)[1].lower()

        # Group files by everything before the channel marker plus extension,
        # and allow channel-specific suffixes after the channel number.
        if file_prefix == filename_prefix and file_ext == filename_ext:
            ch_num = int(file_match.group(2))
            channel_files[ch_num] = os.path.join(folder_path, file)

    sorted_channels = sorted(channel_files.keys())
    num_channels    = len(sorted_channels)

    if num_channels < 2:
        print(f"⚠️  Only found {num_channels} channel(s). Need at least 2 for merging.")
        return image

    # ------------------------------------------------------------------
    # 4. Only the lowest-numbered channel triggers the merge
    # ------------------------------------------------------------------
    primary_channel = sorted_channels[0]

    if channel_num != primary_channel:
        print(
            f"ℹ️  Channel {channel_num} is not the primary channel "
            f"({primary_channel}); skipping merge for this file."
        )
        return image

    print(f"📊 Found {num_channels} channels: {sorted_channels}")

    # ------------------------------------------------------------------
    # Channel-axis placement:
    #   TZYX input  (ndim=4) → TCZYX output  (C inserted at axis 1)
    #   ZYX  input  (ndim=3) → CZYX  output  (C inserted at axis 0)
    #   YX   input  (ndim=2) → CYX   output  (C inserted at axis 0)
    # ------------------------------------------------------------------
    ndim_in      = len(_hdr_shape)
    c_axis       = 1 if ndim_in >= 4 else 0
    image_shape  = _hdr_shape
    image_dtype  = _hdr_dtype
    merged_shape = image_shape[:c_axis] + (num_channels,) + image_shape[c_axis:]

    _axes_map = {2: "CYX", 3: "CZYX", 4: "TCZYX"}
    axes_str  = _axes_map.get(ndim_in, "TCZYX")

    # ------------------------------------------------------------------
    # 5a. TiffFile page-by-page streaming merge
    #     (used when worker provides output paths)
    #
    # Pipeline:
    #   1. Open every channel as a TiffFile (header + IFD index only).
    #   2. A (Y,X)-page generator feeds tifffile.imwrite(shape=merged_shape).
    #      tifffile.imwrite expects exactly T*C*Z pages (Y,X) in the order
    #      T↦C↦Z (slowest→fastest).
    #   3. Source TIFFs are read one slab at a time:
    #        • T-page TIFFs (pages[t] = (Z,Y,X)): read once per (ch,t), cache
    #          the slab so all Z planes can be yielded without a second read.
    #        • T*Z-page TIFFs (pages[t*Z+z] = (Y,X)): read one page at a time.
    #
    # Peak physical RAM ≈ 1 × (Z × Y × X × dtype_bytes) per slab held.
    # ------------------------------------------------------------------
    if _output_folder and _output_suffix:
        size_bytes  = int(np.prod(merged_shape)) * np.dtype(image_dtype).itemsize
        size_gb     = size_bytes / 1024 ** 3
        use_bigtiff = size_gb > 3.8

        name_no_ext, _ = os.path.splitext(base_name)
        output_filename = name_no_ext + _output_suffix + ".tif"
        output_path = os.path.join(_output_folder, output_filename)
        os.makedirs(_output_folder, exist_ok=True)

        print(
            f"💾 Merging {axes_str} TIFF via memmap slab copy "
            f"(shape {merged_shape}, {size_gb:.2f} GB, bigtiff={use_bigtiff}) …"
        )

        # Strategy: create an output memmap (writes only the TIFF header to
        # disk, zero-fills lazily via OS), then copy one (Z,Y,X) slab at a
        # time from each source memmap into the output.
        #
        # Peak physical RAM ≈ one (Z,Y,X) slab  — the OS page cache handles
        # the rest; no full array is ever materialised in process memory.
        # Output is uncompressed, which is required for memmap; the file size
        # equals size_gb but the per-slot copy cost is tiny.
        try:
            out_mm = tifffile.memmap(
                output_path,
                shape=merged_shape,
                dtype=image_dtype,
                metadata={"axes": axes_str},
                # Without this, a trailing-but-one axis of length 3 or 4 (a
                # 3- or 4-slice Z stack) is written as RGB(A) samples:
                # PHOTOMETRIC.RGB with samplesperpixel=Z.  tifffile reads it
                # back correctly from its own shaped metadata, so a
                # round-trip looks fine, but ImageJ, bio-formats and PIL all
                # see a colour image.
                photometric="minisblack",
            )
        except Exception:
            if os.path.exists(output_path):
                with contextlib.suppress(OSError):
                    os.remove(output_path)
            raise

        try:
            T_size = image_shape[0] if ndim_in >= 4 else 1

            for ch_idx, ch_num in enumerate(sorted_channels):
                ch_path = (_source_filepath if ch_num == channel_num
                           else channel_files[ch_num])
                print(f"   Copying channel {ch_num}: {os.path.basename(ch_path)}")

                try:
                    src = tifffile.memmap(ch_path)   # zero-RAM source view
                except Exception:  # noqa: BLE001 - cannot be memory-mapped, read below instead
                    src = None                        # compressed → read below

                if ndim_in >= 4:
                    for t in range(T_size):
                        slab = (src[t] if src is not None
                                else tifffile.imread(ch_path)[t])
                        out_mm[t, ch_idx] = slab
                        del slab
                elif ndim_in == 3:
                    slab = src[:] if src is not None else tifffile.imread(ch_path)
                    out_mm[ch_idx] = slab
                    del slab
                else:
                    plane = src[:] if src is not None else tifffile.imread(ch_path)
                    out_mm[ch_idx] = plane
                    del plane

                del src
        except Exception:
            # Drop the memmap before unlinking (Windows refuses to remove a
            # mapped file).  Rebinding rather than ``del`` keeps the name
            # defined, so the ``finally`` below cannot raise
            # UnboundLocalError and mask the error we are re-raising here.
            out_mm = None
            if os.path.exists(output_path):
                with contextlib.suppress(OSError):
                    os.remove(output_path)
            raise
        finally:
            out_mm = None  # flush OS pages to disk

        print(f"✨ Saved {axes_str} merged image → {output_path}")
        return output_path

    # ------------------------------------------------------------------
    # 5b. Legacy / test path: return merged ndarray (no _output_folder)
    #     Peak RAM = full merged_shape (acceptable for tests/callers).
    # ------------------------------------------------------------------
    merged = np.empty(merged_shape, dtype=image_dtype)

    for i, ch_num in enumerate(sorted_channels):
        ch_path = channel_files[ch_num]
        print(f"   Channel {ch_num}: {os.path.basename(ch_path)}")

        if ch_num == channel_num:
            if c_axis == 1:
                for t in range(image_shape[0]):
                    merged[t, i] = image[t]
            else:
                merged[i] = image
        else:
            try:
                ch_data = tifffile.memmap(ch_path)
                if ch_data.shape != image_shape:
                    raise ValueError(
                        f"Channel {ch_num} has different shape: "
                        f"{ch_data.shape} vs {image_shape}"
                    )
                if c_axis == 1:
                    for t in range(image_shape[0]):
                        merged[t, i] = ch_data[t]
                else:
                    merged[i] = ch_data
                del ch_data
            except Exception:  # noqa: BLE001 - falls back to the skimage reader
                from skimage.io import imread as _imread
                ch_data = _imread(ch_path)
                if ch_data.shape != image_shape:
                    raise ValueError(
                        f"Channel {ch_num} has different shape: "
                        f"{ch_data.shape} vs {image_shape}"
                    ) from None
                if c_axis == 1:
                    for t in range(image_shape[0]):
                        merged[t, i] = ch_data[t]
                else:
                    merged[i] = ch_data
                del ch_data

    print(f"✨ Merged shape: {merged.shape} ({axes_str})")
    return merged

def _merge_channels_file_pre_filter(filepath: str, params: dict) -> bool:
    """
    Pre-load filter for merge_channels, called by the processing worker
    *before* load_image_file.  Returns True only for the primary
    (lowest-numbered) channel file of each group.

    This is the real fix for the memory explosion: without this filter the
    ThreadPoolExecutor loads every channel file concurrently, so all N images
    sit in RAM simultaneously even though N-1 of them are immediately discarded
    by the merge_channels early-return.  By rejecting non-primary files here we
    ensure only one image per group is ever read.
    """
    import re as _re

    channel_substring = params.get("channel_substring", "_channel_")
    pattern = _re.compile(rf"({_re.escape(channel_substring)})(\d{{1,2}})")
    filename = os.path.basename(filepath)
    folder_path = os.path.dirname(filepath)

    match = pattern.search(filename)
    if not match:
        return False  # filename does not contain a channel marker — skip it

    channel_num = int(match.group(2))
    filename_prefix = filename[: match.start()]
    filename_ext = os.path.splitext(filename)[1].lower()

    try:
        all_files = os.listdir(folder_path)
    except OSError:
        return True  # cannot inspect folder — let it through

    channel_nums = []
    for f in all_files:
        m = pattern.search(f)
        if not m:
            continue

        f_prefix = f[: m.start()]
        f_ext = os.path.splitext(f)[1].lower()

        # Keep grouping behavior aligned with merge_channels.
        if f_prefix == filename_prefix and f_ext == filename_ext:
            channel_nums.append(int(m.group(2)))

    if not channel_nums:
        return True  # cannot determine primary — let it through

    return channel_num == min(channel_nums)


merge_channels.file_pre_filter = _merge_channels_file_pre_filter
# skip_load=True: the worker must NOT call load_image_file for this function.
# merge_channels reads every channel lazily from disk via tifffile+zarr,
# so loading the primary channel into RAM first would waste the memory we
# are trying to preserve.
merge_channels.skip_load = True



@BatchProcessingRegistry.register(
    name="RGB to Labels",
    suffix="_labels",
    description="Convert RGB images to label images using a color map",
    parameters={
        "blue_label": {
            "type": int,
            "default": 1,
            "min": 0,
            "max": 255,
            "description": "Label value for blue objects",
        },
        "green_label": {
            "type": int,
            "default": 2,
            "min": 0,
            "max": 255,
            "description": "Label value for green objects",
        },
        "red_label": {
            "type": int,
            "default": 3,
            "min": 0,
            "max": 255,
            "description": "Label value for red objects",
        },
    },
)
@lazy_capable
def rgb_to_labels(
    image: np.ndarray,
    blue_label: int = 1,
    green_label: int = 2,
    red_label: int = 3,
) -> np.ndarray:
    """
    Convert RGB images to label images where each color is mapped to a specific label value.

    Parameters:
    -----------
    image : numpy.ndarray
        Input RGB image array
    blue_label : int
        Label value for blue objects (default: 1)
    green_label : int
        Label value for green objects (default: 2)
    red_label : int
        Label value for red objects (default: 3)

    Returns:
    --------
    numpy.ndarray
        Label image where each color is mapped to the specified label value

    Notes
    -----
    Only three exact colours are recognised. Every pixel whose colour is
    exactly pure blue (0, 0, 255), pure green (0, 255, 0) or pure red
    (255, 0, 0) gets that colour's label value. Every other pixel becomes 0,
    including darker or lighter shades, mixed colours such as yellow, white,
    and the blended pixels at antialiased edges.

    The last axis must hold the three colour values (RGB); RGBA images are
    rejected. The output is a 32-bit label image with the colour axis
    removed.

    This gives one value per colour, not one per object: all blue objects
    share the blue label value. **Semantic to Instance Segmentation** then
    numbers each object. Set a colour's label value to 0 to ignore that
    colour; giving two colours the same value merges them.
    """
    # Ensure the image is a proper RGB image
    if image.ndim < 3 or image.shape[-1] != 3:
        raise ValueError("Input must be an RGB image with 3 channels")

    # Define the color mapping
    color_mapping = {
        (0, 0, 255): blue_label,  # Blue
        (0, 255, 0): green_label,  # Green
        (255, 0, 0): red_label,  # Red
    }

    if _is_lazy(image):
        # Per pixel, so it maps straight onto Dask -- but not through
        # @chunked, whose probe treats the vanished RGB axis as a projection
        # and falls back to dense.  The three colours are mutually exclusive,
        # so chaining `where` matches the dense masked assignment exactly.
        label_image = da.zeros(
            image.shape[:-1], dtype=np.uint32, chunks=image.chunks[:-1]
        )
        for color, label in color_mapping.items():
            mask = (image == np.asarray(color)).all(axis=-1)
            label_image = da.where(mask, np.uint32(label), label_image)
        return label_image

    # Create an empty label image
    label_image = np.zeros(image.shape[:-1], dtype=np.uint32)
    # Iterate through the color mapping and assign labels
    for color, label in color_mapping.items():
        mask = np.all(image == color, axis=-1)
        label_image[mask] = label
    # Return the label image
    return label_image


@BatchProcessingRegistry.register(
    name="Split TZYX into ZYX TIFs",
    suffix="_split",
    description="Splits a 4D TZYX image stack into separate 3D ZYX TIFs for each time point using parallel processing",
    parameters={
        "output_name_format": {
            "type": str,
            "default": "{basename}_t{timepoint:03d}",
            "description": "Format for output filenames. Use {basename} and {timepoint} as placeholders",
        },
        "preserve_scale": {
            "type": bool,
            "default": True,
            "description": "Preserve scale/resolution metadata when saving",
        },
        "use_compression": {
            "type": bool,
            "default": True,
            "description": "Apply zlib compression to output files",
        },
        "num_workers": {
            "type": int,
            "default": 1,
            "min": 1,
            "max": 16,
            "description": "Number of worker processes for parallel processing",
        },
    },
)
def split_tzyx_stack(
    image: np.ndarray,
    output_name_format: str = "{basename}_t{timepoint:03d}",
    preserve_scale: bool = True,
    use_compression: bool = True,
    num_workers: int = 1,
    _source_filepath: str | None = None,
) -> np.ndarray:
    """
    Split a 4D TZYX stack into separate 3D ZYX TIF files using parallel processing.

    This function takes a 4D TZYX image stack and saves each time point as
    a separate 3D ZYX TIF file. Files are processed in parallel for better performance.
    The original 4D stack is returned unchanged.

    Parameters:
    -----------
    image : numpy.ndarray
        Input 4D TZYX image stack
    output_name_format : str
        Format string for output filenames. Use {basename} and {timepoint} as placeholders.
        Default: "{basename}_t{timepoint:03d}"
    preserve_scale : bool
        Whether to preserve scale/resolution metadata when saving
    use_compression : bool
        Whether to apply zlib compression to output files
    num_workers : int
        Number of worker processes for parallel file saving

    Returns:
    --------
    numpy.ndarray
        The original image (unchanged)
    """
    # Normalize common time-series layouts (e.g. TZYX, TCZYX) so the
    # time axis is always first. This enables zarr inputs with channel axes
    # to still split into one output per timepoint.
    if image.ndim < 4:
        print(
            f"Warning: Expected at least 4D input with time axis, got {image.ndim}D. Returning original image."
        )
        return image

    normalized_image = image
    is_dask_input = _HAS_DASK and isinstance(image, da.Array)
    t_axis = None

    # Prefer OME-Zarr metadata when available.
    if _source_filepath and (
        _source_filepath.lower().endswith(".zarr")
        or (
            os.path.isdir(_source_filepath)
            and (
                os.path.exists(os.path.join(_source_filepath, ".zattrs"))
                or os.path.exists(os.path.join(_source_filepath, "zarr.json"))
            )
        )
    ):
        try:
            import zarr

            root = zarr.open(_source_filepath, mode="r")
            attrs = _read_zarr_root_attrs(_source_filepath, root=root)
            multiscales = _get_ome_multiscales(attrs)
            if multiscales:
                axes = multiscales[0].get("axes", [])
                for i, axis in enumerate(axes):
                    if isinstance(axis, dict):
                        axis_name = axis.get("name", "").lower()
                        axis_type = axis.get("type", "").lower()
                    else:
                        axis_name = str(axis).lower()
                        axis_type = ""

                    if axis_name in {"t", "time"} or axis_type == "time":
                        t_axis = i
                        break
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as e:
            print(f"Warning: Could not parse zarr axes metadata: {e}")

    # Fallback heuristics for non-zarr or missing metadata.
    if t_axis is None:
        if image.ndim == 4:
            t_axis = 0
        elif image.ndim >= 5:
            # Most supported stacks are T-first (e.g., TCZYX / TZYXC).
            t_axis = 0

    if t_axis is None or t_axis >= image.ndim:
        print("Warning: Could not identify time axis. Returning original image.")
        return image

    if t_axis != 0:
        if is_dask_input:
            normalized_image = da.moveaxis(image, t_axis, 0)
        else:
            normalized_image = np.moveaxis(image, t_axis, 0)

    # If a singleton channel axis remains (common TCZYX), squeeze it so
    # each written timepoint is a ZYX volume rather than 1xZYX.
    if normalized_image.ndim == 5 and normalized_image.shape[1] == 1:
        if is_dask_input:
            normalized_image = da.squeeze(normalized_image, axis=1)
        else:
            normalized_image = np.squeeze(normalized_image, axis=1)

    # Use dask array to optimize memory usage when processing slices
    chunks = (1,) + normalized_image.shape[1:]  # Each timepoint is a chunk
    if is_dask_input:
        dask_image = normalized_image.rechunk(chunks)
    else:
        dask_image = da.from_array(normalized_image, chunks=chunks)

    # Store processing parameters in thread-local storage to avoid race conditions
    # when multiple files are processed concurrently by ProcessingWorker's ThreadPoolExecutor.
    if not hasattr(split_tzyx_stack, "_thread_local"):
        split_tzyx_stack._thread_local = threading.local()
    tl = split_tzyx_stack._thread_local
    tl.dask_image = dask_image
    tl.output_name_format = output_name_format
    tl.preserve_scale = preserve_scale
    tl.use_compression = use_compression
    tl.num_workers = min(
        num_workers, normalized_image.shape[0]
    )  # Limit workers to number of timepoints
    tl.requires_post_processing = True
    tl.produces_multiple_files = True
    tl.skip_original_output = True

    # Get dimensions for informational purposes
    t_size = int(normalized_image.shape[0])
    print(
        f"Normalized time-series dimensions: {normalized_image.shape}, dtype: {normalized_image.dtype}"
    )
    print(f"Will generate {t_size} separate ZYX files")
    print(f"Parallelization: {tl.num_workers} workers")

    # The actual file saving will happen in the post-processing step
    return image


# This function manages its own internal worker pool during post-processing.
# Running multiple files in parallel at the outer batch level can cause
# nested oversubscription and memory spikes.
split_tzyx_stack.thread_safe = False


# Monkey patch ProcessingWorker.process_file to handle parallel TZYX splitting
try:
    # Import tifffile here to ensure it's available for the monkey patch
    if not _HAS_TIFFFILE:
        try:
            import tifffile

            _HAS_TIFFFILE = True
        except ImportError:
            pass  # tifffile not available, skip monkey patch

    from napari_tmidas._file_selector import ProcessingWorker

    # Define function to save a single timepoint
    def save_timepoint(
        t: int,
        dask_image,
        output_filepath: str,
        physical_scale=None,
        use_compression=True,
    ) -> str:
        """
        Save a single timepoint to disk.

        Parameters:
        -----------
        t : int
            Timepoint index for logging
        dask_image : array-like
            4D TZYX lazy array; one 3D ZYX slab will be computed for this timepoint
        output_filepath : str
            Path to save the file
        physical_scale : dict, optional
            {"X": .., "Y": .., "Z": ..} voxel spacing (microns) from the
            source file, written as OME PhysicalSize metadata so this ZYX
            slab occupies the same physical extent as the source in a
            scale-aware viewer.
        use_compression : bool
            Whether to use compression

        Returns:
        --------
        str
            Path to the saved file
        """
        try:
            # Create output directory if it doesn't exist
            os.makedirs(os.path.dirname(output_filepath), exist_ok=True)

            # Compute exactly one timepoint in this worker thread.
            data = dask_image[t].compute()

            # Determine the appropriate compression parameter
            # Note: tifffile uses 'compression', not 'compress'
            compression_arg = "zlib" if use_compression else None

            # Calculate approximate file size for BigTIFF decision
            size_gb = (data.size * data.itemsize) / (1024**3)
            use_bigtiff = size_gb > 4.0

            ome_metadata = {"axes": "ZYX"}
            for ax_name, ax_scale in (physical_scale or {}).items():
                ome_metadata[f"PhysicalSize{ax_name}"] = ax_scale
                ome_metadata[f"PhysicalSize{ax_name}Unit"] = "um"

            # Save the file with proper parameters
            tifffile.imwrite(
                output_filepath,
                data,
                ome=True,
                photometric="minisblack",
                metadata=ome_metadata,
                compression=compression_arg,
                bigtiff=use_bigtiff,
            )

            print(f"✓ Saved timepoint {t} to {output_filepath}")
            return output_filepath
        except Exception as e:
            print(f"✘ Error saving timepoint {t}: {str(e)}")
            traceback.print_exc()
            raise

    # Store the original process_file function.
    #
    # Re-importing this module must not wrap an already-wrapped method: the
    # second wrap would capture the first wrapper as its "original", and since
    # the installed wrapper resolves `original_process_file` from this module's
    # namespace at call time, every call would then recurse until the stack
    # runs out.  discover_and_load_processing_functions(reload=True) does
    # exactly that re-import, so remember the first-seen original on the class
    # and only install the patch once.
    if not getattr(ProcessingWorker, "_tmidas_tzyx_patched", False):
        original_process_file = ProcessingWorker.process_file
        ProcessingWorker._tmidas_tzyx_original = original_process_file
    else:
        original_process_file = ProcessingWorker._tmidas_tzyx_original

    # Define the custom process_file function
    def process_file_with_tzyx_splitting(self, filepath):
        """Modified process_file function that handles parallel TZYX splitting."""
        # First call the original function to get the initial result
        result = original_process_file(self, filepath)

        # Skip further processing if there's no result or no processed_file
        if not isinstance(result, dict) or "processed_file" not in result:
            return result

        # Get the output path from the original processing
        output_path = result["processed_file"]
        processing_func = self.processing_func

        # Check if our function has the required attributes for TZYX splitting.
        # Use per-thread state (_thread_local) to avoid race conditions when
        # ProcessingWorker processes multiple files concurrently.
        _tl = getattr(processing_func, "_thread_local", None)
        if (
            _tl is not None
            and getattr(_tl, "requires_post_processing", False)
            and hasattr(_tl, "dask_image")
            and getattr(_tl, "produces_multiple_files", False)
        ):
            try:
                # Get the Dask image and processing parameters from thread-local storage
                dask_image = _tl.dask_image
                output_name_format = _tl.output_name_format
                preserve_scale = _tl.preserve_scale
                use_compression = _tl.use_compression
                num_workers = _tl.num_workers

                # Extract base filename without extension
                basename = os.path.splitext(os.path.basename(output_path))[0]
                dirname = os.path.dirname(output_path)

                # Try to get physical voxel spacing from the source file, so
                # each per-timepoint ZYX slab occupies the same physical
                # extent as the source in a scale-aware viewer. Reads OME
                # metadata (works for both zarr and OME-TIFF sources) rather
                # than the old TIFF-only XY resolution tag, which silently
                # dropped Z spacing and any zarr source entirely.
                physical_scale = None
                if preserve_scale:
                    try:
                        physical_scale = _extract_source_physical_scale(
                            filepath, "ZYX"
                        )
                    except Exception as e:  # noqa: BLE001 - reported; continues without a physical scale
                        print(
                            f"Warning: Could not read original physical scale: {e}"
                        )

                # Get number of timepoints
                t_size = dask_image.shape[0]
                print(f"Processing {t_size} timepoints in parallel...")

                # Prepare output paths for each timepoint
                output_filepaths = []
                for t in range(t_size):
                    # Format the output filename
                    output_filename = output_name_format.format(
                        basename=basename, timepoint=t
                    )
                    # Add extension
                    output_filepath = os.path.join(
                        dirname, f"{output_filename}.tif"
                    )
                    output_filepaths.append(output_filepath)

                # Process timepoints in parallel
                processed_files = []

                # Use ThreadPoolExecutor for parallel file saving
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=num_workers
                ) as executor:
                    # Submit tasks for each timepoint
                    future_to_timepoint = {}
                    for t in range(t_size):
                        # Submit one lazy timepoint task; each worker computes
                        # only its own slab before writing.
                        future = executor.submit(
                            save_timepoint,
                            t,
                            dask_image,
                            output_filepaths[t],
                            physical_scale,
                            use_compression,
                        )
                        future_to_timepoint[future] = t

                    total = len(future_to_timepoint)
                    for completed, future in enumerate(
                        concurrent.futures.as_completed(future_to_timepoint),
                        start=1,
                    ):
                        t = future_to_timepoint[future]
                        try:
                            output_filepath = future.result()
                            processed_files.append(output_filepath)
                        except (OSError, concurrent.futures.TimeoutError) as e:
                            print(f"Failed to save timepoint {t}: {e}")

                        # Update progress
                        if completed % 5 == 0 or completed == total:
                            percent = int(completed * 100 / total)
                            print(
                                f"Progress: {completed}/{total} timepoints ({percent}%)"
                            )

                # Update the result with the list of processed files
                if processed_files:
                    print(
                        f"Successfully generated {len(processed_files)} ZYX files from TZYX stack"
                    )
                    result["processed_files"] = processed_files

                    # Skip creating the original consolidated output file if requested
                    if getattr(_tl, "skip_original_output", False):
                        # Remove the original file if it was already created
                        if os.path.exists(output_path):
                            try:
                                os.remove(output_path)
                                print(
                                    f"Removed unnecessary consolidated file: {output_path}"
                                )
                            except OSError as e:
                                print(
                                    f"Warning: Could not remove consolidated file: {e}"
                                )

                        # Remove the entry from the result to prevent its display
                        if "processed_file" in result:
                            del result["processed_file"]

                else:
                    print("Warning: No ZYX files were successfully generated")

            except (OSError, ValueError, RuntimeError) as e:

                traceback.print_exc()
                print(f"Error in TZYX splitting post-processing: {e}")

        return result

    # Apply the monkey patch (once — see the note above the original capture)
    if not getattr(ProcessingWorker, "_tmidas_tzyx_patched", False):
        ProcessingWorker.process_file = process_file_with_tzyx_splitting
        ProcessingWorker._tmidas_tzyx_patched = True

except (NameError, AttributeError) as e:
    print(f"Warning: Could not apply TZYX splitting patch: {e}")
