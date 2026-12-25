"""
Batch Image Processing with Napari
----------------------------------
This module provides a collection of functions for batch processing of image files.
It includes a Napari widget for selecting files and processing functions, and a
custom widget for displaying and processing the selected files.

New functions can be added to the processing registry by decorating them with
`@register_batch_processing_function`. Each function should accept an image array
as the first argument, and any additional keyword arguments for parameters.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import glob
import importlib
import inspect
import json
import os
import sys
import time
from typing import TYPE_CHECKING, Any, Union

import numpy as np

# Lazy imports for optional heavy dependencies
if TYPE_CHECKING:
    import napari
    import tifffile
    import zarr
    from magicgui import magicgui
    from qtpy.QtCore import Qt, QThread, Signal
    from qtpy.QtWidgets import (
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QFormLayout,
        QFrame,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QProgressBar,
        QPushButton,
        QSpinBox,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )
    from skimage.io import imread

try:
    import napari

    _HAS_NAPARI = True
except ImportError:
    napari = None
    _HAS_NAPARI = False

try:
    import tifffile

    _HAS_TIFFFILE = True
except ImportError:
    tifffile = None
    _HAS_TIFFFILE = False

try:
    import zarr

    _HAS_ZARR = True
except ImportError:
    zarr = None
    _HAS_ZARR = False

try:
    from magicgui import magicgui

    _HAS_MAGICGUI = True
except ImportError:
    # Create stub decorator
    def magicgui(*args, **kwargs):
        def decorator(func):
            return func

        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return decorator

    _HAS_MAGICGUI = False

try:
    from qtpy.QtCore import Qt, QThread, Signal
    from qtpy.QtCore import Qt as _Qt
    from qtpy.QtWidgets import (
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QFrame,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSpinBox,
        QSplitter,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )

    _HAS_QTPY = True
except ImportError:
    Qt = QThread = Signal = _Qt = None
    QCheckBox = QComboBox = QDoubleSpinBox = QFormLayout = QFrame = (
        QHBoxLayout
    ) = None
    QHeaderView = QLabel = QLineEdit = QMessageBox = QProgressBar = (
        QPushButton
    ) = None
    QScrollArea = QSpinBox = QSplitter = QTableWidget = QTableWidgetItem = QVBoxLayout = QWidget = None
    QFileDialog = None
    _HAS_QTPY = False

try:
    from skimage.io import imread

    _HAS_SKIMAGE = True
except ImportError:
    imread = None
    _HAS_SKIMAGE = False


# Import registry and processing functions
from napari_tmidas._output_qc import all_zero_outputs, result_output_paths
from napari_tmidas._registry import BatchProcessingRegistry
from napari_tmidas._ui_utils import add_browse_button_to_folder_field
from napari_tmidas._workflow_log import (
    WorkflowLog,
    param_schema,
    relative_path,
)

sys.path.append("src/napari_tmidas")
from napari_tmidas._reader import tiff_reader_function
from napari_tmidas.processing_functions import (
    discover_and_load_processing_functions,
)
from napari_tmidas.processing_functions.ome_output_utils import (
    STREAM_BLOCK_BYTES,
    _array_nbytes,
    _extract_source_physical_scale,
    iter_planes_blockwise,
    physical_scale_kwargs,
    stream_planes_to_tiff,
    write_labels_with_source_metadata,
)


def _channel_detection_verbose_enabled() -> bool:
    """Return True when verbose channel-detection logging is enabled."""
    return os.getenv("TMIDAS_VERBOSE_CHANNEL_DETECTION", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _channel_detection_log(message: str, verbose_only: bool = False) -> None:
    """Emit channel-detection logs, with optional verbosity gating."""
    if verbose_only and not _channel_detection_verbose_enabled():
        return
    print(message)


def _enhance_processing_error_message(error_msg: str) -> str:
    """Add user-facing diagnostics for common subprocess failure signatures."""
    message = str(error_msg)
    lower = message.lower()

    # In subprocess-based Cellpose runs, return code -9 means SIGKILL.
    # The most common cause is host/GPU out-of-memory during model eval.
    if "cellpose failed with return code -9" in lower or "return code -9" in lower:
        return (
            f"{message} | Likely cause: process was killed (SIGKILL), usually due to "
            "out-of-memory (RAM or VRAM). Try distributed mode, smaller batch size, "
            "or smaller block size."
        )

    return message

# Create stub base classes when dependencies are missing
if not _HAS_QTPY:
    # Create minimal stubs to allow class definitions
    class QTableWidget:
        pass

    class QThread:
        pass

    class QWidget:
        pass

    def Signal(*args):
        return None

# Import cancellation functions for subprocess-based processing
try:
    from napari_tmidas.processing_functions.cellpose_env_manager import (
        cancel_cellpose_processing,
    )
except ImportError:
    cancel_cellpose_processing = None

# Check for OME-Zarr support
try:
    from napari_ome_zarr import napari_get_reader

    OME_ZARR_AVAILABLE = True
    print("napari-ome-zarr found - enhanced Zarr support enabled")
except ImportError:
    OME_ZARR_AVAILABLE = False
    print(
        "Tip: Install napari-ome-zarr for better Zarr support: pip install napari-ome-zarr"
    )

try:
    import dask
    import dask.array as da
    from dask.callbacks import Callback as _DaskCallback

    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False
    _DaskCallback = None
    print(
        "Tip: Install dask for better performance with large datasets: pip install dask"
    )


if DASK_AVAILABLE:

    class _ChunkProgressCallback(_DaskCallback):
        """
        Prints discrete "label: NN% (done/total chunks)" lines as a Dask
        graph is computed, instead of dask.diagnostics.ProgressBar's
        carriage-return redraws.

        Files are processed concurrently in a ThreadPoolExecutor (see
        ProcessingWorker below), each calling .compute() in its own thread.
        A redrawing single-line bar (or dask's global Callback.register())
        would garble across threads sharing one stdout line. Passing this
        callback explicitly via ``compute(callbacks=[cb.pair])`` instead of
        the `with callback:` global-registration form keeps it scoped to
        this one compute() call, so concurrent files' progress lines
        interleave cleanly rather than corrupting each other.
        """

        def __init__(self, label: str, milestone_pct: int = 10):
            self.label = label
            self.milestone_pct = milestone_pct
            self._total = 0
            self._done = 0
            self._last_pct = -1
            super().__init__()

        @property
        def pair(self):
            """This callback normalized to the 5-tuple compute(callbacks=...) expects."""
            return self._callback

        def _start_state(self, dsk, state):
            self._total = len(state["ready"]) + len(state["waiting"])
            self._done = 0
            self._last_pct = -1
            if self._total:
                print(f"[{self.label}] processing {self._total} chunks...")

        def _posttask(self, key, result, dsk, state, worker_id):
            if not self._total:
                return
            self._done += 1
            pct = int(100 * self._done / self._total)
            if (
                pct >= self._last_pct + self.milestone_pct
                or self._done == self._total
            ):
                self._last_pct = pct
                print(
                    f"[{self.label}] {pct}% ({self._done}/{self._total} chunks)"
                )


def is_label_image(image: np.ndarray) -> bool:
    """
    Determine if an image should be treated as a label image based on its dtype.

    This function uses the same logic as Napari's guess_labels() function,
    checking if the dtype is one of the integer types commonly used for labels.

    Parameters:
    -----------
    image : np.ndarray
        The image array to check

    Returns:
    --------
    bool
        True if the image dtype suggests it's a label image, False otherwise
    """
    if hasattr(image, "dtype"):
        return image.dtype in (np.int32, np.uint32, np.int64, np.uint64)
    return False


def load_zarr_with_napari_ome_zarr(
    filepath: str, verbose: bool = True
) -> list[tuple] | None:
    """
    Load zarr using napari-ome-zarr reader with enhanced error handling
    """
    if not OME_ZARR_AVAILABLE:
        return None

    try:
        # Try multiple approaches to get the reader
        reader_func = napari_get_reader(filepath)
        if reader_func is None:
            if verbose:
                print(f"napari-ome-zarr: No reader available for {filepath}")
            return None

        # Try to read the data
        layer_data_list = reader_func(filepath)

        if layer_data_list and len(layer_data_list) > 0:
            if verbose:
                layer_count = len(layer_data_list)
                if layer_count == 1:
                    print("napari-ome-zarr: Successfully loaded 1 layer")
                else:
                    print(
                        f"napari-ome-zarr: Successfully loaded {layer_count} layers"
                    )

            # Enhance layer metadata
            enhanced_layers = []
            for i, (data, add_kwargs, layer_type) in enumerate(
                layer_data_list
            ):
                # Ensure proper naming
                if "name" not in add_kwargs or not add_kwargs["name"]:
                    basename = os.path.basename(filepath)
                    if layer_type == "image":
                        add_kwargs["name"] = f"C{i+1}: {basename}"
                    elif layer_type == "labels":
                        add_kwargs["name"] = f"Labels{i+1}: {basename}"
                    else:
                        add_kwargs["name"] = (
                            f"{layer_type.title()}{i+1}: {basename}"
                        )

                # Set appropriate blending for multi-channel images
                if layer_type == "image" and len(layer_data_list) > 1:
                    add_kwargs["blending"] = "additive"

                # Ensure proper colormap assignment for multi-channel
                if layer_type == "image" and "colormap" not in add_kwargs:
                    channel_colormaps = [
                        "red",
                        "green",
                        "blue",
                        "cyan",
                        "magenta",
                        "yellow",
                    ]
                    add_kwargs["colormap"] = channel_colormaps[
                        i % len(channel_colormaps)
                    ]

                enhanced_layers.append((data, add_kwargs, layer_type))

            return enhanced_layers
        else:
            if verbose:
                print(
                    f"napari-ome-zarr: Reader returned empty layer list for {filepath}"
                )
            return None

    # AttributeError belongs here: napari-ome-zarr >= 0.10 builds the layer
    # affine from datasets[].coordinateTransformations and dereferences the
    # result unguarded, so a source that omits them -- legal in practice,
    # and common in older acquisitions -- raises AttributeError rather than
    # one of the errors below.  Without it that escapes as a hard failure
    # instead of falling back to the basic zarr reader, which loads such a
    # source fine.  0.8 returned an identity affine and never raised.
    except (AttributeError, ImportError, ValueError, TypeError, OSError) as e:
        if verbose:
            print(f"napari-ome-zarr: Failed to load {filepath}: {e}")
            import traceback

            traceback.print_exc()
        return None


def load_zarr_basic(filepath: str) -> Union[np.ndarray, Any]:
    """
    Basic zarr loading with dask support as fallback
    """
    try:
        root = zarr.open(filepath, mode="r")

        # Handle zarr groups vs single arrays
        if hasattr(root, "arrays"):
            arrays_list = list(root.arrays())
            if not arrays_list:
                raise ValueError(f"No arrays found in zarr group: {filepath}")

            # Try to find the main data array
            # Look for arrays named '0', 'data', or take the first one
            main_array = None
            for name, array in arrays_list:
                if name in ["0", "data"]:
                    main_array = array
                    break

            if main_array is None:
                main_array = arrays_list[0][1]

            zarr_array = main_array
        else:
            zarr_array = root

        # Convert to dask array for lazy loading if available
        if DASK_AVAILABLE:
            print(f"Loading zarr as dask array with shape: {zarr_array.shape}")
            return da.from_zarr(zarr_array)
        else:
            print(
                f"Loading zarr as numpy array with shape: {zarr_array.shape}"
            )
            return np.array(zarr_array)

    except (ValueError, TypeError, OSError) as e:
        print(f"Error in basic zarr loading for {filepath}: {e}")
        raise


def is_ome_zarr(filepath: str) -> bool:
    """
    Check if a zarr file is OME-Zarr format by looking for OME metadata
    """
    try:
        if not os.path.exists(filepath):
            return False

        root = zarr.open(filepath, mode="r")
        attrs = _read_zarr_root_attrs(filepath, root=root)

        return bool(
            "ome" in attrs
            or "omero" in attrs
            or "multiscales" in attrs
            or _get_ome_multiscales(attrs)
        )

    except (ValueError, TypeError, OSError):
        return False


def get_zarr_info(filepath: str) -> dict:
    """Get detailed information about a zarr dataset"""
    info = {
        "is_ome_zarr": False,
        "is_multiscale": False,
        "num_arrays": 0,
        "arrays": [],
        "shape": None,
        "dtype": None,
        "chunks": None,
        "has_labels": False,
        "resolution_levels": 0,
    }

    try:
        root = zarr.open(filepath, mode="r")
        info["is_ome_zarr"] = is_ome_zarr(filepath)

        attrs = _read_zarr_root_attrs(filepath, root=root)

        if hasattr(root, "arrays"):
            arrays_list = list(root.arrays())
            info["num_arrays"] = len(arrays_list)
            info["arrays"] = [name for name, _ in arrays_list]

            multiscales = _get_ome_multiscales(attrs)
            if info["is_ome_zarr"] and multiscales:
                info["is_multiscale"] = True
                datasets = multiscales[0].get("datasets", [])
                info["resolution_levels"] = len(datasets)

            if arrays_list:
                first_array = arrays_list[0][1]
                info["shape"] = first_array.shape
                info["dtype"] = str(first_array.dtype)
                info["chunks"] = first_array.chunks

            info["has_labels"] = "labels" in info["arrays"]

        else:
            info["num_arrays"] = 1
            info["shape"] = root.shape
            info["dtype"] = str(root.dtype)
            info["chunks"] = root.chunks

    except (ValueError, TypeError, OSError) as e:
        print(f"Error getting zarr info for {filepath}: {e}")

    return info


def detect_channels_from_zarr_path(zarr_path: str) -> tuple[int, int | None]:
    """
    Detect channels directly from OME-Zarr metadata (.zattrs).
    This is the most reliable method for zarr files.

    Returns (num_channels, channel_axis) or (1, None) if not found.
    """
    try:
        root = None
        try:
            root = zarr.open(zarr_path, mode="r")
        except Exception:  # noqa: BLE001 - metadata-only zarr folders must still resolve axes
            # Allow metadata-only zarr folders (e.g. tests) to still resolve axes.
            root = None
        attrs = _read_zarr_root_attrs(zarr_path, root=root)
        multiscales = _get_ome_multiscales(attrs)
        if not multiscales:
            _channel_detection_log(
                f"Channel detection: No multiscales metadata in {zarr_path}",
                verbose_only=True,
            )
            # Fall back to inspecting the raw array shape
            arr = _resolve_first_array(root) if root is not None else None

            if arr is not None:
                return _detect_channels_from_shape(arr.shape)
            return (1, None)

        ms = multiscales[0]
        axes = ms.get("axes", [])
        _channel_detection_log(
            f"Channel detection: OME axes = {axes}",
            verbose_only=True,
        )

        # Find the channel axis
        channel_axis = None
        for i, axis in enumerate(axes):
            name = axis.get("name", "").lower() if isinstance(axis, dict) else str(axis).lower()
            atype = axis.get("type", "").lower() if isinstance(axis, dict) else ""
            if name in ("c", "channel", "ch") or atype == "channel":
                channel_axis = i
                break

        if channel_axis is None:
            # OME-NGFF requires every axis to be named, so axes metadata
            # without a channel axis is authoritative: treat as single
            # channel instead of letting the shape heuristic mistake a
            # time or Z axis for channels.
            _channel_detection_log(
                "Channel detection: No channel axis in OME axes metadata; "
                "treating as single channel",
                verbose_only=True,
            )
            return (1, None)

        # Get num_channels from the array at the first resolution level
        datasets = ms.get("datasets", [])
        path = datasets[0].get("path") if datasets else None
        if root is None:
            # We know a channel axis exists from metadata but cannot read array.
            return (1, channel_axis)
        path = _resolve_dataset_path(root, path)
        arr = root[path]
        num_channels = arr.shape[channel_axis]
        _channel_detection_log(
            f"Channel detection: zarr metadata -> {num_channels} channels at axis {channel_axis}",
            verbose_only=True,
        )
        return (num_channels, channel_axis)

    except Exception as e:  # noqa: BLE001 - reported; treated as single-channel
        _channel_detection_log(f"Channel detection: zarr metadata read failed: {e}")
        import traceback
        traceback.print_exc()
        return (1, None)


def detect_axes_from_zarr_path(zarr_path: str) -> str | None:
    """Read OME-Zarr axes metadata as an uppercase axes string."""
    try:
        root = None
        try:
            root = zarr.open(zarr_path, mode="r")
        except Exception:  # noqa: BLE001 - metadata-only zarr folders must still resolve axes
            root = None
        attrs = _read_zarr_root_attrs(zarr_path, root=root)
        multiscales = _get_ome_multiscales(attrs)
        if not multiscales:
            return None

        axes = multiscales[0].get("axes", [])
        axis_names = []
        for axis in axes:
            if isinstance(axis, dict):
                axis_names.append(str(axis.get("name", "")).upper())
            else:
                axis_names.append(str(axis).upper())

        axes_str = "".join(axis_names)
        return axes_str or None
    except Exception:  # noqa: BLE001 - None means the axes are unknown
        return None


def _read_zarr_root_attrs(filepath: str, root=None) -> dict[str, Any]:
    """Read Zarr root attributes from both v2 and v3 metadata files."""
    attrs: dict[str, Any] = {}

    if root is not None and hasattr(root, "attrs"):
        with contextlib.suppress(TypeError, ValueError):
            attrs.update(dict(root.attrs))

    zattrs_path = os.path.join(filepath, ".zattrs")
    if os.path.exists(zattrs_path):
        try:
            with open(zattrs_path) as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                attrs.update(loaded)
        except (OSError, json.JSONDecodeError):
            pass

    zarr_json_path = os.path.join(filepath, "zarr.json")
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


def _get_ome_multiscales(attrs: dict[str, Any]) -> list[dict[str, Any]]:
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


def _resolve_dataset_path(root, preferred_path: str | None) -> str | None:
    """Resolve first available dataset path, supporting both 0 and s0 naming."""
    candidates: list[str] = []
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


def _resolve_first_array(root):
    """Resolve the first array-like dataset from a Zarr root."""
    if hasattr(root, "shape"):
        return root

    path = _resolve_dataset_path(root, preferred_path=None)
    if path is not None:
        try:
            return root[path]
        except Exception:  # noqa: BLE001 - None means no readable dataset
            return None

    return None


def detect_channels_from_tiff_path(
    filepath: str,
) -> tuple[int, int | None]:
    """Detect channels from TIFF metadata before falling back to shape."""
    if not _HAS_TIFFFILE:
        return (1, None)

    try:
        with tifffile.TiffFile(filepath) as tif:
            if not tif.series:
                return (1, None)

            series = tif.series[0]
            axes = str(getattr(series, "axes", "") or "").upper()
            shape = tuple(getattr(series, "shape", ()) or ())

            _channel_detection_log(
                f"Channel detection: TIFF axes = {axes or '?'}",
                verbose_only=True,
            )
            if axes and len(axes) == len(shape):
                # Explicit, length-matched axes metadata is authoritative:
                # find a channel ('C') or sample ('S', e.g. RGB) axis.
                channel_axis = -1
                for code in ("C", "S"):
                    pos = axes.find(code)
                    if pos >= 0:
                        channel_axis = pos
                        break
                if channel_axis >= 0:
                    num_channels = shape[channel_axis]
                    _channel_detection_log(
                        "Channel detection: TIFF metadata "
                        f"-> {num_channels} channels at axis {channel_axis}",
                        verbose_only=True,
                    )
                    return (num_channels, channel_axis)

                # Metadata explicitly lists axes but none is a channel axis
                # (e.g. TZYX): trust it as single-channel rather than letting
                # the shape heuristic mistake T or Z for channels.
                _channel_detection_log(
                    "Channel detection: TIFF metadata has no channel axis "
                    f"(axes={axes}); treating as single channel",
                    verbose_only=True,
                )
                return (1, None)

            if shape:
                return _detect_channels_from_shape(shape)
            return (1, None)

    except Exception as e:  # noqa: BLE001 - reported; treated as single-channel
        print(f"Channel detection: TIFF metadata read failed: {e}")
        return (1, None)


def detect_axes_from_tiff_path(filepath: str) -> str | None:
    """Read TIFF series axes metadata as an uppercase axes string."""
    if not _HAS_TIFFFILE:
        return None

    try:
        with tifffile.TiffFile(filepath) as tif:
            if not tif.series:
                return None

            axes = str(getattr(tif.series[0], "axes", "") or "").upper()
            return axes or None
    except Exception:  # noqa: BLE001 - None means the axes are unknown
        return None


def detect_channels_for_file(
    filepath: str, image_data: Union[np.ndarray, list] | None = None
) -> tuple[int, int | None]:
    """Detect channels using file metadata when available, then data fallback."""
    if filepath.lower().endswith(".zarr") or (
        os.path.isdir(filepath)
        and (
            os.path.exists(os.path.join(filepath, ".zattrs"))
            or os.path.exists(os.path.join(filepath, "zarr.json"))
        )
    ):
        num_channels, channel_axis = detect_channels_from_zarr_path(filepath)
        if num_channels > 1:
            return (num_channels, channel_axis)
        # Authoritative OME axes without a channel axis => single channel.
        # Trust it instead of falling through to the shape heuristic, which
        # would mistake a time or Z axis for channels.
        zarr_axes = detect_axes_from_zarr_path(filepath)
        if zarr_axes and "C" not in zarr_axes.upper():
            return (1, None)

    if _HAS_TIFFFILE and filepath.lower().endswith((".tif", ".tiff")):
        num_channels, channel_axis = detect_channels_from_tiff_path(filepath)
        if num_channels > 1:
            return (num_channels, channel_axis)
        # Same reasoning for TIFF: length-matched axes metadata with no
        # channel/sample axis is authoritative single-channel.
        tiff_axes = detect_axes_from_tiff_path(filepath)
        if tiff_axes and not ({"C", "S"} & set(tiff_axes.upper())):
            return (1, None)

    if image_data is None:
        image_data = load_image_file(filepath)

    return detect_channels_in_image(image_data)


def detect_axes_for_file(
    filepath: str, image_data: Union[np.ndarray, list] | None = None
) -> str | None:
    """Detect the file axes string from metadata when available."""
    if filepath.lower().endswith(".zarr") or (
        os.path.isdir(filepath)
        and (
            os.path.exists(os.path.join(filepath, ".zattrs"))
            or os.path.exists(os.path.join(filepath, "zarr.json"))
        )
    ):
        zarr_axes = detect_axes_from_zarr_path(filepath)
        if zarr_axes:
            return zarr_axes

    if _HAS_TIFFFILE and filepath.lower().endswith((".tif", ".tiff")):
        return detect_axes_from_tiff_path(filepath)

    if image_data is not None and hasattr(image_data, "shape"):
        inferred = {2: "YX", 3: "ZYX", 4: "TZYX", 5: "TCZYX"}
        return inferred.get(image_data.ndim)

    return None


# Dimension-order strings offered by the widget's "Dimension Order" dropdown.
# "Auto" leaves the choice to each processing function, which several of them
# (e.g. instance segmentation) cannot make safely for >2D data.
DIMENSION_ORDER_OPTIONS = [
    "Auto",
    "YX",
    "CYX",
    "TYX",
    "ZYX",
    "CZYX",
    "TCYX",
    "TZYX",
    "ZCYX",
    "TZCYX",
    "TCZYX",
]


def probe_file_shape(filepath: str) -> tuple[int, ...] | None:
    """
    Read an image's array shape from its header, without loading pixel data.

    Used to tell the user up front how many dimensions their files have, so
    "Auto" can be flagged before a batch runs (and fails) rather than after.
    Returns None whenever the shape can't be determined cheaply.
    """
    if not filepath:
        return None

    try:
        if _HAS_TIFFFILE and filepath.lower().endswith((".tif", ".tiff")):
            with tifffile.TiffFile(filepath) as tif:
                if tif.series:
                    return tuple(tif.series[0].shape)
            return None

        is_zarr = filepath.lower().endswith(".zarr") or (
            os.path.isdir(filepath)
            and (
                os.path.exists(os.path.join(filepath, ".zattrs"))
                or os.path.exists(os.path.join(filepath, "zarr.json"))
            )
        )
        if _HAS_ZARR and is_zarr:
            node = zarr.open(filepath, mode="r")
            shape = getattr(node, "shape", None)
            if shape is None:
                # A multiscale group: the full-resolution array is the first
                # dataset of the first multiscale (conventionally "0").
                attrs = _read_zarr_root_attrs(filepath, root=node)
                multiscales = _get_ome_multiscales(attrs)
                keys = []
                if multiscales:
                    keys = [
                        str(d.get("path"))
                        for d in multiscales[0].get("datasets", [])
                        if d.get("path") is not None
                    ]
                for key in keys or ["0"]:
                    try:
                        shape = getattr(node[key], "shape", None)
                    except (KeyError, TypeError):
                        shape = None
                    if shape is not None:
                        break
            return tuple(shape) if shape is not None else None
    except Exception:  # noqa: BLE001 - None means the shape is unknown
        return None

    return None


def suggest_dimension_order(filepath: str) -> str | None:
    """
    Suggest a dimension order for a file from its metadata, or None.

    Only returns a value it is confident about: axes metadata that both
    matches one of the dropdown options and has the same rank as the data
    (many TIFFs carry placeholder axes such as "QQYX", which say nothing),
    or an unambiguous 2D image.
    """
    shape = probe_file_shape(filepath)

    axes = detect_axes_for_file(filepath)
    if axes:
        # TIFF "S" (samples) is the channel axis under a different name.
        axes = axes.upper().replace("S", "C")
        # Uppercased, so this can never match the "Auto" entry itself.
        if axes in DIMENSION_ORDER_OPTIONS and (
            shape is None or len(axes) == len(shape)
        ):
            return axes

    if shape is not None and len(shape) == 2:
        return "YX"

    return None


def function_uses_dimension_order(func) -> bool:
    """Whether a processing function's result depends on the dimension order."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return "dimension_order" in params or "dim_order" in params


def resolve_cellpose_dim_order(
    filepath: str,
    image_data: Union[np.ndarray, list] | None,
    channel_param: str | None,
    dimension_order_hint: str = "Auto",
) -> str:
    """Resolve Cellpose dim_order as a channel-free spatial/time axes string."""
    valid_axes = set("TZYX")
    num_channels, channel_axis = detect_channels_for_file(filepath, image_data)
    if channel_param in (None, "all") and num_channels > 1 and channel_axis is not None:
        raise ValueError(
            "Cellpose-SAM requires a specific channel selection for multichannel inputs. "
            "Select one channel instead of 'All channels'."
        )

    if dimension_order_hint and str(dimension_order_hint).upper() != "AUTO":
        axes = str(dimension_order_hint).upper()
    else:
        axes = detect_axes_for_file(filepath, image_data) or ""

    normalized = axes.replace("C", "")
    if normalized and set(normalized).issubset(valid_axes):
        return normalized

    if normalized and not set(normalized).issubset(valid_axes):
        _channel_detection_log(
            "Cellpose dim_order: ignoring unsupported metadata axes "
            f"'{axes}' and falling back to shape-based inference",
            verbose_only=True,
        )

    if image_data is not None and hasattr(image_data, "ndim"):
        fallback = {2: "YX", 3: "ZYX", 4: "TZYX", 5: "TZYX"}
        resolved = fallback.get(image_data.ndim)
        if resolved:
            return resolved

    return "YX"


def _detect_channels_from_shape(shape) -> tuple[int, int | None]:
    """Heuristic channel detection from array shape alone."""
    _channel_detection_log(
        f"Channel detection: shape heuristic on {shape}",
        verbose_only=True,
    )
    # Prefer axis 1 for common time-series layouts such as TCYX and TCZYX,
    # where axis 0 is usually time and axis 1 is channels.
    if len(shape) >= 4 and 2 <= shape[1] <= 16 and shape[0] > shape[1]:
        return (shape[1], 1)
    # ImageJ-generated TIFF stacks may come through as TZCYX, where the
    # channel axis is the third dimension.
    if (
        len(shape) >= 5
        and 2 <= shape[2] <= 16
        and shape[-1] > shape[2]
        and shape[-2] > shape[2]
    ):
        return (shape[2], 2)
    if len(shape) >= 3 and 2 <= shape[0] <= 16:
        return (shape[0], 0)
    if len(shape) >= 4 and 2 <= shape[1] <= 16:
        return (shape[1], 1)
    if len(shape) >= 5 and 2 <= shape[1] <= 16:
        return (shape[1], 1)
    _channel_detection_log(
        f"Channel detection: No channel dimension found in shape {shape}",
        verbose_only=True,
    )
    return (1, None)


def detect_channels_in_image(image_data: Union[np.ndarray, list]) -> tuple[int, int | None]:
    """
    Detect the number of channels and channel axis in an image.

    Parameters
    ----------
    image_data : np.ndarray or list
        Image data or list of layer data from napari-ome-zarr

    Returns
    -------
    Tuple[int, Optional[int]]
        (num_channels, channel_axis) - number of channels and the axis index,
        or (1, None) if no channel dimension detected
    """
    # Handle multi-layer data from OME-Zarr reader
    if isinstance(image_data, list):
        # Collect image layers
        image_layers = []
        for item in image_data:
            if len(item) == 3:
                data, add_kwargs, layer_type = item
            else:
                continue
            if layer_type == "image":
                image_layers.append((data, add_kwargs))

        # Multiple image layers → each layer is a channel
        if len(image_layers) > 1:
            print(f"Channel detection: {len(image_layers)} separate image layers → treating as channels")
            return (len(image_layers), -1)

        # Single image layer: check channel_axis in kwargs
        if image_layers:
            image, add_kwargs = image_layers[0]
            if isinstance(add_kwargs, dict):
                for key in ("channel_axis",):
                    if key in add_kwargs and add_kwargs[key] is not None:
                        ch_axis = add_kwargs[key]
                        if hasattr(image, "shape") and len(image.shape) > ch_axis:
                            n = image.shape[ch_axis]
                            print(f"Channel detection: channel_axis={ch_axis} from kwargs, {n} channels")
                            return (n, ch_axis)
            # Fall through to shape heuristic using this layer's data
            if hasattr(image, "shape"):
                return _detect_channels_from_shape(image.shape)

        # No usable image layers
        return (1, None)

    # Plain array
    if not hasattr(image_data, "shape"):
        return (1, None)
    return _detect_channels_from_shape(image_data.shape)


# Module-level alias for the shared budget, kept because the streaming tests
# rebind it here to shrink the block.  See ome_output_utils for the rationale.
_STREAM_BLOCK_BYTES = STREAM_BLOCK_BYTES


def _is_lazy_array(obj) -> bool:
    """
    True for Dask-style arrays whose contents are still on disk.

    These carry a full ``shape``/``dtype`` but hold no pixels until computed,
    so they can be sliced and written block by block.
    """
    return (
        obj is not None
        and hasattr(obj, "compute")
        and hasattr(obj, "chunks")
        and hasattr(obj, "shape")
        and hasattr(obj, "dtype")
    )


def _iter_lazy_planes(array, dtype, budget_bytes=None, max_workers=None):
    """
    ``iter_planes_blockwise`` with this module's block budget as the default.

    The indirection exists so the budget is resolved at call time: the
    streaming tests rebind ``_STREAM_BLOCK_BYTES`` here to force many small
    blocks out of a small fixture.
    """
    if budget_bytes is None:
        budget_bytes = _STREAM_BLOCK_BYTES
    yield from iter_planes_blockwise(
        array, dtype, budget_bytes, max_workers
    )


def _write_tiff_output(
    array,
    output_path: str,
    dtype,
    metadata: dict,
    bigtiff: bool,
    max_workers=None,
) -> None:
    """
    Write `array` as an OME-TIFF.

    Dense arrays take the plain ``imwrite`` path.  Lazy arrays are streamed
    plane by plane so a result far larger than RAM (e.g. one channel of a
    multi-hundred-GB split) is never held in memory as a whole.
    """
    if not _is_lazy_array(array):
        tifffile.imwrite(
            output_path,
            np.asarray(array).astype(dtype, copy=False),
            ome=True,
            photometric="minisblack",
            compression="zlib",
            bigtiff=bigtiff,
            metadata=metadata,
        )
        return

    shape = tuple(int(s) for s in array.shape)
    n_planes = max(1, int(np.prod(shape[:-2], dtype=np.int64)))
    print(
        f"💾 Streaming {os.path.basename(output_path)} {shape} "
        f"{np.dtype(dtype)}: {n_planes} plane(s), "
        f"≤{_STREAM_BLOCK_BYTES / 1e6:.0f} MB resident at a time"
    )

    written = 0

    def plane_iterator():
        nonlocal written
        for plane in _iter_lazy_planes(
            array, dtype, max_workers=max_workers
        ):
            yield plane
            written += 1
            if written % 50 == 0 or written == n_planes:
                print(f"   {written}/{n_planes} planes", flush=True)

    stream_planes_to_tiff(
        output_path,
        plane_iterator(),
        shape,
        dtype,
        metadata=metadata,
        bigtiff=bigtiff,
    )


def _resolve_output_dim_order(
    dimension_order_hint: str, channel_was_extracted: bool, ndim: int
) -> str:
    """
    Resolve the correct axes string for a processed output array.

    Blindly slicing a fixed "TCZYX" template (the previous approach) only
    happens to be correct when the output is genuinely 5-D TCZYX; for any
    other ndim it mislabels axes (e.g. a channel-free (T, Z, Y, X) array
    would get "TCZY" — Z mislabeled as a channel, X missing entirely). This
    derives the axes from the user's actual dimension_order hint instead,
    stripping "C" when a single channel was already extracted upstream.
    """
    hint = str(dimension_order_hint or "Auto").upper()
    if hint not in ("AUTO", "NONE", ""):
        resolved = hint.replace("C", "") if channel_was_extracted else hint
        if len(resolved) == ndim:
            return resolved

    return {2: "YX", 3: "ZYX", 4: "TZYX", 5: "TCZYX"}.get(ndim, "YX")


def _resolve_output_scale(source_path: str | None, axes: str) -> tuple:
    """
    Per-axis physical scale for a "regular" (non-label) processed output,
    aligned to `axes` (e.g. "TCZYX"), defaulting to 1.0 on axes without a
    known physical size (T, C, ...).

    write_labels_with_source_metadata already does this for label outputs
    via _extract_source_physical_scale — without it here, a processed
    image's saved scale silently resets to isotropic (1,1,1,...), so it no
    longer occupies the same physical extent as the source when the two are
    viewed together (see _label_inspection.py's per-axis `label_scale`,
    which exists for exactly this reason: two arrays only look the same
    "size" in a viewer if their scale is set correctly, not just their
    pixel shape).
    """
    axes = str(axes or "").upper()
    scale_by_axis = _extract_source_physical_scale(source_path, axes)
    return tuple(scale_by_axis.get(ax, 1.0) for ax in axes)


def save_as_zarr(
    data: np.ndarray,
    filepath: str,
    axes: str = "TCZYX",
    scale: tuple = None,
    chunks: tuple = "auto",
) -> None:
    """
    Save data as OME-Zarr format with metadata

    Parameters
    ----------
    data : np.ndarray
        Image data to save
    filepath : str
        Output path ending in .zarr
    axes : str
        Dimension labels (e.g., 'TCZYX', 'ZYX', 'YX')
    scale : tuple, optional
        Physical scale for each dimension
    chunks : tuple or str
        Chunk size for zarr storage, 'auto' for automatic chunking

    Always writes Zarr v3.  The package requires zarr>=3, whose own default
    is v3, so a v2 branch here only existed to produce output older than
    anything this code can be run with.  Reading v2 is unaffected — sources
    written by other tools are still opened as they always were.
    """

    try:
        import zarr
        from ome_zarr.io import parse_url
        from ome_zarr.scale import Scaler
        from ome_zarr.writer import write_image

        if int(zarr.__version__.split(".")[0]) < 3:
            raise RuntimeError(
                "Zarr v3+ is required. Please upgrade your environment to zarr>=3."
            )

        # Ensure filepath ends with .zarr
        if not filepath.endswith(".zarr"):
            filepath = filepath + ".zarr"

        # Create zarr store
        store = parse_url(filepath, mode="w").store
        root = zarr.group(store=store, zarr_format=3)

        # Infer axes if not provided
        if not axes or len(axes) != data.ndim:
            ndim = data.ndim
            if ndim == 2:
                axes = "YX"
            elif ndim == 3:
                axes = "ZYX"
            elif ndim == 4:
                axes = "CZYX"
            elif ndim == 5:
                axes = "TCZYX"
            else:
                axes = "YX"[-ndim:]  # Fallback

        axes = axes.lower()[: data.ndim]

        # Build scale transformation if provided
        scale_transform = None
        if scale:
            scale_transform = {
                "type": "scale",
                "scale": list(scale),
            }

        # Determine appropriate chunks
        if chunks == "auto":
            # Auto-chunk: keep last 2 dims (Y, X) intact, chunk others
            auto_chunks = list(data.shape)
            for i in range(len(auto_chunks) - 2):
                auto_chunks[i] = 1
            chunks = tuple(auto_chunks)

        # Compress zarr v3 output with zstd: it writes several times faster
        # than gzip -6 at a comparable ratio, and is a core zarr v3 codec so
        # every v3 reader understands it.  Gzip stays as the fallback.
        _storage_opts: dict = {"chunks": chunks}
        for _codec_path, _level in (
            ("ZstdCodec", 3),
            ("GzipCodec", 6),
        ):
            try:
                _codec = getattr(
                    importlib.import_module("zarr.codecs"), _codec_path
                )
                _storage_opts["compressors"] = [_codec(level=_level)]
                break
            except (ImportError, AttributeError, TypeError):
                continue  # no compression if no codec is available

        print(
            f"Saving Zarr: shape={data.shape}, axes={axes}, chunks={chunks}"
        )

        # Write as OME-Zarr
        write_image(
            image=data,
            group=root,
            axes=axes,
            scaler=Scaler(max_layer=0),
            storage_options=_storage_opts,
            **physical_scale_kwargs(scale_transform, axes),
        )

        print(f"Successfully saved OME-Zarr to: {filepath}")

    except ImportError as e:
        print(f"OME-Zarr not available: {e}. Saving as basic Zarr...")
        # Fallback to basic zarr without OME metadata
        import zarr

        if int(zarr.__version__.split(".")[0]) < 3:
            raise RuntimeError(
                "Zarr v3+ is required. Please upgrade your environment to zarr>=3."
            ) from e

        from zarr.codecs import ZstdCodec as _ZstdCodec

        # zarr.save treats every keyword as another array to store, so
        # chunking and compression have to go through create_array.
        try:
            zarr.create_array(
                filepath,
                data=data,
                chunks=chunks,
                compressors=[_ZstdCodec(level=3)],
                overwrite=True,
            )
        except Exception as zarr_error:
            raise ValueError(
                f"Failed to save Zarr: {zarr_error}"
            ) from zarr_error
        print(f"Saved basic Zarr to: {filepath}")
    except Exception as e:
        raise ValueError(f"Failed to save Zarr: {e}") from e


# Below this size a TIFF is just read densely: the lazy path costs roughly an
# order of magnitude in read time (measured 1.4 s vs 0.1 s on a 600-page file),
# which is only worth paying when the dense read is the thing that would not
# fit.  Zarr is always lazy — chunked on disk, so laziness is free there.
_LAZY_TIFF_MIN_BYTES = 2 * 1024 * 1024 * 1024


def _lazy_load_tiff(filepath: str):
    """
    Open a TIFF as a Dask array of YX planes without reading any pixels.

    Returns None when a dense read is the better answer — small files, or
    layouts that do not decompose into whole YX pages — and the caller then
    falls back to ``tifffile.imread``.
    """
    try:
        with tifffile.TiffFile(filepath) as tif:
            series = tif.series[0]
            shape = tuple(int(s) for s in series.shape)
            dtype = np.dtype(series.dtype)
            # A page's position in the file is not always its position in the
            # series (multi-series files, interleaved OME layouts).  Resolve
            # the mapping once, here, while the IFDs are already parsed.
            page_index = [
                int(getattr(page, "index", i))
                for i, page in enumerate(series.pages)
            ]
            # What one page decodes to: (Y, X) for grayscale, (Y, X, S) for
            # contiguous RGB, (S, Y, X) for planar.  Taken from the page
            # itself rather than assumed to be YX, so RGB stacks -- the input
            # RGB to Labels exists for -- load lazily too.
            plane_shape = tuple(int(s) for s in series.keyframe.shape)
    except Exception as exc:  # noqa: BLE001 - reported; falls back to a dense read
        print(f"Lazy TIFF open failed ({exc}); reading densely instead")
        return None

    lead = len(shape) - len(plane_shape)
    if lead < 1 or shape[lead:] != plane_shape:
        # 2D, or pages that are not whole trailing slabs of the series.
        return None
    n_planes = int(np.prod(shape[:lead], dtype=np.int64))
    if n_planes <= 1 or len(page_index) != n_planes:
        # Single-page, or a layout whose pages do not map one-to-one onto
        # the leading axes: not addressable page-wise.
        return None
    if (
        int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        < _LAZY_TIFF_MIN_BYTES
    ):
        return None

    def read_page(index: int) -> np.ndarray:
        # Reopened per read: a TiffFile handle is not safe to share across the
        # worker's threads, and indexing tif.pages avoids the full series scan
        # that tif.series[0].pages would redo on every single page (measured
        # 8.2 s vs 1.4 s over 600 pages).
        with tifffile.TiffFile(filepath) as tif:
            return tif.pages[index].asarray()

    print(
        f"Loading {os.path.basename(filepath)} lazily: {shape} {dtype}, "
        f"{n_planes} pages"
    )
    planes = [
        da.from_delayed(
            dask.delayed(read_page)(index), shape=plane_shape, dtype=dtype
        )
        for index in page_index
    ]
    return da.stack(planes).reshape(shape)


def load_image_file(
    filepath: str, prefer_lazy: bool = False
) -> Union[np.ndarray, list, Any]:
    """
    Load image from file, supporting both TIFF and Zarr formats with proper metadata handling

    `prefer_lazy` is set by callers whose processing function can consume a
    lazy array (see ProcessingWorker.process_file).  For everyone else a TIFF
    is read densely, because the worker would only have to materialize it
    again before calling the function.
    """
    if filepath.lower().endswith(".zarr"):

        # Try to use napari-ome-zarr reader first for proper metadata handling
        if OME_ZARR_AVAILABLE:
            try:
                layer_data_list = load_zarr_with_napari_ome_zarr(filepath)
                if layer_data_list:
                    layer_count = len(layer_data_list)
                    if layer_count == 1:
                        print("Loaded 1 layer from OME-Zarr")
                    else:
                        print(
                            f"Loaded {layer_count} layers from OME-Zarr"
                        )
                    return layer_data_list
            except (
                AttributeError,  # see load_zarr_with_napari_ome_zarr
                ImportError,
                ValueError,
                TypeError,
                OSError,
            ) as e:
                print(
                    f"napari-ome-zarr reader failed: {e}, falling back to basic zarr loading"
                )

        # Fallback to basic zarr loading with dask
        return load_zarr_basic(filepath)
    else:
        # Use tifffile for TIFF files to preserve dimension order
        # (skimage.io.imread may transpose dimensions)
        if _HAS_TIFFFILE and (
            filepath.lower().endswith(".tif")
            or filepath.lower().endswith(".tiff")
        ):
            if prefer_lazy and DASK_AVAILABLE:
                lazy = _lazy_load_tiff(filepath)
                if lazy is not None:
                    return lazy
            return tifffile.imread(filepath)
        else:
            return imread(filepath)


class ProcessedFilesTableWidget(QTableWidget):
    """
    Custom table widget with lazy loading and processing capabilities
    """

    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer

        # Configure table
        self.setColumnCount(2)
        self.setHorizontalHeaderLabels(["Original Files", "Processed Files"])
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        # Track file mappings
        self.file_pairs = {}

        # Currently loaded images (can be multiple for multi-channel)
        self.current_original_images = []
        self.current_processed_images = []

        # For tracking multi-output files
        self.multi_output_files = {}

        # Connect the cellDoubleClicked signal
        self.cellDoubleClicked.connect(self._handle_cell_double_click)

    def add_initial_files(self, file_list: list[str]):
        """
        Add initial files to the table
        """
        # Clear existing rows
        self.setRowCount(0)
        self.file_pairs.clear()
        self.multi_output_files.clear()

        # Add files
        for filepath in file_list:
            row = self.rowCount()
            self.insertRow(row)

            # Original file item
            original_item = QTableWidgetItem(os.path.basename(filepath))
            original_item.setData(Qt.UserRole, filepath)
            self.setItem(row, 0, original_item)

            # Initially empty processed file column
            processed_item = QTableWidgetItem("")
            self.setItem(row, 1, processed_item)

            # Store file pair
            self.file_pairs[filepath] = {
                "original": filepath,
                "processed": None,
                "row": row,
            }

    def update_processed_files(self, processing_info: list[dict]):
        """
        Update table with processed files
        """
        for item in processing_info:
            original_file = item["original_file"]

            # Handle single processed file case
            if "processed_file" in item:
                processed_file = item["processed_file"]

                # Find the corresponding row
                if original_file in self.file_pairs:
                    row = self.file_pairs[original_file]["row"]

                    # Create a single item with the processed file
                    file_name = os.path.basename(processed_file)
                    processed_item = QTableWidgetItem(file_name)
                    processed_item.setData(Qt.UserRole, processed_file)
                    processed_item.setToolTip("Double-click to view")
                    self.setItem(row, 1, processed_item)

                    # Update file pairs
                    self.file_pairs[original_file][
                        "processed"
                    ] = processed_file

            # Handle multi-file output case
            elif "processed_files" in item and item["processed_files"]:
                processed_files = item["processed_files"]

                # Store all processed files for this original file
                self.multi_output_files[original_file] = processed_files

                # Find the corresponding row
                if original_file in self.file_pairs:
                    row = self.file_pairs[original_file]["row"]

                    # Create a ComboBox for selecting outputs
                    combo = QComboBox()
                    for i, file_path in enumerate(processed_files):
                        file_name = os.path.basename(file_path)
                        combo.addItem(f"Channel {i}: {file_name}", file_path)

                    # Connect the combo box to load the selected processed file
                    combo.currentIndexChanged.connect(
                        lambda idx, files=processed_files: self._load_processed_image(
                            files[idx]
                        )
                    )

                    # Add the ComboBox directly to the table cell
                    self.setCellWidget(row, 1, combo)

                    # Update file pairs with first file as default
                    self.file_pairs[original_file]["processed"] = (
                        processed_files[0]
                    )

    def mousePressEvent(self, event):
        """
        Handle mouse click events on the table to load appropriate images
        """
        if event.button() == Qt.LeftButton:
            # Get the item at the click position
            item = self.itemAt(event.pos())
            column = self.columnAt(event.pos().x())
            row = self.rowAt(event.pos().y())

            # Load original image when clicking on first column
            if column == 0 and item:
                filepath = item.data(Qt.UserRole)
                if filepath:
                    self._load_original_image(filepath)

            # Load processed image when clicking on second column (for single output files)
            elif column == 1:
                # Check if this cell has a non-combo-box item (single output)
                cell_item = self.item(row, column)
                if cell_item and cell_item.data(Qt.UserRole):
                    filepath = cell_item.data(Qt.UserRole)
                    if filepath:
                        self._load_processed_image(filepath)
                # Combo boxes are handled by their own event handlers

        super().mousePressEvent(event)

    def _handle_cell_double_click(self, row, column):
        """
        Handle double-click events on cells, particularly for single processed files
        """
        if column == 1:
            item = self.item(row, column)
            if (
                item
            ):  # This means it's a single processed file, not a combo box
                filepath = item.data(Qt.UserRole)
                if filepath:
                    self._load_processed_image(filepath)

    def _clear_current_images(self, image_list):
        """Helper to clear a list of current images"""
        for img_layer in image_list:
            try:
                if img_layer in self.viewer.layers:
                    self.viewer.layers.remove(img_layer)
                else:
                    # Try by name if reference doesn't work
                    layer_names = [layer.name for layer in self.viewer.layers]
                    if img_layer.name in layer_names:
                        self.viewer.layers.remove(img_layer.name)
            except (KeyError, ValueError, AttributeError) as e:
                print(f"Warning: Could not remove layer: {e}")
        image_list.clear()

    def _should_enable_3d_view(self, data):
        """
        Check if 3D view should be enabled based on data dimensions.

        Conservative approach: Only enable 3D view for clearly spatial 3D data (Z-stacks),
        not for time series which should use 2D view with time slider.
        """
        if not hasattr(data, "shape") or len(data.shape) < 3:
            return False

        shape = data.shape

        # If first dimension is channels (2-4), check remaining dims
        if shape[0] >= 2 and shape[0] <= 4:
            meaningful_dims = shape[1:]
        else:
            meaningful_dims = shape

        # Only enable 3D view for data with 4+ dimensions (like TZYX, CZYX)
        # or 3D data with many slices (likely a Z-stack, not time series)
        if len(meaningful_dims) >= 4:
            # TZYX or similar - check Z dimension
            z_dim = meaningful_dims[1] if len(meaningful_dims) >= 4 else 1
            return z_dim > 1
        elif len(meaningful_dims) == 3:
            # Could be ZYX (spatial) or TYX (temporal)
            # Only enable 3D for many slices (likely Z-stack)
            # 10+ slices suggests Z-stack, fewer suggests time series
            first_dim = meaningful_dims[0]
            return first_dim > 10

    def _promote_label_dtype_layers(self, layers):
        """
        napari-ome-zarr's reader (and this app's other loaders) decide
        Image vs Labels from OME-NGFF metadata or a filename heuristic, not
        from dtype — so label-typed arrays (int32/uint32/int64/uint64,
        written by cellpose/Otsu-instance/binary-to-labels/etc.) reopen as
        plain Image layers unless the source has the dedicated NGFF
        `image-label` metadata convention, which this app's own zarr writer
        does not produce. Swap any such Image layer for an equivalent
        Labels layer after the fact, so segmentation results are recognized
        correctly regardless of how/where they were written.
        """
        from napari.layers import Image as _NapariImage

        promoted = []
        for layer in layers:
            if isinstance(layer, _NapariImage) and is_label_image(
                layer.data
            ):
                idx = self.viewer.layers.index(layer)
                name, data, scale, translate = (
                    layer.name,
                    layer.data,
                    layer.scale,
                    layer.translate,
                )
                self.viewer.layers.remove(layer)
                new_layer = self.viewer.add_labels(
                    data, name=name, scale=scale, translate=translate
                )
                new_idx = self.viewer.layers.index(new_layer)
                if new_idx != idx:
                    self.viewer.layers.move(new_idx, idx)
                promoted.append(new_layer)
            else:
                promoted.append(layer)
        return promoted

        return False

    def _load_original_image(self, filepath: str):
        """
        Load original image into viewer with proper multi-channel support using napari-ome-zarr
        """
        self._load_original_layers(filepath)
        # Tracked files are often the input of a QC run, not only an output.
        self._add_tracks_layer(filepath, self.current_original_images)

    def _load_original_layers(self, filepath: str):
        """The image or labels layers of one original file."""
        # Ensure filepath is valid
        if not filepath or not os.path.exists(filepath):
            print(f"Error: File does not exist: {filepath}")
            self.viewer.status = f"Error: File not found: {filepath}"
            return

        # Remove existing original layers
        self._clear_current_images(self.current_original_images)

        # Load new image
        try:
            # Display status while loading
            self.viewer.status = f"Loading {os.path.basename(filepath)}..."

            # For zarr files, use viewer.open() with the napari-ome-zarr plugin directly
            if filepath.lower().endswith(".zarr") and OME_ZARR_AVAILABLE:
                print("Using viewer.open() with napari-ome-zarr plugin")

                # Use napari's built-in open method with the plugin
                # This is exactly what napari does when you open a zarr file
                try:
                    layers = self.viewer.open(
                        filepath, plugin="napari-ome-zarr"
                    )

                    # Track the added layers
                    if layers:
                        if isinstance(layers, list):
                            layers = self._promote_label_dtype_layers(
                                layers
                            )
                            self.current_original_images.extend(layers)
                        else:
                            (layers,) = self._promote_label_dtype_layers(
                                [layers]
                            )
                            self.current_original_images.append(layers)

                        # Check if we should enable 3D view
                        if len(self.current_original_images) > 0:
                            first_layer = self.current_original_images[0]
                            if hasattr(
                                first_layer, "data"
                            ) and self._should_enable_3d_view(
                                first_layer.data
                            ):
                                self.viewer.dims.ndisplay = 3
                                print(
                                    f"Switched to 3D view for data with shape: {first_layer.data.shape}"
                                )

                        self.viewer.status = f"Loaded {len(self.current_original_images)} layers from {os.path.basename(filepath)}"
                        return
                    else:
                        print(
                            "napari-ome-zarr returned no layers, falling back to manual loading"
                        )
                except (
                    AttributeError,  # see load_zarr_with_napari_ome_zarr
                    ImportError,
                    ValueError,
                    TypeError,
                    OSError,
                ) as e:
                    print(
                        f"napari-ome-zarr failed: {e}, falling back to manual loading"
                    )

            # Fallback for non-zarr files or if napari-ome-zarr fails
            # For TIFF, use the scale-aware reader directly (returns the
            # same (data, add_kwargs, layer_type) list format the
            # isinstance(..., list) branch below already handles) instead
            # of load_image_file()'s bare tifffile.imread(), which drops
            # OME PhysicalSize metadata entirely — otherwise an OME-TIFF
            # with real voxel spacing loads at scale=(1,1,1,...) here, a
            # different physical extent than the same data opened as zarr.
            if filepath.lower().endswith((".tif", ".tiff")) and _HAS_TIFFFILE:
                try:
                    image_data = tiff_reader_function(filepath)
                except Exception as e:  # noqa: BLE001 - reported; falls back to load_image_file
                    print(
                        f"Scale-aware TIFF reader failed: {e}, falling back to load_image_file"
                    )
                    image_data = load_image_file(filepath)
            else:
                # Load image using the unified loader function
                image_data = load_image_file(filepath)

            # Handle multi-layer data from OME-Zarr or enhanced basic loading
            if isinstance(image_data, list):
                # Channel-specific colormaps: R, G, B, then additional colors
                channel_colormaps = [
                    "red",
                    "green",
                    "blue",
                    "cyan",
                    "magenta",
                    "yellow",
                    "orange",
                    "purple",
                    "pink",
                    "gray",
                ]

                # This is from napari-ome-zarr reader or enhanced basic loading - add each layer separately
                for layer_idx, layer_info in enumerate(image_data):
                    # Handle different formats of layer_info
                    if isinstance(layer_info, tuple) and len(layer_info) == 3:
                        # Format: (data, add_kwargs, layer_type)
                        data, add_kwargs, layer_type = layer_info
                    elif (
                        isinstance(layer_info, tuple) and len(layer_info) == 2
                    ):
                        # Format: (data, add_kwargs) - assume image type
                        data, add_kwargs = layer_info
                        layer_type = "image"
                    else:
                        # Just data - create minimal kwargs
                        data = layer_info
                        add_kwargs = {}
                        layer_type = "image"

                    base_filename = os.path.basename(filepath)

                    # A label-typed array (uint32/int32/etc.) reported as
                    # "image" by the reader is misclassified — see
                    # _promote_label_dtype_layers for why the readers get
                    # this wrong. Route it to add_labels below instead
                    # (and skip the channel_axis-splitting heuristic, which
                    # doesn't apply to discrete label IDs).
                    if layer_type == "image" and is_label_image(data):
                        layer_type = "labels"

                    if layer_type == "image":
                        # Check if this is a multi-channel image that needs to be split using channel_axis
                        if hasattr(data, "shape") and len(data.shape) >= 3:
                            # Look for a channel dimension (small dimension, typically <= 10)
                            potential_channel_dims = []
                            for dim_idx, dim_size in enumerate(data.shape):
                                if dim_size <= 10 and dim_size > 1:
                                    potential_channel_dims.append(
                                        (dim_idx, dim_size)
                                    )

                            # If we found a potential channel dimension, use napari's channel_axis
                            if potential_channel_dims:
                                # Use the first potential channel dimension
                                channel_axis, num_channels = (
                                    potential_channel_dims[0]
                                )
                                print(
                                    f"Using napari channel_axis={channel_axis} for {num_channels} channels"
                                )

                                # Let napari handle channel splitting automatically with proper colormaps
                                layers = self.viewer.add_image(
                                    data,
                                    channel_axis=channel_axis,
                                    name=f"Original: {base_filename}",
                                    blending="additive",
                                )

                                # Track all the layers napari created
                                if isinstance(layers, list):
                                    self.current_original_images.extend(layers)
                                else:
                                    self.current_original_images.append(layers)

                                continue  # Skip the normal single-layer processing

                        # Normal single-layer processing (no channel splitting needed)
                        # Override/set colormap for proper channel assignment
                        if "colormap" not in add_kwargs:
                            add_kwargs["colormap"] = (
                                channel_colormaps[layer_idx]
                                if layer_idx < len(channel_colormaps)
                                else "gray"
                            )

                        if "blending" not in add_kwargs:
                            add_kwargs["blending"] = (
                                "additive"  # Enable proper multi-channel blending
                            )

                        # Ensure proper naming
                        if "name" not in add_kwargs or not add_kwargs["name"]:
                            add_kwargs["name"] = (
                                f"C{layer_idx+1}: {base_filename}"
                            )

                        layer = self.viewer.add_image(data, **add_kwargs)
                        self.current_original_images.append(layer)

                    elif layer_type == "labels":
                        if "name" not in add_kwargs or not add_kwargs["name"]:
                            add_kwargs["name"] = (
                                f"Labels{layer_idx+1}: {base_filename}"
                            )

                        layer = self.viewer.add_labels(data, **add_kwargs)
                        self.current_original_images.append(layer)

                # Switch to 3D view if data has meaningful 3D dimensions
                if len(self.current_original_images) > 0:
                    # Get the first layer's data safely
                    first_layer = self.current_original_images[0]
                    if hasattr(first_layer, "data"):
                        first_layer_data = first_layer.data
                        if self._should_enable_3d_view(first_layer_data):
                            self.viewer.dims.ndisplay = 3
                            print(
                                f"Switched to 3D view for data with shape: {first_layer_data.shape}"
                            )

                self.viewer.status = f"Loaded {len(self.current_original_images)} channels from {os.path.basename(filepath)}"
                return

            # Handle single image data (TIFF or simple zarr)
            image = image_data

            # Remove singletons if it's a numpy array
            if hasattr(image, "squeeze") and not hasattr(image, "chunks"):
                image = np.squeeze(image)

            # Don't automatically split channels - let napari handle with sliders
            # This avoids confusion between channels (C) and time (T) dimensions
            # Users can manually split if needed using the "Split Color Channels" function
            base_filename = os.path.basename(filepath)
            # check if label image by checking image dtype
            is_label = is_label_image(image)

            if is_label:
                if hasattr(image, "astype"):
                    image = image.astype(np.uint32)
                layer = self.viewer.add_labels(
                    image, name=f"Labels: {base_filename}"
                )
            else:
                layer = self.viewer.add_image(
                    image, name=f"Original: {base_filename}"
                )

            self.current_original_images.append(layer)

            # Don't automatically switch to 3D view - let user decide
            # napari will show appropriate sliders for all dimensions

            self.viewer.status = f"Loaded {base_filename}"

        except (ValueError, TypeError, OSError, ImportError) as e:
            print(f"Error loading original image {filepath}: {e}")
            import traceback

            traceback.print_exc()
            self.viewer.status = f"Error processing {filepath}: {e}"

    def _load_processed_image(self, filepath: str):
        """
        Load processed image into viewer with multi-channel support and ensure it's always shown on top
        Also handles points data from spot detection functions, and adds a
        Tracks layer on top of tracked labels.
        """
        self._load_processed_layers(filepath)
        self._add_tracks_layer(filepath, self.current_processed_images)

    def _add_tracks_layer(self, filepath: str, layers: list):
        """
        Show a tracker's output as tracks, not only as recoloured labels.

        ``layers`` is the list the file's layers were just added to; the
        Tracks layer joins it, so it is removed with them.
        """
        from napari_tmidas.processing_functions.track_qc import (
            is_tracked_output,
            load_tracks_for_labels,
        )

        if not filepath or not is_tracked_output(filepath):
            return
        from napari.layers import Labels as _NapariLabels

        labels = next(
            (
                layer
                for layer in layers
                if isinstance(layer, _NapariLabels) and layer.ndim >= 3
            ),
            None,
        )
        if labels is None:
            return
        name = os.path.basename(str(filepath).rstrip("/"))
        try:
            data, graph, source = load_tracks_for_labels(filepath, labels.ndim)
            if data is None:
                self.viewer.status = f"No tracks shown for {name}: {source}"
                return
            layer = self.viewer.add_tracks(
                data,
                graph=graph,
                name=f"Tracks: {name}",
                scale=labels.scale,
                translate=labels.translate,
                tail_length=10,
            )
        except Exception as exc:  # noqa: BLE001 - never break the labels display
            print(f"Could not add tracks for {name}: {exc}")
            return
        layers.append(layer)
        n_tracks = len(np.unique(data[:, 0]))
        self.viewer.status = f"Loaded {name} with {n_tracks} tracks ({source})"

    def _load_processed_layers(self, filepath: str):
        """The image, labels or points layers of one processed file."""
        # Ensure filepath is valid
        if not filepath or not os.path.exists(filepath):
            print(f"Error: File does not exist: {filepath}")
            self.viewer.status = f"Error: File not found: {filepath}"
            return

        # Remove existing processed layers
        self._clear_current_images(self.current_processed_images)

        # Special handling for .npy files (likely points data from spot detection)
        if filepath.lower().endswith(".npy"):
            try:
                data = np.load(filepath)

                # Check if this is points data
                if (
                    isinstance(data, np.ndarray)
                    and data.ndim == 2
                    and data.shape[1] in [2, 3]  # 2D or 3D coordinates
                    and data.dtype in [np.float32, np.float64]
                ):  # Coordinate data

                    print(f"Loading points data: {data.shape} points")

                    # Determine if 2D or 3D points
                    is_3d = data.shape[1] == 3

                    # Set appropriate point properties
                    point_properties = {
                        "size": 8,
                        "symbol": "ring",
                        "opacity": 1,
                        "face_color": [1.0, 0.5, 0.2],
                        "border_color": [1.0, 0.5, 0.2],
                    }

                    if is_3d:
                        point_properties["out_of_slice_display"] = True

                    # Add points layer
                    points_layer = self.viewer.add_points(
                        data,
                        name=f"Spots ({os.path.basename(filepath)})",
                        **point_properties,
                    )

                    # Track the layer
                    self.current_processed_images = [points_layer]

                    self.viewer.status = f"Loaded {len(data)} spots from {os.path.basename(filepath)}"
                    print(
                        f"Successfully loaded {len(data)} spots as points layer"
                    )
                    return

                else:
                    print(
                        "NPY file doesn't contain points data, treating as image"
                    )
                    # Fall through to regular image loading

            except (OSError, ValueError, AttributeError) as e:
                print(f"Error loading NPY file as points: {e}")
                # Fall through to regular image loading

        # Load new image (original logic)
        try:
            # Display status while loading
            self.viewer.status = f"Loading {os.path.basename(filepath)}..."

            # For zarr files, use viewer.open() with the napari-ome-zarr plugin directly
            if filepath.lower().endswith(".zarr") and OME_ZARR_AVAILABLE:
                print(
                    "Using viewer.open() with napari-ome-zarr plugin for processed image"
                )

                # Use napari's built-in open method with the plugin
                try:
                    # napari-ome-zarr may return colormap=[] when omero
                    # channels have no color field; that empty list causes
                    # split_channels to crash because it expects one colormap
                    # per channel.  Use the reader directly so we can patch
                    # the kwargs before handing them to the viewer.
                    from napari_ome_zarr import napari_get_reader as _ozr
                    _reader_fn = _ozr(filepath)
                    if _reader_fn is not None:
                        _layer_data = _reader_fn(filepath)
                        layers = []
                        for _data, _kwargs, _ltype in _layer_data:
                            # Processed resized zarrs are typically modest in
                            # size; loading level-0 directly avoids napari
                            # selecting coarser pyramid levels, which can make
                            # them appear blurrier than expected.
                            if isinstance(_data, list) and len(_data) > 0:
                                _data = _data[0]
                                _kwargs.pop("multiscale", None)
                                _kwargs["multiscale"] = False
                            # Drop empty colormap list so napari uses
                            # its own defaults per channel.
                            if isinstance(_kwargs.get("colormap"), list) and len(_kwargs["colormap"]) == 0:
                                _kwargs.pop("colormap")
                            # Use nearest interpolation in 3D so voxels stay
                            # sharp; the default 'linear' trilinear blurs the
                            # volume render even when the 2D slices look fine.
                            _kwargs["interpolation3d"] = "nearest"
                            _added = self.viewer._add_layer_from_data(
                                _data, _kwargs, _ltype
                            )
                            layers.extend(_added)
                    else:
                        layers = self.viewer.open(
                            filepath, plugin="napari-ome-zarr"
                        )

                    # Track the added layers and rename them as processed
                    if layers:
                        if isinstance(layers, list):
                            layers = self._promote_label_dtype_layers(
                                layers
                            )
                            for layer in layers:
                                layer.name = f"Processed {layer.name}"
                                # Force level-0 in case napari still treats
                                # the layer as multiscale internally
                                if hasattr(layer, "data_level"):
                                    layer.data_level = 0
                                self.current_processed_images.append(layer)
                        else:
                            (layers,) = self._promote_label_dtype_layers(
                                [layers]
                            )
                            layers.name = f"Processed {layers.name}"
                            self.current_processed_images.append(layers)

                        # Switch to 3D view if data has meaningful 3D dimensions
                        if len(self.current_processed_images) > 0:
                            first_layer = self.current_processed_images[0]
                            if hasattr(first_layer, "data"):
                                first_layer_data = first_layer.data
                                if self._should_enable_3d_view(
                                    first_layer_data
                                ):
                                    self.viewer.dims.ndisplay = 3
                                    print(
                                        f"Switched to 3D view for processed data with shape: {first_layer_data.shape}"
                                    )

                        # Reset camera so napari selects the appropriate
                        # pyramid level for the loaded data size.
                        with contextlib.suppress(Exception):
                            self.viewer.reset_view()

                        # Move all processed layers to top
                        for layer in self.current_processed_images:
                            if layer in self.viewer.layers:
                                layer_index = self.viewer.layers.index(layer)
                                if layer_index < len(self.viewer.layers) - 1:
                                    self.viewer.layers.move(
                                        layer_index,
                                        len(self.viewer.layers) - 1,
                                    )

                        self.viewer.status = f"Loaded {len(self.current_processed_images)} processed layers from {os.path.basename(filepath)}"
                        return
                    else:
                        print(
                            "napari-ome-zarr returned no layers for processed image, falling back"
                        )
                except (
                    AttributeError,  # see load_zarr_with_napari_ome_zarr
                    ImportError,
                    ValueError,
                    TypeError,
                    OSError,
                ) as e:
                    print(
                        f"napari-ome-zarr failed for processed image: {e}, falling back"
                    )

            # Fallback for non-zarr files or if napari-ome-zarr fails
            # For TIFF, use the scale-aware reader directly (returns the
            # same (data, add_kwargs, layer_type) list format the
            # isinstance(..., list) branch below already handles) instead
            # of load_image_file()'s bare tifffile.imread(), which drops
            # OME PhysicalSize metadata entirely — otherwise an OME-TIFF
            # with real voxel spacing loads at scale=(1,1,1,...) here, a
            # different physical extent than the same data opened as zarr.
            if filepath.lower().endswith((".tif", ".tiff")) and _HAS_TIFFFILE:
                try:
                    image_data = tiff_reader_function(filepath)
                except Exception as e:  # noqa: BLE001 - reported; falls back to load_image_file
                    print(
                        f"Scale-aware TIFF reader failed: {e}, falling back to load_image_file"
                    )
                    image_data = load_image_file(filepath)
            else:
                # Load image using the unified loader function
                image_data = load_image_file(filepath)

            # Handle multi-layer data from OME-Zarr or enhanced basic loading
            if isinstance(image_data, list):
                # Channel-specific colormaps: R, G, B, then additional colors
                channel_colormaps = [
                    "red",
                    "green",
                    "blue",
                    "cyan",
                    "magenta",
                    "yellow",
                    "orange",
                    "purple",
                    "pink",
                    "gray",
                ]

                # This is from napari-ome-zarr reader or enhanced basic loading - add each layer separately
                for layer_idx, layer_info in enumerate(image_data):
                    # Handle different formats of layer_info
                    if isinstance(layer_info, tuple) and len(layer_info) == 3:
                        # Format: (data, add_kwargs, layer_type)
                        data, add_kwargs, layer_type = layer_info
                    elif (
                        isinstance(layer_info, tuple) and len(layer_info) == 2
                    ):
                        # Format: (data, add_kwargs) - assume image type
                        data, add_kwargs = layer_info
                        layer_type = "image"
                    else:
                        # Just data - create minimal kwargs
                        data = layer_info
                        add_kwargs = {}
                        layer_type = "image"

                    # Ensure proper naming and colormaps for processed images
                    filename = os.path.basename(filepath)

                    # A label-typed array (uint32/int32/etc.) reported as
                    # "image" by the reader is misclassified — see
                    # _promote_label_dtype_layers for why the readers get
                    # this wrong. Route it to add_labels below instead
                    # (and skip the channel_axis-splitting heuristic, which
                    # doesn't apply to discrete label IDs).
                    if layer_type == "image" and is_label_image(data):
                        layer_type = "labels"

                    if layer_type == "image":
                        # Check if this is a multi-channel image that needs to be split using channel_axis
                        if hasattr(data, "shape") and len(data.shape) >= 3:
                            # Look for a channel dimension (small dimension, typically <= 10)
                            potential_channel_dims = []
                            for dim_idx, dim_size in enumerate(data.shape):
                                if dim_size <= 10 and dim_size > 1:
                                    potential_channel_dims.append(
                                        (dim_idx, dim_size)
                                    )

                            # If we found a potential channel dimension, use napari's channel_axis
                            if potential_channel_dims:
                                # Use the first potential channel dimension
                                channel_axis, num_channels = (
                                    potential_channel_dims[0]
                                )
                                print(
                                    f"Using napari channel_axis={channel_axis} for {num_channels} processed channels"
                                )

                                # Let napari handle channel splitting automatically with proper colormaps
                                layers = self.viewer.add_image(
                                    data,
                                    channel_axis=channel_axis,
                                    name=f"Processed: {filename}",
                                    blending="additive",
                                )

                                # Track all the layers napari created
                                if isinstance(layers, list):
                                    self.current_processed_images.extend(
                                        layers
                                    )
                                else:
                                    self.current_processed_images.append(
                                        layers
                                    )

                                continue  # Skip the normal single-layer processing

                        # Normal single-layer processing (no channel splitting needed)
                        # Override/set colormap for proper channel assignment
                        if "colormap" not in add_kwargs:
                            add_kwargs["colormap"] = (
                                channel_colormaps[layer_idx]
                                if layer_idx < len(channel_colormaps)
                                else "gray"
                            )

                        if "blending" not in add_kwargs:
                            add_kwargs["blending"] = "additive"

                        # Ensure proper naming for processed images
                        if "name" not in add_kwargs or not add_kwargs["name"]:
                            add_kwargs["name"] = (
                                f"Processed C{layer_idx+1}: {filename}"
                            )
                        elif not add_kwargs["name"].startswith("Processed"):
                            add_kwargs["name"] = (
                                f"Processed {add_kwargs['name']}"
                            )

                        layer = self.viewer.add_image(data, **add_kwargs)
                        self.current_processed_images.append(layer)

                    elif layer_type == "labels":
                        if "name" not in add_kwargs or not add_kwargs["name"]:
                            add_kwargs["name"] = (
                                f"Processed Labels{layer_idx+1}: {filename}"
                            )
                        elif not add_kwargs["name"].startswith("Processed"):
                            add_kwargs["name"] = (
                                f"Processed {add_kwargs['name']}"
                            )

                        layer = self.viewer.add_labels(data, **add_kwargs)
                        self.current_processed_images.append(layer)

                # Switch to 3D view if data has meaningful 3D dimensions
                if len(self.current_processed_images) > 0:
                    # Get the first layer's data safely
                    first_layer = self.current_processed_images[0]
                    if hasattr(first_layer, "data"):
                        first_layer_data = first_layer.data
                        if self._should_enable_3d_view(first_layer_data):
                            self.viewer.dims.ndisplay = 3
                            print(
                                f"Switched to 3D view for processed data with shape: {first_layer_data.shape}"
                            )

                # Move all processed layers to top
                for layer in self.current_processed_images:
                    if layer in self.viewer.layers:
                        layer_index = self.viewer.layers.index(layer)
                        if layer_index < len(self.viewer.layers) - 1:
                            self.viewer.layers.move(
                                layer_index, len(self.viewer.layers) - 1
                            )

                self.viewer.status = f"Loaded {len(self.current_processed_images)} processed channels from {os.path.basename(filepath)}"
                return

            # Handle single image data
            image = image_data

            # Remove singletons if it's a numpy array
            if hasattr(image, "squeeze") and not hasattr(image, "chunks"):
                image = np.squeeze(image)

            # Don't automatically split channels - let napari handle with sliders
            # This avoids confusion between channels (C) and time (T) dimensions
            filename = os.path.basename(filepath)
            # Check if image dtype indicates labels
            is_label = is_label_image(image)

            # Add the layer using the appropriate method
            if is_label:
                # Ensure it's an appropriate dtype for labels
                if hasattr(image, "astype") and not np.issubdtype(
                    image.dtype, np.integer
                ):
                    image = image.astype(np.uint32)

                layer = self.viewer.add_labels(
                    image, name=f"Processed Labels: {filename}"
                )
            else:
                layer = self.viewer.add_image(
                    image, name=f"Processed: {filename}"
                )

            self.current_processed_images.append(layer)

            # Don't automatically switch to 3D view - let user decide
            # napari will show appropriate sliders for all dimensions

            # Move the processed layer to the top of the stack
            if layer in self.viewer.layers:
                layer_index = self.viewer.layers.index(layer)
                if layer_index < len(self.viewer.layers) - 1:
                    self.viewer.layers.move(
                        layer_index, len(self.viewer.layers) - 1
                    )

            # Update status with success message
            self.viewer.status = f"Loaded {filename} (moved to top layer)"

        except (ValueError, TypeError, OSError, ImportError) as e:
            print(f"Error loading processed image {filepath}: {e}")
            import traceback

            traceback.print_exc()
            self.viewer.status = f"Error processing {filepath}: {e}"

    def _load_image(self, filepath: str):
        """
        Legacy method kept for compatibility
        """
        self._load_original_image(filepath)


def convert_parameter_value(param_info: dict[str, Any], value, strict: bool = False):
    """
    Convert a raw parameter value (widget text or a recorded value) to the
    type the registry declares for it.

    A value that does not convert is kept as it is, which is what the batch
    widget has always passed on. With ``strict`` it raises ``ValueError``
    instead, unless the value is one of the parameter's listed options.
    """
    param_type = param_info.get("type")
    if param_info.get("widget_type") == "channel_selector":
        if value == "all":
            return "all"
        try:
            return int(value)
        except (ValueError, TypeError):
            return value
    if value is None or not callable(param_type) or param_type is str:
        return value
    if param_type is bool and isinstance(value, str):
        if value.strip().lower() in ("true", "1", "yes"):
            return True
        if value.strip().lower() in ("false", "0", "no", ""):
            return False
    try:
        return param_type(value)
    except (ValueError, TypeError) as exc:
        options = param_info.get("options") or param_info.get("choices") or []
        if not strict or str(value) in [str(o) for o in options]:
            return value
        raise ValueError(
            f"{value!r} cannot be converted to {getattr(param_type, '__name__', param_type)}"
        ) from exc


class ParameterWidget(QWidget):
    """
    Widget to display and edit processing function parameters
    """

    # Signal to notify when use_cpu parameter changes
    use_cpu_changed = Signal(bool)

    def __init__(self, parameters: dict[str, dict[str, Any]], function_name: str = ""):
        super().__init__()

        self.parameters = parameters
        self.param_widgets = {}
        self.function_name = function_name  # Store function name for label file handling
        self.file_list = []  # Will be set when files are loaded

        # Use VBoxLayout to stack parameters vertically with descriptions
        main_layout = QVBoxLayout()
        self.setLayout(main_layout)

        # Create widgets for each parameter
        for param_name, param_info in parameters.items():
            param_type = param_info.get("type")
            default_value = param_info.get("default")
            min_value = param_info.get("min")
            max_value = param_info.get("max")
            step_value = param_info.get("step")
            description = param_info.get("description", "")
            # Support both legacy `options` and common `choices` keys.
            options = param_info.get("options") or param_info.get("choices")
            widget_type = param_info.get("widget_type")  # For special widgets

            # Create a container for this parameter
            param_container = QWidget()
            param_layout = QVBoxLayout()
            param_layout.setContentsMargins(0, 5, 0, 5)
            param_container.setLayout(param_layout)

            # Create a horizontal layout for label and widget
            input_layout = QHBoxLayout()

            # Add parameter name label (no description here)
            name_label = QLabel(f"{param_name}:")
            name_label.setMinimumWidth(120)
            input_layout.addWidget(name_label)

            # Create appropriate widget based on parameter type or widget_type
            if widget_type == "channel_selector":
                # Create a combo box for channel selection
                # Will be populated dynamically when images are loaded
                widget = QComboBox()
                widget.addItem("All channels", "all")
                widget.setToolTip("Select which channel(s) to process")
                # Store reference to update later
                self._channel_selector_widget = widget
            elif options:
                # Use QComboBox for parameters with predefined options
                widget = QComboBox()
                widget.addItems([str(opt) for opt in options])
                if default_value is not None:
                    index = widget.findText(str(default_value))
                    if index >= 0:
                        widget.setCurrentIndex(index)
            elif param_type is int:
                widget = QSpinBox()
                if min_value is not None:
                    widget.setMinimum(min_value)
                if max_value is not None:
                    widget.setMaximum(max_value)
                if step_value is not None:
                    widget.setSingleStep(step_value)
                if default_value is not None:
                    widget.setValue(default_value)
            elif param_type is float:
                widget = QDoubleSpinBox()
                if min_value is not None:
                    widget.setMinimum(min_value)
                if max_value is not None:
                    widget.setMaximum(max_value)
                widget.setDecimals(3)
                if step_value is not None:
                    widget.setSingleStep(step_value)
                else:
                    widget.setSingleStep(0.1)  # Default step for floats
                if default_value is not None:
                    widget.setValue(default_value)
            elif param_type is bool:
                # Use checkbox for boolean parameters
                widget = QCheckBox()
                if default_value is not None:
                    widget.setChecked(bool(default_value))
                # Connect use_cpu parameter to signal
                if param_name == "use_cpu":
                    widget.stateChanged.connect(
                        # stateChanged delivers a plain int; under PyQt6
                        # Qt.Checked is a Python enum that never equals
                        # one, so normalise before comparing.
                        lambda state: self.use_cpu_changed.emit(
                            Qt.CheckState(state) == Qt.CheckState.Checked
                        )
                    )
            else:
                # Default to text input for other types
                widget = QLineEdit(
                    str(default_value) if default_value is not None else ""
                )
                # Make wider for certain parameters
                if (
                    param_info.get("wide_input", False)
                    or "suffix" in param_name.lower()
                    or "pattern" in param_name.lower()
                ):
                    widget.setMinimumWidth(300)
                # Connect label_pattern widget to trigger channel detection refresh
                if param_name == "label_pattern" and "trackastra" in self.function_name.lower():
                    widget.textChanged.connect(self._on_label_pattern_changed)

            input_layout.addWidget(widget)
            input_layout.addStretch()
            param_layout.addLayout(input_layout)

            # Add description label below the input widget with word wrap
            if description:
                desc_label = QLabel(description)
                desc_label.setWordWrap(True)
                desc_label.setStyleSheet(
                    "color: gray; font-size: 10px; padding-left: 10px;"
                )
                # Wider description for wide input parameters
                if (
                    param_info.get("wide_input", False)
                    or "suffix" in param_name.lower()
                ):
                    desc_label.setMaximumWidth(600)  # Wider for wide inputs
                else:
                    desc_label.setMaximumWidth(400)  # Prevent excessive width
                param_layout.addWidget(desc_label)

            main_layout.addWidget(param_container)
            self.param_widgets[param_name] = widget

    def get_parameter_values(self) -> dict[str, Any]:
        """
        Get current parameter values from widgets
        """
        values = {}
        for param_name, widget in self.param_widgets.items():
            param_info = self.parameters[param_name]

            if isinstance(widget, QComboBox):
                # The channel selector keeps its value in the item data;
                # other dropdowns show it as text.
                if param_info.get("widget_type") == "channel_selector":
                    raw = widget.currentData()
                else:
                    raw = widget.currentText()
                values[param_name] = convert_parameter_value(param_info, raw)
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                values[param_name] = widget.value()
            elif isinstance(widget, QCheckBox):
                values[param_name] = widget.isChecked()
            else:
                values[param_name] = convert_parameter_value(
                    param_info, widget.text()
                )

        return values

    def apply_parameter_values(self, values: dict[str, Any]):
        """Apply parameter values to existing widgets when keys are present."""
        for param_name, raw_value in (values or {}).items():
            if param_name not in self.param_widgets:
                continue

            widget = self.param_widgets[param_name]
            param_info = self.parameters.get(param_name, {})
            param_type = param_info.get("type", str)
            widget_type = param_info.get("widget_type")

            try:
                if isinstance(widget, QComboBox):
                    if widget_type == "channel_selector":
                        target = "all" if raw_value in ("all", None) else str(raw_value)
                        idx = widget.findData(target)
                        if idx < 0:
                            idx = widget.findData(raw_value)
                        if idx >= 0:
                            widget.setCurrentIndex(idx)
                    else:
                        idx = widget.findText(str(raw_value))
                        if idx >= 0:
                            widget.setCurrentIndex(idx)
                elif isinstance(widget, QCheckBox):
                    widget.setChecked(bool(raw_value))
                elif isinstance(widget, QSpinBox):
                    widget.setValue(int(raw_value))
                elif isinstance(widget, QDoubleSpinBox):
                    widget.setValue(float(raw_value))
                elif isinstance(widget, QLineEdit):
                    widget.setText(
                        "" if raw_value is None else str(param_type(raw_value))
                    )
            except Exception:  # noqa: BLE001 - invalid saved value, keep the widget's current one
                # Ignore invalid values and keep current/default widget value.
                continue

    def update_channel_selector(self, file_list: list[str]):
        """
        Update the channel selector widget based on the loaded files.
        Detects channels in the first file and updates the dropdown.
        For TrackAstra tracking with label files, automatically reloads the
        corresponding raw file for proper channel detection.
        """
        if not hasattr(self, "_channel_selector_widget"):
            return

        channel_widget = self._channel_selector_widget
        previous_data = channel_widget.currentData()
        channel_widget.clear()
        channel_widget.addItem("All channels", "all")

        if not file_list:
            return

        try:
            first_file = file_list[0]
            _channel_detection_log(
                f"Channel detection: Examining {os.path.basename(first_file)}",
                verbose_only=True,
            )

            # Special handling for TrackAstra with label files:
            # Try to reload the corresponding raw file for channel detection
            if "trackastra" in self.function_name.lower():
                # Get the label pattern from function parameters (primary source)
                label_pattern = None
                if self.parameters and "label_pattern" in self.parameters:
                    label_pattern = self.parameters["label_pattern"].get("default")

                # Build list of patterns to try: parameter first, then common fallbacks
                basename = os.path.basename(first_file)
                patterns_to_try = []
                if label_pattern:
                    patterns_to_try.append(label_pattern)
                # Add fallback patterns if configured pattern doesn't match
                if not label_pattern or label_pattern not in basename:
                    patterns_to_try.extend(["_labels.tif", "_label.tif"])

                # Try to detect and find raw file
                for pattern in patterns_to_try:
                    if pattern and pattern in basename:
                        _channel_detection_log(
                            "  TrackastraTracking detected label file "
                            f"(pattern: {pattern}), looking for corresponding raw file...",
                            verbose_only=True,
                        )
                        candidate = first_file.replace(pattern, "")
                        if not candidate.endswith(".tif"):
                            candidate = candidate + ".tif"
                        if os.path.exists(candidate):
                            _channel_detection_log(
                                f"  Found raw file: {os.path.basename(candidate)}",
                                verbose_only=True,
                            )
                            first_file = candidate
                        break

            image_data = None
            if not (_HAS_TIFFFILE and first_file.lower().endswith((".tif", ".tiff"))):
                image_data = load_image_file(first_file)
                if isinstance(image_data, list):
                    _channel_detection_log(
                        f"Channel detection: Got {len(image_data)} layers from loader",
                        verbose_only=True,
                    )
                    for i, item in enumerate(image_data):
                        if len(item) == 3:
                            d, kw, lt = item
                            _channel_detection_log(
                                f"  Layer {i}: type={lt}, shape={getattr(d, 'shape', '?')}, "
                                f"kwargs_keys={list(kw.keys()) if isinstance(kw, dict) else '?'}",
                                verbose_only=True,
                            )
                elif hasattr(image_data, "shape"):
                    _channel_detection_log(
                        f"Channel detection: Image shape={image_data.shape}",
                        verbose_only=True,
                    )

            num_channels, channel_axis = detect_channels_for_file(first_file, image_data)

            _channel_detection_log(
                f"Channel detection: {os.path.basename(first_file)} -> {num_channels} channel(s)"
            )

            if num_channels > 1:
                for i in range(num_channels):
                    channel_widget.addItem(f"Channel {i}", str(i))
                _channel_detection_log(
                    f"Channel selector: added {num_channels} channel options",
                    verbose_only=True,
                )

        except Exception as e:  # noqa: BLE001 - reported; the widget stays usable without channels
            print(f"✗ Channel detection failed: {e}")
            import traceback
            traceback.print_exc()
        # Preserve prior user selection when possible instead of always
        # resetting to "All channels" on refresh.
        if previous_data is not None:
            prev_idx = channel_widget.findData(previous_data)
            if prev_idx >= 0:
                channel_widget.setCurrentIndex(prev_idx)

    def _on_label_pattern_changed(self, new_pattern: str):
        """
        Called when label_pattern text box changes.
        Re-triggers channel detection with the new label pattern.
        """
        if self.file_list:
            print(f"Label pattern changed to: {new_pattern}")
            self.update_channel_selector(self.file_list)


def find_matching_files(input_folder: str, input_suffix: str) -> list[str]:
    """Files directly in ``input_folder`` ending in one of the comma-separated
    suffixes (``.tif`` when none is given)."""
    suffixes = [s.strip() for s in (input_suffix or "").split(",") if s.strip()]
    if not suffixes:
        suffixes = [".tif"]  # Fallback to tif if no valid suffixes
    return [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if any(f.endswith(suffix) for suffix in suffixes)
    ]


@magicgui(
    call_button="Find and Index Image Files",
    input_folder={
        "widget_type": "LineEdit",
        "label": "Select Folder",
        "value": "",
    },
    input_suffix={
        "label": "File Suffix (Example: .tif,.zarr)",
        "value": ".tif,.zarr",
    },
)
def file_selector(
    viewer: napari.Viewer, input_folder: str, input_suffix: str = ".tif,.zarr"
) -> list[str]:
    """
    Find files in a specified input folder with a given suffix and prepare for batch processing.
    """
    # Validate input_folder
    if not os.path.isdir(input_folder):
        viewer.status = f"Invalid input folder: {input_folder}"
        return []

    matching_files = find_matching_files(input_folder, input_suffix)

    # Create a results widget with batch processing option
    results_widget = FileResultsWidget(
        viewer,
        matching_files,
        input_folder=input_folder,
        input_suffix=input_suffix,
    )

    # Add the results widget to the Napari viewer
    viewer.window.add_dock_widget(
        results_widget, name="Interactive Table", area="right"
    )

    # Update viewer status
    viewer.status = f"Found {len(matching_files)} files"

    return matching_files


# Create a modified file_selector with browse button
if _HAS_MAGICGUI and _HAS_QTPY:
    file_selector = add_browse_button_to_folder_field(
        file_selector, "input_folder"
    )


def resolve_thread_count(processing_func, param_values, requested):
    """
    How many files a batch run processes at once, and a status line saying
    why. Shared by the batch widget and workflow replay.
    """
    worker_thread_count = max(1, int(requested or 1))

    # Check if function should run single-threaded
    if (
        hasattr(processing_func, "thread_safe")
        and not processing_func.thread_safe
    ):
        return 1, "Processing with a single thread (function is not thread-safe)"
    # GPU-distributable functions (e.g. Trackastra, HOCT) run one subprocess
    # per file, each pinned to its own GPU, so run as many concurrently as
    # there are GPUs to spread the batch across all cards. Each such module
    # defines its own `_detect_gpu_ids` (honouring its own env var override,
    # e.g. TRACKASTRA_GPUS vs HOCT_GPUS), so resolve it from the processing
    # function's own module rather than hardcoding one tracker's module.
    if getattr(processing_func, "supports_gpu_distribution", False):
        try:
            func_module = importlib.import_module(processing_func.__module__)
            detect_gpu_ids = getattr(func_module, "_detect_gpu_ids", None)
            if detect_gpu_ids is None:
                from napari_tmidas.processing_functions.trackastra_tracking import (
                    _detect_gpu_ids as detect_gpu_ids,
                )
            n_gpus = len(detect_gpu_ids(param_values.get("gpus")))
        except Exception:  # noqa: BLE001 - GPU detection is optional, assume none
            n_gpus = 0
        # Functions that expose a `workers_per_gpu` parameter (e.g.
        # Trackastra, HOCT) let the user run more than one job per card
        # when VRAM allows it, so the effective worker count is
        # n_gpus * workers_per_gpu, not just n_gpus.
        try:
            workers_per_gpu = max(1, int(param_values.get("workers_per_gpu", 1)))
        except (TypeError, ValueError):
            workers_per_gpu = 1
        worker_thread_count = max(1, n_gpus * workers_per_gpu)
        if n_gpus > 1 or workers_per_gpu > 1:
            return worker_thread_count, (
                f"Distributing across {n_gpus} GPU(s), "
                f"{workers_per_gpu} worker(s) per GPU "
                f"({worker_thread_count} total)"
            )
        return worker_thread_count, "Processing with a single thread (1 GPU)"
    # GPU-based processing should use single thread (unless use_cpu=True)
    if "use_cpu" in param_values and not param_values["use_cpu"]:
        return 1, "Processing with a single thread (GPU-based processing)"
    return worker_thread_count, f"Processing with {worker_thread_count} threads"


# Processing worker for multithreading
class ProcessingWorker(QThread):
    """
    Worker thread for processing images in the background
    """

    # Signals to communicate with the main thread
    progress_updated = Signal(int)
    file_processed = Signal(dict)
    processing_finished = Signal()
    error_occurred = Signal(str, str)  # filepath, error message

    def __init__(
        self,
        file_list,
        processing_func,
        param_values,
        output_folder,
        input_suffix,
        output_suffix,
        output_format="tiff",
    ):
        super().__init__()
        self.file_list = file_list
        self.processing_func = processing_func
        self.param_values = param_values
        self.output_folder = output_folder
        self.input_suffix = input_suffix
        self.output_suffix = output_suffix
        self.output_format = output_format  # 'tiff' or 'zarr'
        self.stop_requested = False
        self.thread_count = 1  # Safe default; overridden by the UI's thread-count spinbox

    def stop(self):
        """Request the worker to stop processing"""
        self.stop_requested = True

    def run(self):
        """Process files in a separate thread"""
        # Track processed files
        processed_files_info = []
        total_files = len(self.file_list)

        # Create a thread pool for concurrent processing with specified thread count
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.thread_count
        ) as executor:
            # Submit tasks
            future_to_file = {
                executor.submit(self.process_file, filepath): filepath
                for filepath in self.file_list
            }

            # Poll instead of blocking on as_completed, so a cancel is seen
            # even while every running file is still busy. On cancel the
            # queued files are dropped; files already running cannot be
            # interrupted, so their results are still collected (they are
            # written to disk either way).
            pending = set(future_to_file)
            done_count = 0
            cancelled = False
            while pending:
                done, pending = concurrent.futures.wait(
                    pending,
                    timeout=0.2,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                if self.stop_requested and not cancelled:
                    cancelled = True
                    for future in pending:
                        future.cancel()

                for future in done:
                    if future.cancelled():
                        continue
                    filepath = future_to_file[future]
                    try:
                        result = future.result()
                        # Only process result if it's not None (folder functions may return None)
                        if result is not None:
                            # An all-zero output almost always means the step
                            # failed silently (wrong threshold, wrong channel).
                            empty = all_zero_outputs(
                                result_output_paths(result)
                            )
                            if empty:
                                result["all_zero_outputs"] = empty
                            processed_files_info.append(result)
                            self.file_processed.emit(result)
                    except (
                        ValueError,
                        TypeError,
                        OSError,
                        tifffile.TiffFileError,
                    ) as e:
                        self.error_occurred.emit(filepath, str(e))
                    except Exception as e:
                        # Cancelling kills external subprocesses (Cellpose),
                        # so a running file failing is the expected outcome
                        # of a stop, not a crash of the whole run.
                        if not self.stop_requested:
                            raise
                        self.error_occurred.emit(filepath, str(e))

                    # Update progress
                    done_count += 1
                    self.progress_updated.emit(
                        int(done_count / total_files * 100)
                    )

        # Signal that processing is complete
        self.processing_finished.emit()

    def process_file(self, filepath):
        """Process one file; the result also records how long it took."""
        # A pool thread can pick up the next queued file before run() gets
        # to cancel it, so check here too.
        if self.stop_requested:
            return None
        t0 = time.monotonic()
        result = self._process_file_impl(filepath)
        if isinstance(result, dict):
            result["elapsed_s"] = round(time.monotonic() - t0, 3)
        return result

    def _process_file_impl(self, filepath):
        """Process a single file with support for large TIFF and Zarr files"""
        try:
            # Pre-load filter: functions can attach a file_pre_filter(filepath, params)
            # callable to opt out of loading files they don't need.  For merge_channels
            # this prevents the ThreadPoolExecutor from loading every channel file
            # concurrently — only the primary channel file is ever read.
            if hasattr(
                self.processing_func, "file_pre_filter"
            ) and not self.processing_func.file_pre_filter(
                filepath, self.param_values
            ):
                print(
                    f"⏭  Skipping {os.path.basename(filepath)} "
                    "(pre-load filter: not needed for merge)"
                )
                return None

            # Functions taking _source_filepath opt in to lazy input: they
            # either stream from the path themselves or handle a Dask array.
            # This is what decides whether a large TIFF is worth opening
            # page-wise, so it has to be known before the load, not after.
            try:
                accepts_lazy_input = (
                    "_source_filepath"
                    in inspect.signature(self.processing_func).parameters
                )
            except (ValueError, TypeError):
                accepts_lazy_input = False

            # Functions whose per-task cost dwarfs their block size cap how
            # many Dask tasks may run at once (see _compute_block).
            dask_max_workers = getattr(
                self.processing_func, "max_dask_workers", None
            )

            # skip_load: function handles all I/O itself (e.g. merge_channels).
            # Pass image=None so the worker never allocates the full array.
            if getattr(self.processing_func, "skip_load", False):
                image_data = None
            else:
                # Load the image using the unified loader
                image_data = load_image_file(
                    filepath, prefer_lazy=accepts_lazy_input
                )

            # Handle multi-layer data from OME-Zarr - extract first layer for processing
            if image_data is None:
                # skip_load path: function handles I/O itself
                image = None
                image_dtype = np.float32
            elif isinstance(image_data, list):
                layer_count = len(image_data)
                if layer_count > 1:
                    print(
                        f"Processing first image layer from {layer_count} OME-Zarr layers: {filepath}"
                    )
                else:
                    print(
                        f"Processing single OME-Zarr image layer: {filepath}"
                    )
                # Initialize image to None to detect extraction issues
                image = None
                # Take the first image layer
                for data, add_kwargs, layer_type in image_data:
                    if layer_type == "image":
                        image = data
                        # OME-Zarr multiscale: data is a list of arrays,
                        # one per resolution level. Index 0 = full resolution.
                        if isinstance(image, list):
                            image = image[0]
                        # Extract metadata if available
                        if isinstance(add_kwargs, dict):
                            metadata = add_kwargs.get("metadata", {})
                            if "axes" in metadata:
                                print(f"Zarr axes: {metadata['axes']}")
                            if "channel_axis" in metadata:
                                print(
                                    f"Channel axis: {metadata['channel_axis']}"
                                )
                        break

                # If no image layer found with break, check the else fallback
                if image is None:
                    # No image layer found, take first available
                    if len(image_data) > 0:
                        image = image_data[0][0]
                    else:
                        raise ValueError(
                            f"No image data found in multi-layer file: {filepath}"
                        )
                # Store original dtype for saving
                if hasattr(image, "dtype"):
                    image_dtype = image.dtype
                else:
                    image_dtype = np.float32
            else:
                image = image_data
                # Store original dtype for saving
                if hasattr(image, "dtype"):
                    image_dtype = image.dtype
                else:
                    image_dtype = np.float32

            # Get shape information for different array types
            if image is None:
                shape_info = "(deferred — skip_load function)"
            elif hasattr(image, "shape"):
                shape_info = f"{image.shape}"
            elif hasattr(image, "__array__"):
                # For array-like objects
                try:
                    arr = np.asarray(image)
                    shape_info = f"{arr.shape} (converted from array-like)"
                except (ValueError, TypeError, AttributeError):
                    shape_info = "unknown (array conversion failed)"
            else:
                shape_info = "unknown (no shape attribute)"

            # Check if this is a folder-processing function that shouldn't save individual files
            function_name = getattr(
                self.processing_func, "__name__", "unknown"
            )
            is_folder_function = (
                "timepoint" in function_name.lower()
                or "merge_timepoint" in function_name.lower()
                or "folder" in function_name.lower()
                or "grid" in function_name.lower()
            )

            # Check if this is a Zarr file - some functions support Dask arrays
            is_zarr_input = filepath.lower().endswith(".zarr")
            is_zarr_aware = is_zarr_input and accepts_lazy_input

            # Convert dask array to numpy for processing functions that don't
            # support dask.  Exception: keep it lazy for functions that opted
            # in, so they can process it chunk-wise.  This keys off the
            # function's own signature rather than the input being Zarr — a
            # large TIFF is now loaded lazily too (see load_image_file), and
            # densifying it here would undo that immediately.
            if (
                hasattr(image, "chunks")
                and hasattr(image, "compute")
                and not accepts_lazy_input
            ):
                print("Converting dask array to numpy for processing...")
                # For very large arrays, we might want to process in chunks
                try:
                    progress_cb = _ChunkProgressCallback(
                        f"{os.path.basename(filepath)} (load)"
                    )
                    image = image.compute(callbacks=[progress_cb.pair])
                except MemoryError:
                    print(
                        "Memory error computing dask array, trying chunked processing..."
                    )
                    # Could implement chunked processing here if needed
                    raise
            elif is_zarr_aware and hasattr(image, "chunks"):
                print(
                    f"Keeping Dask array for Zarr-aware processing "
                    f"(shape: {image.shape}, chunks: {image.chunks})"
                )

            # --- Channel extraction ---
            # If the user selected a specific channel, extract it from the array
            # before passing to the processing function.  This handles 5D TCZYX
            # zarr data where C is axis 1.
            channel_param = (self.param_values or {}).get("channel", None)
            if isinstance(channel_param, str) and not channel_param.strip():
                channel_param = None
            channel_axis_removed = False
            if (
                channel_param is not None
                and channel_param != "all"
                and image is not None
                and hasattr(image, "shape")
            ):
                try:
                    num_ch, ch_axis = detect_channels_for_file(filepath, image)

                    ch_idx = int(channel_param)
                    if num_ch > 1 and ch_axis is not None and ch_axis >= 0:
                        if 0 <= ch_idx < num_ch:
                            image = np.take(image, ch_idx, axis=ch_axis)
                            channel_axis_removed = True
                            print(
                                f"Channel {ch_idx} extracted "
                                f"(axis {ch_axis}): new shape {image.shape}"
                            )
                        else:
                            print(
                                f"Warning: channel {ch_idx} out of range "
                                f"(0-{num_ch-1}), using full array"
                            )
                except Exception as _ce:  # noqa: BLE001 - reported; continues with the full array
                    print(f"Warning: channel extraction failed: {_ce}")

            # Dimension-order hint as selected in the UI, used below to write
            # correct axes metadata on saved outputs (see
            # _resolve_output_dim_order): reflects the *input's* axis order,
            # so "C" must be stripped when a single channel was extracted.
            dimension_order_hint = (self.param_values or {}).get(
                "dimension_order", "Auto"
            )

            # Apply processing with parameters
            # Always pass source path, output folder and suffix so functions
            # like merge_channels can write their own output and by-pass the
            # in-memory return path entirely.
            # The signature filter below strips keys the function doesn't accept.
            processing_params = {
                **self.param_values,
                "_source_filepath": filepath,
                "_output_folder": self.output_folder,
                "_output_suffix": self.output_suffix,
                "_output_format": self.output_format,
            }

            if getattr(self.processing_func, "__name__", "") == "cellpose_segmentation":
                dim_order_hint = str(
                    processing_params.get(
                        "dimension_order",
                        processing_params.get("dim_order", "Auto"),
                    )
                )
                processing_params["dim_order"] = resolve_cellpose_dim_order(
                    filepath,
                    image,
                    channel_param,
                    dim_order_hint,
                )
                # The resolved dim_order is already channel-free and correct;
                # drop the raw hint so the generic dimension_order->dim_order
                # remapping below cannot overwrite it (e.g. re-inserting a C
                # axis that Cellpose does not expect).
                processing_params.pop("dimension_order", None)

            # Filter parameters based on function signature
            # Check if function accepts **kwargs or has specific parameters
            try:
                sig = inspect.signature(self.processing_func)
                # Check if function accepts **kwargs
                has_var_keyword = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )

                if not has_var_keyword:
                    # Function doesn't accept **kwargs, so filter parameters
                    valid_params = set(sig.parameters.keys())
                    if (
                        "dimension_order" in processing_params
                        and "dim_order" in valid_params
                        and "dimension_order" not in valid_params
                    ):
                        processing_params["dim_order"] = processing_params[
                            "dimension_order"
                        ]
                    processing_params = {
                        k: v
                        for k, v in processing_params.items()
                        if k in valid_params
                    }
            except (ValueError, TypeError):
                # If we can't inspect the signature, try to filter out internal params
                processing_params = {
                    k: v
                    for k, v in processing_params.items()
                    if not k.startswith("_")
                }

            # Debug: check image type before processing
            if isinstance(image, list):
                print(
                    f"WARNING: image is a list with {len(image)} elements before processing"
                )
                print(
                    f"First element type: {type(image[0]) if image else 'empty'}"
                )
                # Extract first element if it's a single-element list
                if len(image) == 1:
                    print("Extracting single element from list")
                    image = image[0]

            # Explicit status for Cellpose distributed mode so users can
            # verify the selected option reached the processing function.
            if "use_distributed_segmentation" in processing_params:
                requested_distributed = bool(
                    processing_params.get("use_distributed_segmentation")
                )
                blocksize = processing_params.get(
                    "distributed_blocksize_yx", "default"
                )
                src_path = processing_params.get("_source_filepath", filepath)
                print(
                    "Cellpose distributed option: "
                    f"requested={requested_distributed}, "
                    f"blocksize={blocksize}, "
                    f"source={src_path}"
                )

            processed_result = self.processing_func(image, **processing_params)

            # A Dask result still has to reach disk.  A small one is
            # cheapest to compute up front; a large one must not be —
            # computing e.g. a 5D channel split of a multi-TB-pixel Zarr
            # materializes the entire stack at once and gets the process OOM
            # killed, which is precisely what the lazy load was avoiding.  Past
            # the streaming budget, keep it lazy and let the save paths below
            # write it out block by block instead.
            if _is_lazy_array(processed_result):
                lazy_bytes = _array_nbytes(processed_result)
                # Folder functions compare their result against the input array
                # below, which needs it dense either way.
                if is_folder_function or lazy_bytes <= _STREAM_BLOCK_BYTES:
                    print(
                        "Computing Dask result "
                        f"(shape: {processed_result.shape})..."
                    )
                    try:
                        progress_cb = _ChunkProgressCallback(
                            f"{os.path.basename(filepath)} (process)"
                        )
                        compute_kwargs = (
                            {
                                "scheduler": "threads",
                                "num_workers": dask_max_workers,
                            }
                            if dask_max_workers
                            else {}
                        )
                        processed_result = processed_result.compute(
                            callbacks=[progress_cb.pair], **compute_kwargs
                        )
                        print("Dask computation complete!")
                    except MemoryError as e:
                        print(f"Memory error during Dask computation: {e}")
                        raise
                else:
                    print(
                        "Keeping Dask result lazy (shape: "
                        f"{processed_result.shape}, "
                        f"{lazy_bytes / 1e9:.1f} GB dense) — streaming it "
                        "to disk instead of materializing it in RAM."
                    )

            # A function may write its own output (e.g. zarr-based merge) and
            # return the saved file path as a string — treat it as already saved.
            # A .zarr output is a directory, so check isdir too.
            if isinstance(processed_result, str) and (
                os.path.isfile(processed_result)
                or os.path.isdir(processed_result)
            ):
                print(f"✅ Function wrote its own output: {processed_result}")
                return {
                    "original_file": filepath,
                    "processed_file": processed_result,
                }

            if processed_result is None:
                # Allow processing functions to signal that this file should be skipped
                # Suppress message for grid_overlay since it's expected to return None for most files
                if not is_folder_function:
                    print(
                        "Processing function returned None; skipping save for this file."
                    )
                return None

            # Check if result is points data (for spot detection functions)
            if (
                isinstance(processed_result, np.ndarray)
                and processed_result.ndim == 2
                and processed_result.shape[1] in [2, 3]  # 2D or 3D coordinates
                and processed_result.dtype in [np.float32, np.float64]
            ):  # Coordinate data

                print(f"Detected points data: {processed_result.shape} points")

                # Save points as numpy array
                filename = os.path.basename(filepath)
                name, _ = os.path.splitext(filename)
                points_filename = f"{name}_spots.npy"
                points_filepath = os.path.join(
                    self.output_folder, points_filename
                )

                np.save(points_filepath, processed_result)
                print(f"Saved points to: {points_filepath}")

                # Also save as CSV if requested
                if hasattr(self, "param_values") and self.param_values.get(
                    "output_csv", False
                ):
                    csv_filename = f"{name}_spots.csv"
                    csv_filepath = os.path.join(
                        self.output_folder, csv_filename
                    )

                    try:
                        # Try to save as CSV with pandas
                        import pandas as pd

                        columns = (
                            ["y", "x"]
                            if processed_result.shape[1] == 2
                            else ["z", "y", "x"]
                        )
                        df = pd.DataFrame(processed_result, columns=columns)
                        df.to_csv(csv_filepath, index=False)
                        print(f"Saved CSV to: {csv_filepath}")
                    except ImportError:
                        # Fallback to numpy if pandas not available
                        np.savetxt(
                            csv_filepath,
                            processed_result,
                            delimiter=",",
                            header=(
                                "y,x"
                                if processed_result.shape[1] == 2
                                else "z,y,x"
                            ),
                            comments="",
                        )
                        print(f"Saved CSV (numpy fallback) to: {csv_filepath}")

                return {
                    "original_file": filepath,
                    "processed_file": points_filepath,
                }

            # Handle functions that return multiple outputs (e.g., channel splitting, layer subdivision)
            if (
                isinstance(processed_result, (list, tuple))
                and len(processed_result) > 1
            ):
                # Multiple outputs - save each as separate file
                processed_files = []
                base_name = os.path.splitext(os.path.basename(filepath))[0]

                # Check if this is a layer subdivision function (returns 3 outputs)
                if (
                    len(processed_result) == 3
                    and self.output_suffix == "_layer"
                ):
                    layer_names = [
                        "_inner",
                        "_middle",
                        "_outer",
                    ]
                    for idx, (img, layer_name) in enumerate(
                        zip(processed_result, layer_names, strict=False)
                    ):
                        if not isinstance(img, np.ndarray):
                            continue

                        # Remove singleton dimensions
                        img = np.squeeze(img)

                        # Generate output filename with layer name
                        _out_ext = ".zarr" if self.output_format == "zarr" else ".tif"
                        output_filename = f"{base_name}{layer_name}{_out_ext}"
                        output_path = os.path.join(
                            self.output_folder, output_filename
                        )

                        print(
                            f"Layer {idx + 1} ({layer_name}) shape: {img.shape}"
                        )

                        # Calculate approx file size in GB
                        size_gb = img.size * img.itemsize / (1024**3)
                        print(f"Estimated file size: {size_gb:.2f} GB")

                        # Layer subdivision outputs should always be saved as uint32
                        # to ensure Napari auto-detects them as labels
                        save_dtype = np.uint32
                        resolved_dim_order = _resolve_output_dim_order(
                            dimension_order_hint, channel_axis_removed, img.ndim
                        )

                        print(
                            f"Saving layer {layer_name} as {save_dtype.__name__} "
                            f"(dim_order={resolved_dim_order})"
                        )
                        write_labels_with_source_metadata(
                            img.astype(save_dtype, copy=False),
                            filepath,
                            output_path,
                            self.output_format,
                            resolved_dim_order,
                        )

                        processed_files.append(output_path)
                else:
                    # Default behavior for other multi-output functions (e.g., channel splitting)
                    # Most suffixes ("_split") carry no extension; append the
                    # one for the output format, as the single-output path
                    # does, so the recorded path is the file actually written.
                    suffix_stem, suffix_ext = os.path.splitext(
                        self.output_suffix
                    )
                    if suffix_ext.lower() not in (".tif", ".tiff", ".zarr"):
                        suffix_stem, suffix_ext = self.output_suffix, ""
                    if self.output_format == "zarr":
                        multi_ext = ".zarr"
                    elif suffix_ext.lower() in (".tif", ".tiff"):
                        multi_ext = suffix_ext
                    else:
                        multi_ext = ".tif"
                    for idx, img in enumerate(processed_result):
                        if not isinstance(img, np.ndarray):
                            continue

                        # Remove singleton dimensions
                        img = np.squeeze(img)

                        # Generate output filename
                        output_filename = (
                            f"{base_name}_ch{idx + 1}{suffix_stem}{multi_ext}"
                        )
                        output_path = os.path.join(
                            self.output_folder, output_filename
                        )

                        print(f"Output {idx + 1} shape: {img.shape}")

                        # Calculate approx file size in GB
                        size_gb = img.size * img.itemsize / (1024**3)
                        print(f"Estimated file size: {size_gb:.2f} GB")

                        # For very large files, use BigTIFF format
                        use_bigtiff = size_gb > 2.0

                        # Check if this is a label image based on dtype
                        is_label = is_label_image(img)
                        resolved_dim_order = _resolve_output_dim_order(
                            dimension_order_hint, channel_axis_removed, img.ndim
                        )

                        if is_label:
                            # For labels, always use uint32 to ensure Napari recognizes them
                            # Napari auto-detects labels based on dtype (int32/uint32/int64/uint64)
                            save_dtype = np.uint32

                            print(
                                f"Label image detected, saving as {save_dtype.__name__} "
                                f"(dim_order={resolved_dim_order})"
                            )
                            write_labels_with_source_metadata(
                                img.astype(save_dtype, copy=False),
                                filepath,
                                output_path,
                                self.output_format,
                                resolved_dim_order,
                            )
                        else:
                            print(
                                f"Regular image, saving with dtype {image_dtype} and bigtiff={use_bigtiff}"
                            )
                            if self.output_format == "zarr":
                                save_as_zarr(
                                    img.astype(image_dtype, copy=False),
                                    output_path,
                                    axes=resolved_dim_order,
                                    scale=_resolve_output_scale(
                                        filepath, resolved_dim_order
                                    ),
                                )
                            else:
                                tiff_metadata = {"axes": resolved_dim_order}
                                for ax_name, ax_scale in _extract_source_physical_scale(
                                    filepath, resolved_dim_order
                                ).items():
                                    tiff_metadata[
                                        f"PhysicalSize{ax_name}"
                                    ] = ax_scale
                                    tiff_metadata[
                                        f"PhysicalSize{ax_name}Unit"
                                    ] = "um"
                                tifffile.imwrite(
                                    output_path,
                                    img.astype(image_dtype, copy=False),
                                    ome=True,
                                    photometric="minisblack",
                                    compression="zlib",
                                    bigtiff=use_bigtiff,
                                    metadata=tiff_metadata,
                                )

                        processed_files.append(output_path)

                return {
                    "original_file": filepath,
                    "processed_files": processed_files,
                }

            # Handle as image data (original logic)
            processed_image = processed_result

            print(
                f"Processed image shape before removing singletons: {processed_image.shape}, dtype: {processed_image.dtype}"
            )

            # For folder functions, check if the output is the same as input
            if is_folder_function:
                if np.array_equal(processed_image, image):
                    print(
                        "Folder function returned unchanged image - skipping individual file save"
                    )
                    return None
                else:
                    print(
                        "Folder function returned different data - will save individual file"
                    )

            # Remove ALL singleton dimensions from the processed image
            processed_image = np.squeeze(processed_image)

            print(
                f"Processed image shape after removing singletons: {processed_image.shape}"
            )

            # Generate new filename base
            filename = os.path.basename(filepath)
            name, ext = os.path.splitext(filename)

            # Handle multiple input suffixes for filename generation
            input_suffixes = [
                s.strip() for s in self.input_suffix.split(",") if s.strip()
            ]
            matched_suffix = ""
            for suffix in input_suffixes:
                suffix_clean = suffix.replace(
                    ".", ""
                )  # Remove dot for comparison
                if name.endswith(suffix_clean):
                    matched_suffix = suffix_clean
                    break

            if matched_suffix:
                new_filename_base = (
                    name[: -len(matched_suffix)] + self.output_suffix
                )
            else:
                new_filename_base = name + self.output_suffix

            # Set extension based on output format
            if self.output_format == "zarr":
                ext = ".zarr"
            elif filepath.lower().endswith(".zarr") and ext == ".zarr":
                # For zarr input with TIFF output, default to .tif
                ext = ".tif"

            # Check if the first dimension should be treated as channels
            # Respect dimension_order hint if provided, otherwise use heuristic (2-4 channels for RGB/RGBA)
            # (dimension_order_hint was already resolved above, from the raw
            # UI selection, before any per-function parameter filtering.)

            # Only split if dimension_order indicates channels (CYX, TCYX, etc. with C first)
            # or if Auto and shape suggests channels (2-4)
            is_multi_channel = False
            # Axis of processed_image that holds the channels to split.
            channel_split_axis = 0
            if function_name == "split_channels":
                # split_channels() always moves the channel axis to
                # position 0 of its returned array (see basic.py), no
                # matter where the channel axis sat in the source
                # metadata/dimension order. The dimension_order-hint and
                # Auto heuristics below assume axis 0 keeps the *source's*
                # meaning, which breaks for zarr layouts where the channel
                # axis isn't first (e.g. OME-Zarr TCZYX, channel at axis 1)
                # — metadata_says_channels would require ch_axis == 0 and
                # silently skip splitting, saving the whole stack as one
                # file. Trust the function's own contract instead.
                is_multi_channel = (
                    processed_image.ndim > 2 and processed_image.shape[0] > 1
                )
                print(
                    f"split_channels output: treating axis 0 as channels, "
                    f"will split {processed_image.shape[0]} channels"
                )
            elif dimension_order_hint in [
                "CYX",
                "CZYX",
                "TCYX",
                "ZCYX",
                "TZCYX",
                "TCZYX",
            ]:
                # The hint names where C sits. Only split along that axis:
                # in TCYX/ZCYX/... axis 0 is T or Z, and splitting it would
                # save timepoints or slices mislabelled as channels. Once a
                # single channel was extracted upstream there is no C left.
                if channel_axis_removed:
                    channel_split_axis = None
                elif processed_image.ndim == len(dimension_order_hint):
                    channel_split_axis = dimension_order_hint.index("C")
                elif dimension_order_hint.startswith("C"):
                    channel_split_axis = 0
                else:
                    channel_split_axis = None
                is_multi_channel = (
                    channel_split_axis is not None
                    and processed_image.ndim > 2
                    and processed_image.shape[channel_split_axis] > 1
                )
                if is_multi_channel:
                    print(
                        f"dimension_order='{dimension_order_hint}' indicates "
                        f"channels at axis {channel_split_axis}, will split "
                        f"{processed_image.shape[channel_split_axis]} channels"
                    )
                else:
                    print(
                        f"dimension_order='{dimension_order_hint}': no channel "
                        f"axis left in output shape {processed_image.shape}, "
                        "will NOT split channels"
                    )
            elif dimension_order_hint in ["TYX", "ZYX", "TZYX"]:
                # User explicitly said it's NOT channels (time or Z) - don't split
                is_multi_channel = False
                print(
                    f"dimension_order='{dimension_order_hint}' indicates time/Z dimension, will NOT split channels"
                )
            elif dimension_order_hint == "Auto":
                # Auto mode: rather than guessing from axis-0 size alone (a
                # short T or Z axis, e.g. a 3-timepoint test crop, was being
                # mistaken for channels and split apart — silently dropping
                # that whole dimension from the saved output), first check
                # the same metadata-based channel detection already used
                # for channel extraction above. Splitting below always
                # indexes axis 0 (`processed_image[i]`), so that alone is
                # only trusted when metadata actually places the channel
                # axis there.
                if channel_axis_removed:
                    # A single channel was already extracted upstream from
                    # `image`; nothing left to split.
                    is_multi_channel = False
                else:
                    try:
                        num_ch, ch_axis = detect_channels_for_file(filepath)
                    except Exception as _de:  # noqa: BLE001 - reported; treated as single-channel
                        num_ch, ch_axis = 1, None
                        print(
                            f"Warning: channel detection for Auto split failed: {_de}"
                        )
                    metadata_says_channels = (
                        num_ch > 1
                        and ch_axis == 0
                        and processed_image.ndim > 2
                        and processed_image.shape[0] == num_ch
                    )
                    # Input metadata can't describe axes a processing
                    # function invents on its own (e.g. one that stacks
                    # several derived variants of a single-channel input
                    # into a new leading axis) — the size heuristic is the
                    # only signal available there, so it's kept as a
                    # fallback, but only when the output actually gained a
                    # dimension the input didn't have.
                    gained_leading_axis = (
                        image is not None
                        and hasattr(image, "ndim")
                        and processed_image.ndim > image.ndim
                    )
                    if metadata_says_channels:
                        is_multi_channel = True
                        print(
                            f"Auto mode: metadata indicates {num_ch} channels "
                            "at axis 0, will split"
                        )
                    elif (
                        gained_leading_axis
                        and processed_image.ndim > 2
                        and 1 < processed_image.shape[0] <= 4
                    ):
                        is_multi_channel = True
                        print(
                            f"Auto mode: output gained a new leading axis "
                            f"(shape[0]={processed_image.shape[0]} <= 4) not "
                            "present in the input, assuming channels"
                        )
                    else:
                        is_multi_channel = False

            if is_multi_channel:
                # Save each channel as a separate image
                processed_files = []
                num_channels = processed_image.shape[channel_split_axis]
                print(
                    f"Treating axis {channel_split_axis} as channels. Saving {num_channels} separate channel files"
                )

                for i in range(num_channels):
                    channel_filename = f"{new_filename_base}_channel_{i}{ext}"
                    channel_filepath = os.path.join(
                        self.output_folder, channel_filename
                    )

                    # Extract channel data and remove any remaining singleton dimensions
                    channel_image = np.squeeze(
                        np.take(processed_image, i, axis=channel_split_axis)
                    )

                    print(f"Channel {i} shape: {channel_image.shape}")

                    # Calculate approx file size in GB
                    size_gb = (
                        channel_image.size * channel_image.itemsize / (1024**3)
                    )
                    print(f"Estimated file size: {size_gb:.2f} GB")

                    # For very large files, use BigTIFF format
                    use_bigtiff = size_gb > 2.0

                    # Check if this is a label image based on dtype
                    is_label = is_label_image(channel_image)
                    # The channel axis was just stripped by taking
                    # index i along it above, regardless of whether the
                    # input channel was already extracted upstream.
                    resolved_dim_order = _resolve_output_dim_order(
                        dimension_order_hint, True, channel_image.ndim
                    )

                    if is_label:
                        # For labels, always use uint32 to ensure Napari recognizes them
                        # Napari auto-detects labels based on dtype (int32/uint32/int64/uint64)
                        save_dtype = np.uint32

                        print(
                            f"Label image detected, saving as {save_dtype.__name__} "
                            f"(dim_order={resolved_dim_order})"
                        )
                        write_labels_with_source_metadata(
                            channel_image.astype(save_dtype, copy=False),
                            filepath,
                            channel_filepath,
                            self.output_format,
                            resolved_dim_order,
                        )
                    else:
                        print(
                            f"Regular image channel, saving with dtype {image_dtype}"
                        )
                        if self.output_format == "zarr":
                            save_as_zarr(
                                channel_image.astype(image_dtype, copy=False),
                                channel_filepath,
                                axes=resolved_dim_order,
                                scale=_resolve_output_scale(
                                    filepath, resolved_dim_order
                                ),
                            )
                        else:
                            tiff_metadata = {"axes": resolved_dim_order}
                            for ax_name, ax_scale in _extract_source_physical_scale(
                                filepath, resolved_dim_order
                            ).items():
                                tiff_metadata[f"PhysicalSize{ax_name}"] = (
                                    ax_scale
                                )
                                tiff_metadata[
                                    f"PhysicalSize{ax_name}Unit"
                                ] = "um"
                            _write_tiff_output(
                                channel_image,
                                channel_filepath,
                                image_dtype,
                                tiff_metadata,
                                use_bigtiff,
                                max_workers=dask_max_workers,
                            )

                    processed_files.append(channel_filepath)

                return {
                    "original_file": filepath,
                    "processed_files": processed_files,
                }
            else:
                # Save as a single image
                new_filepath = os.path.join(
                    self.output_folder, new_filename_base + ext
                )

                print(f"Single output image shape: {processed_image.shape}")

                # Calculate approx file size in GB
                size_gb = (
                    processed_image.size * processed_image.itemsize / (1024**3)
                )
                print(f"Estimated file size: {size_gb:.2f} GB")

                # For very large files, use BigTIFF format
                use_bigtiff = size_gb > 2.0

                # Check if this is a label image based on dtype
                is_label = is_label_image(processed_image)
                resolved_dim_order = _resolve_output_dim_order(
                    dimension_order_hint,
                    channel_axis_removed,
                    processed_image.ndim,
                )

                if is_label:
                    save_dtype = np.uint32
                    print(
                        f"Saving label image as {save_dtype.__name__} "
                        f"(dim_order={resolved_dim_order})"
                    )
                    write_labels_with_source_metadata(
                        processed_image.astype(save_dtype, copy=False),
                        filepath,
                        new_filepath,
                        self.output_format,
                        resolved_dim_order,
                    )
                else:
                    print(f"Saving image with dtype {image_dtype}")
                    if self.output_format == "zarr":
                        save_as_zarr(
                            processed_image.astype(image_dtype, copy=False),
                            new_filepath,
                            axes=resolved_dim_order,
                            scale=_resolve_output_scale(
                                filepath, resolved_dim_order
                            ),
                        )
                    else:
                        tiff_metadata = {"axes": resolved_dim_order}
                        for ax_name, ax_scale in _extract_source_physical_scale(
                            filepath, resolved_dim_order
                        ).items():
                            tiff_metadata[f"PhysicalSize{ax_name}"] = ax_scale
                            tiff_metadata[f"PhysicalSize{ax_name}Unit"] = "um"
                        _write_tiff_output(
                            processed_image,
                            new_filepath,
                            image_dtype,
                            tiff_metadata,
                            use_bigtiff,
                            max_workers=dask_max_workers,
                        )

                return {
                    "original_file": filepath,
                    "processed_file": new_filepath,
                }

        except Exception as e:
            # Log the error and re-raise to be caught by the executor
            print(f"Error processing {filepath}: {e}")
            enhanced_error = _enhance_processing_error_message(str(e))
            if enhanced_error != str(e):
                print(f"Diagnostic: {enhanced_error}")
            import traceback

            traceback.print_exc()
            raise
        finally:
            # Explicit cleanup to help with memory management
            if "image" in locals():
                del image
            if "processed_image" in locals():
                del processed_image


class FileResultsWidget(QWidget):
    """
    Custom widget to display matching files and enable batch processing
    """

    def __init__(
        self,
        viewer: napari.Viewer,
        file_list: list[str],
        input_folder: str,
        input_suffix: str,
    ):
        super().__init__()

        # Store viewer and file list
        self.viewer = viewer
        self.file_list = file_list
        self.input_folder = input_folder
        self.input_suffix = input_suffix
        self.worker = None  # Will hold the processing worker
        # Every started worker, held until its QThread.finished arrives;
        # see start_batch_processing.
        self._live_workers = set()

        # Create main layout
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        # Use a splitter so the table and controls panels resize independently
        splitter = QSplitter(_Qt.Vertical)
        layout.addWidget(splitter)

        # --- Top pane: file table ---
        self.table = ProcessedFilesTableWidget(viewer)
        self.table.add_initial_files(file_list)
        splitter.addWidget(self.table)

        # --- Bottom pane: processing controls ---
        controls_widget = QWidget()
        controls_layout = QVBoxLayout()
        controls_layout.setContentsMargins(0, 4, 0, 0)
        controls_widget.setLayout(controls_layout)
        splitter.addWidget(controls_widget)

        # Give the table 40% and controls 60% of initial height
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)

        # Load all processing functions
        print("Calling discover_and_load_processing_functions")
        discover_and_load_processing_functions()
        # print what is found by discover_and_load_processing_functions
        print("Available processing functions:")
        for func_name in BatchProcessingRegistry.list_functions():
            print(func_name)

        # Create processing function selector (added into controls_layout below)
        processing_layout = QVBoxLayout()

        # Dimension order comes FIRST and is visually separated from the rest
        # of the controls: leaving it on "Auto" is the single most common way
        # to get a failed or silently mislabeled batch, so it must not read as
        # just another optional field in the list.
        dim_order_frame = QFrame()
        dim_order_frame.setFrameShape(QFrame.StyledPanel)
        dim_order_frame.setStyleSheet(
            "QFrame { border: 1px solid #808080; border-radius: 4px; }"
            "QLabel { border: none; }"
        )
        dim_order_box = QVBoxLayout()
        dim_order_box.setContentsMargins(6, 6, 6, 6)
        dim_order_frame.setLayout(dim_order_box)

        dim_order_layout = QHBoxLayout()
        dim_order_label = QLabel("Dimension Order:")
        dim_order_label.setStyleSheet("font-weight: bold;")
        dim_order_tooltip = (
            "Tells processing functions how to interpret each axis of your "
            "images.\n"
            "• Auto: let each function guess (only reliable for 2D data)\n"
            "• YX: 2D image\n"
            "• CYX: Channels first (e.g., RGB)\n"
            "• TYX: Time series\n"
            "• ZYX: Z-stack\n"
            "• TCYX, TZYX, TCZYX, etc.: Combined dimensions\n"
            "\nMany functions require this for 3D/4D data: a missing or wrong "
            "order splits one 3D object into one label per Z slice, or merges "
            "objects across timepoints."
        )
        dim_order_label.setToolTip(dim_order_tooltip)
        dim_order_layout.addWidget(dim_order_label)

        self.dimension_order = QComboBox()
        self.dimension_order.addItems(DIMENSION_ORDER_OPTIONS)
        self.dimension_order.setToolTip(dim_order_tooltip)
        dim_order_layout.addWidget(self.dimension_order)
        dim_order_layout.addStretch()
        dim_order_box.addLayout(dim_order_layout)

        # Reports the detected shape of the first file, and warns whenever the
        # current selection cannot describe it.
        self.dimension_order_status = QLabel("")
        self.dimension_order_status.setWordWrap(True)
        self.dimension_order_status.setToolTip(dim_order_tooltip)
        dim_order_box.addWidget(self.dimension_order_status)

        processing_layout.addWidget(dim_order_frame)

        # `activated` fires only on user interaction, so a suggestion applied
        # programmatically never counts as the user having chosen.
        self._dimension_order_user_set = False
        self._probed_shape_cache = {}
        self.dimension_order.activated.connect(
            self._on_dimension_order_selected
        )
        self.apply_dimension_order_suggestion()

        # Now add processing function selector
        processing_label = QLabel("Select Processing Function:")
        processing_layout.addWidget(processing_label)

        self.processing_selector = QComboBox()
        self.processing_selector.addItems(
            BatchProcessingRegistry.list_functions()
        )
        selector_row = QHBoxLayout()
        selector_row.addWidget(self.processing_selector, 1)
        self.load_log_button = QPushButton("Load settings from log…")
        self.load_log_button.setToolTip(
            "Fill in the function, parameters, dimension order and output "
            "settings of a run recorded in a tmidas_workflow.jsonl file"
        )
        self.load_log_button.clicked.connect(self.choose_workflow_log)
        selector_row.addWidget(self.load_log_button)
        processing_layout.addLayout(selector_row)

        # Runs of the chosen log; hidden until a log is loaded.
        self.workflow_run_selector = QComboBox()
        self.workflow_run_selector.setVisible(False)
        self.workflow_run_selector.activated.connect(
            self._on_workflow_run_selected
        )
        self._workflow_runs = []
        processing_layout.addWidget(self.workflow_run_selector)

        # Add description label
        self.function_description = QLabel("")
        self.function_description.setWordWrap(True)
        self.function_description.setStyleSheet(
            "color: gray; font-style: italic;"
        )
        processing_layout.addWidget(self.function_description)

        # Create parameters section (will be populated when function is selected)
        self.parameters_widget = QWidget()
        processing_layout.addWidget(self.parameters_widget)

        # Connect function selector to update parameters
        self.processing_selector.currentTextChanged.connect(
            self.update_function_info
        )

        # Optional output folder selector
        output_layout = QVBoxLayout()
        output_label = QLabel("Output Folder (optional):")
        output_layout.addWidget(output_label)

        self.output_folder = QLineEdit()
        self.output_folder.setPlaceholderText(
            "Leave blank to use source folder"
        )
        output_layout.addWidget(self.output_folder)

        # Output format selector
        format_layout = QHBoxLayout()
        format_label = QLabel("Output format:")
        format_layout.addWidget(format_label)

        self.output_format = QComboBox()
        self.output_format.addItems(["TIFF", "Zarr"])
        self.output_format.setCurrentText("TIFF")  # Default to TIFF
        self.output_format.setToolTip(
            "TIFF: Standard format, widely compatible\n"
            "Zarr: Efficient for large multi-dimensional data, preserves chunking"
        )
        format_layout.addWidget(self.output_format)
        format_layout.addStretch()
        output_layout.addLayout(format_layout)

        # Thread count selector
        thread_layout = QHBoxLayout()
        self.thread_count_label = QLabel("Number of threads:")
        thread_layout.addWidget(self.thread_count_label)

        self.thread_count = QSpinBox()
        self.thread_count.setMinimum(1)
        self.thread_count.setMaximum(
            max(1, (os.cpu_count() or 4) // 2)
        )  # Cap outer thread count to half the available CPU cores
        self.thread_count.setValue(1)  # Safe default: single-threaded
        thread_layout.addWidget(self.thread_count)

        # Track thread-control locks from function constraints and GPU mode.
        self._thread_locked_by_function = False
        self._thread_locked_by_gpu = False

        output_layout.addLayout(thread_layout)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)  # Hide initially

        controls_layout.addLayout(processing_layout)
        controls_layout.addLayout(output_layout)
        controls_layout.addWidget(self.progress_bar)

        # Add batch processing and cancel buttons
        button_layout = QHBoxLayout()

        self.batch_button = QPushButton("Start Batch Processing")
        self.batch_button.clicked.connect(self.start_batch_processing)
        button_layout.addWidget(self.batch_button)

        self.cancel_button = QPushButton("Cancel Processing")
        self.cancel_button.clicked.connect(self.cancel_processing)
        self.cancel_button.setEnabled(False)  # Disabled initially
        button_layout.addWidget(self.cancel_button)

        controls_layout.addLayout(button_layout)

        # Initialize parameters for the first function
        if self.processing_selector.count() > 0:
            self.update_function_info(self.processing_selector.currentText())

        # Container for tracking processed files during batch operation
        self.processed_files_info = []

    # ------------------------------------------------------------------
    # Dimension order
    # ------------------------------------------------------------------
    def probed_shape(self) -> tuple[int, ...] | None:
        """Shape of the first file in the batch, read from its header."""
        for filepath in self.file_list or []:
            if filepath in self._probed_shape_cache:
                return self._probed_shape_cache[filepath]
            shape = probe_file_shape(filepath)
            self._probed_shape_cache[filepath] = shape
            if shape is not None:
                return shape
        return None

    def _selected_function_uses_dimension_order(self) -> bool:
        selector = getattr(self, "processing_selector", None)
        if selector is None:
            # Called from __init__ before the function selector exists: assume
            # it matters, so the warning is shown rather than silently skipped.
            return True
        info = BatchProcessingRegistry.get_function_info(selector.currentText())
        if not info:
            return True
        return function_uses_dimension_order(info.get("func"))

    def _on_dimension_order_selected(self, _index: int) -> None:
        self._dimension_order_user_set = True
        self.update_dimension_order_status()

    def apply_dimension_order_suggestion(self) -> None:
        """
        Pre-select the dimension order when the files state it unambiguously.

        Most microscopy TIFFs carry no usable axes metadata, so this usually
        leaves "Auto" in place and only the warning below tells the user to
        choose; when the metadata *is* trustworthy there is no reason to make
        them repeat it.
        """
        if self._dimension_order_user_set:
            self.update_dimension_order_status()
            return

        for filepath in self.file_list or []:
            suggestion = suggest_dimension_order(filepath)
            if suggestion:
                index = self.dimension_order.findText(suggestion)
                if index >= 0:
                    self.dimension_order.setCurrentIndex(index)
                break

        self.update_dimension_order_status()

    def update_dimension_order_status(self) -> None:
        """Describe the data's rank and flag a selection that cannot fit it."""
        status = getattr(self, "dimension_order_status", None)
        if status is None:
            return

        shape = self.probed_shape()
        selected = self.dimension_order.currentText()

        if shape is None:
            if selected == "Auto":
                status.setText(
                    "Set this to match your data (e.g. TZYX) — 'Auto' lets "
                    "each function guess, which many cannot do for 3D/4D data."
                )
                status.setStyleSheet("color: #ff6b00;")
            else:
                status.setText(f"Axes: {selected}")
                status.setStyleSheet("color: gray;")
            return

        ndim = len(shape)
        shape_text = f"First file: {ndim}D {tuple(shape)}"

        if selected == "Auto":
            if ndim > 2 and self._selected_function_uses_dimension_order():
                status.setText(
                    f"⚠ {shape_text} — select the dimension order "
                    f"({ndim} axes, e.g. "
                    f"{'TZYX' if ndim == 4 else 'ZYX' if ndim == 3 else 'TCZYX'}"
                    "). On 'Auto' this run may fail or label each Z slice "
                    "separately."
                )
                status.setStyleSheet("color: #ff6b00; font-weight: bold;")
            else:
                status.setText(f"{shape_text} — 'Auto' is fine for 2D data.")
                status.setStyleSheet("color: gray;")
            return

        if len(selected) != ndim:
            status.setText(
                f"⚠ {shape_text}, but '{selected}' describes "
                f"{len(selected)} axes."
            )
            status.setStyleSheet("color: #ff6b00; font-weight: bold;")
            return

        status.setText(
            f"{shape_text} — read as "
            + " × ".join(f"{a}={n}" for a, n in zip(selected, shape, strict=False))
        )
        status.setStyleSheet("color: gray;")

    def confirm_dimension_order(self, function_info: dict) -> bool:
        """
        Ask before running >2D data through a dimension-order-aware function
        that was left on "Auto".

        Returning False cancels the batch. This is the last point at which the
        mistake is cheap: afterwards every file fails (or, worse, quietly
        produces one label per Z slice) one by one.
        """
        if self.dimension_order.currentText() != "Auto":
            return True
        if not function_uses_dimension_order(function_info.get("func")):
            return True

        shape = self.probed_shape()
        if shape is None or len(shape) <= 2:
            return True

        if QMessageBox is None:
            return True

        answer = QMessageBox.warning(
            self,
            "Dimension order not set",
            f"Dimension Order is set to 'Auto', but the first file is "
            f"{len(shape)}D {tuple(shape)}.\n\n"
            "Without an explicit order this function cannot tell Z from T "
            "and may fail, or label the same 3D object once per Z slice.\n\n"
            "Cancel to pick the matching order (e.g. TZYX), or Ignore to "
            "run anyway.",
            QMessageBox.Cancel | QMessageBox.Ignore,
            QMessageBox.Cancel,
        )
        return answer != QMessageBox.Cancel

    def update_function_info(self, function_name: str):
        """
        Update the function description and parameters when a new function is selected
        """
        function_info = BatchProcessingRegistry.get_function_info(
            function_name
        )
        if not function_info:
            return

        # Update description
        description = function_info.get("description", "")

        # GPU-distributable functions (e.g. Trackastra, HOCT) manage their own
        # per-GPU worker pool at start_batch_processing() time and ignore the
        # UI's thread-count value entirely. Detect this from the function
        # object itself (the `supports_gpu_distribution` attribute) rather
        # than name/description matching, so the spinbox doesn't misleadingly
        # show an editable CPU-derived thread count (e.g. 16) for them.
        processing_func = function_info.get("func")
        supports_gpu_distribution = bool(
            processing_func is not None
            and getattr(processing_func, "supports_gpu_distribution", False)
        )

        # Check if this is a folder-processing function that needs single threading
        is_folder_function = (
            "folder" in function_name.lower()
            or "timepoint" in function_name.lower()
            or "merge_timepoint" in function_name.lower()
            or "grid" in function_name.lower()
            or "folder" in description.lower()
            or "cellpose" in description.lower()
            or "careamics" in description.lower()
            or "trackastra" in description.lower()
            or "ultrack" in function_name.lower()  # Memory-intensive tracking
        )

        # Disable threading controls for folder functions and for
        # GPU-distributable functions (whose actual concurrency is the
        # detected GPU count, not this spinbox's value).
        if is_folder_function or supports_gpu_distribution:
            self._thread_locked_by_function = True
            self.thread_count.setValue(1)
            # More specific tooltip for ultrack
            if "ultrack" in function_name.lower():
                self.thread_count.setToolTip(
                    "This function is memory-intensive and must run with 1 thread to avoid crashes."
                )
            elif supports_gpu_distribution:
                self.thread_count.setToolTip(
                    "This function runs one worker per available GPU "
                    "automatically; the thread count here is not used."
                )
            else:
                self.thread_count.setToolTip(
                    "This function processes entire folders and must run with 1 thread only."
                )

            # Add warning to description if not already present (only for
            # actual folder functions; GPU-distributable functions aren't
            # single-threaded, they're distributed across GPUs instead).
            if (
                is_folder_function
                and "IMPORTANT:" not in description
                and "WARNING:" not in description
            ):
                description += "\nThis function has to run single-threaded."

            self.function_description.setText(description)

            # Change the description color to make it more prominent
            self.function_description.setStyleSheet(
                "QLabel { color: #ff6b00; font-weight: bold; }"
            )
        else:
            # Re-enable threading controls for normal functions
            self._thread_locked_by_function = False
            self.thread_count.setToolTip(
                "Number of threads to use for parallel processing"
            )
            self.function_description.setStyleSheet("")  # Reset styling
            self.function_description.setText(description)

        # Default to no GPU lock unless use_cpu parameter updates it.
        self._thread_locked_by_gpu = False

        # Get parameters
        parameters = function_info.get("parameters", {})

        # Remove old parameters widget / scroll area if it exists
        if hasattr(self, "_param_scroll_area") and self._param_scroll_area is not None:
            self.parameters_widget.layout().removeWidget(self._param_scroll_area)
            self._param_scroll_area.deleteLater()
            self._param_scroll_area = None
        elif hasattr(self, "param_widget_instance"):
            self.parameters_widget.layout().removeWidget(
                self.param_widget_instance
            )
            self.param_widget_instance.deleteLater()

        # Create new layout if needed
        if self.parameters_widget.layout() is None:
            self.parameters_widget.setLayout(QVBoxLayout())

        # Create and add new parameters widget
        if parameters:
            self.param_widget_instance = ParameterWidget(parameters, function_name)
            # Connect use_cpu parameter to thread count widget
            self.param_widget_instance.use_cpu_changed.connect(
                self._update_thread_count_for_gpu
            )
            # Wrap in a scroll area so crowded parameter lists remain accessible
            scroll = QScrollArea()
            scroll.setWidget(self.param_widget_instance)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.NoFrame)
            scroll.setMinimumHeight(200)
            scroll.setMaximumHeight(400)
            self._param_scroll_area = scroll
            self.parameters_widget.layout().addWidget(scroll)
            # Update channel selector if the function has a channel parameter
            if any(p.get("widget_type") == "channel_selector" for p in parameters.values()):
                self.param_widget_instance.file_list = self.file_list
                self.param_widget_instance.update_channel_selector(self.file_list)
            # Auto-load cached Cellpose interleaved settings into UI controls.
            self._maybe_apply_cached_cellpose_settings(function_name)
            # Initial update of thread count based on current use_cpu value
            if "use_cpu" in parameters:
                use_cpu_value = parameters["use_cpu"].get("default", False)
                self._update_thread_count_for_gpu(use_cpu_value)
            else:
                self._refresh_thread_count_visibility()
        else:
            self._param_scroll_area = None
            # Create empty widget if no parameters
            self.param_widget_instance = QLabel(
                "No parameters for this function"
            )
            self.parameters_widget.layout().addWidget(
                self.param_widget_instance
            )
            self._refresh_thread_count_visibility()

        # Whether the dimension order matters depends on the selected
        # function, so re-evaluate the warning on every switch.
        self.update_dimension_order_status()

    def _maybe_apply_cached_cellpose_settings(self, function_name: str):
        """Populate Cellpose parameters from the most recent cached run settings."""
        if "cellpose" not in str(function_name).lower():
            return
        if not getattr(self, "file_list", None):
            return
        if not hasattr(self, "param_widget_instance") or not hasattr(
            self.param_widget_instance, "apply_parameter_values"
        ):
            return

        first_file = self.file_list[0]
        source_base = os.path.splitext(os.path.basename(first_file))[0]
        source_parent = os.path.dirname(os.path.abspath(first_file))

        patterns = [
            os.path.join(
                source_parent,
                "tmp",
                "cellpose_timepoint_cache",
                f"{source_base}*_interleaved_ch*_*/run_settings.json",
            ),
            os.path.join(
                source_parent,
                "tmp",
                "cellpose_auto_zarr",
                "tmp",
                "cellpose_timepoint_cache",
                f"{source_base}*_interleaved_ch*_*/run_settings.json",
            ),
        ]

        settings_candidates = []
        for pattern in patterns:
            settings_candidates.extend(
                p for p in glob.glob(pattern) if os.path.isfile(p)
            )

        if not settings_candidates:
            return

        latest_settings = max(settings_candidates, key=os.path.getmtime)
        try:
            with open(latest_settings, encoding="utf-8") as f:
                loaded = json.load(f)

            loaded_signature = loaded.get("run_signature", {})
            if not isinstance(loaded_signature, dict):
                return

            # Map saved run signature keys to current widget parameters.
            widget_values = {
                k: v
                for k, v in loaded_signature.items()
                if k in getattr(self.param_widget_instance, "parameters", {})
            }
            if widget_values:
                self.param_widget_instance.apply_parameter_values(widget_values)
                print(
                    "Loaded cached Cellpose parameters into widget from: "
                    f"{latest_settings}"
                )
        except Exception as exc:  # noqa: BLE001 - reported; cached settings are optional
            print(
                "Warning: could not load cached Cellpose settings into widget "
                f"({exc})"
            )

    def _update_thread_count_for_gpu(self, use_cpu: bool):
        """
        Update thread count widget based on use_cpu parameter.
        When GPU is used (use_cpu=False), limit to single thread.
        """
        if use_cpu:
            # CPU mode: allow thread count selection unless function lock applies.
            self._thread_locked_by_gpu = False
            self.thread_count.setToolTip(
                "Number of threads to use for parallel processing"
            )
        else:
            # GPU mode: limit to single thread
            self._thread_locked_by_gpu = True
            self.thread_count.setValue(1)
            self.thread_count.setToolTip(
                "GPU processing requires single thread (automatically set to 1)"
            )
        self._refresh_thread_count_visibility()

    def _refresh_thread_count_visibility(self):
        """Show thread controls only when the value is user-adjustable."""
        thread_locked = self._thread_locked_by_function or self._thread_locked_by_gpu
        self.thread_count_label.setVisible(not thread_locked)
        self.thread_count.setVisible(not thread_locked)

        if thread_locked:
            self.thread_count.setValue(1)
            self.thread_count.setEnabled(False)
        else:
            self.thread_count.setEnabled(True)

    def start_batch_processing(self):
        """
        Initiate multithreaded batch processing of selected files
        """
        # Get selected processing function
        selected_function_name = self.processing_selector.currentText()
        function_info = BatchProcessingRegistry.get_function_info(
            selected_function_name
        )

        if not function_info:
            self.viewer.status = "No processing function selected"
            return

        # Catch a forgotten dimension order before the batch starts, not once
        # per file after it has already failed.
        if not self.confirm_dimension_order(function_info):
            self.viewer.status = (
                "Processing cancelled: select a dimension order first"
            )
            return

        processing_func = function_info["func"]
        output_suffix = function_info["suffix"]

        # Ensure grid overlay cache is reset before each new run
        if getattr(processing_func, "__name__", "") == "create_grid_overlay":
            try:
                from napari_tmidas.processing_functions.grid_view_overlay import (
                    reset_grid_cache,
                )

                reset_grid_cache()
            except ImportError:
                pass

        # Get parameter values if available
        param_values = {}
        if hasattr(self, "param_widget_instance") and hasattr(
            self.param_widget_instance, "get_parameter_values"
        ):
            param_values = self.param_widget_instance.get_parameter_values()

        # Add dimension order hint if not "Auto"
        if hasattr(self, "dimension_order"):
            dim_order = self.dimension_order.currentText()
            if dim_order != "Auto":
                param_values["dimension_order"] = dim_order

        # Determine output folder
        output_folder = self.output_folder.text().strip()
        if not output_folder:
            output_folder = os.path.dirname(self.file_list[0])
        else:
            # make output folder a subfolder of the input folder
            output_folder = os.path.join(self.input_folder, output_folder)

        # Ensure output folder exists
        os.makedirs(output_folder, exist_ok=True)

        # Reset progress tracking
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.processed_files_info = []

        # Update UI
        self.batch_button.setEnabled(False)
        self.cancel_button.setEnabled(True)

        worker_thread_count, self.viewer.status = resolve_thread_count(
            processing_func, param_values, self.thread_count.value()
        )

        # Get output format
        output_format = self.output_format.currentText().lower()

        # Create and start the worker thread
        self.worker = ProcessingWorker(
            self.file_list,
            processing_func,
            param_values,
            output_folder,
            self.input_suffix,
            output_suffix,
            output_format=output_format,
        )

        # Set the thread count from the UI or function attribute
        self.worker.thread_count = worker_thread_count

        # Connect signals
        self.worker.progress_updated.connect(self.update_progress)
        self.worker.file_processed.connect(self.file_processed)
        self.worker.processing_finished.connect(self.processing_finished)
        self.worker.error_occurred.connect(self.processing_error)
        # QThread.finished also fires when run() died on an exception and
        # never reached processing_finished.
        self.worker.finished.connect(self._on_worker_thread_finished)
        # processing_finished is emitted from inside run(), so the thread
        # is still running when that slot drops self.worker. Were that the
        # last reference, PyQt would destroy a running QThread and Qt would
        # abort the whole process ("QThread: Destroyed while thread is
        # still running"). Hold it here until QThread.finished instead.
        self._live_workers.add(self.worker)

        # Record the run before it starts, so a crash still leaves the
        # settings needed to repeat it.
        self._record_run_started(
            selected_function_name,
            function_info,
            param_values,
            output_folder,
            output_suffix,
            output_format,
            worker_thread_count,
        )

        # Start processing
        self.worker.start()

        # Update status
        self.viewer.status = f"Processing {len(self.file_list)} files with {selected_function_name} using {worker_thread_count} threads"

    # ------------------------------------------------------------------
    # Workflow log
    # ------------------------------------------------------------------
    def choose_workflow_log(self):
        """Pick a workflow log and list its runs in the run selector."""
        start_dir = self.input_folder or (
            os.path.dirname(self.file_list[0]) if self.file_list else ""
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load settings from workflow log",
            start_dir,
            "Workflow log (*.jsonl);;All files (*)",
        )
        if path:
            self.load_workflow_log(path)

    def load_workflow_log(self, path: str) -> int:
        """List the batch runs recorded in ``path``; return how many."""
        from napari_tmidas._workflow_replay import (
            BATCH_WIDGET,
            is_replayable,
            load_runs,
        )

        try:
            runs = [
                r for r in load_runs(path)
                if is_replayable(r) and r.get("widget") == BATCH_WIDGET
            ]
        except Exception as exc:  # noqa: BLE001 - shown to the user in the viewer status
            self.viewer.status = f"Could not read workflow log: {exc}"
            return 0
        self._workflow_runs = runs
        self.workflow_run_selector.clear()
        if not runs:
            self.workflow_run_selector.setVisible(False)
            self.viewer.status = f"No batch runs recorded in {path}"
            return 0
        self.workflow_run_selector.addItem(
            f"Choose one of {len(runs)} recorded run(s)…", None
        )
        # Newest first: the run to repeat is usually the last one.
        for index in reversed(range(len(runs))):
            run = runs[index]
            self.workflow_run_selector.addItem(
                f"{str(run.get('time', ''))[:16].replace('T', ' ')} — "
                f"{run.get('function')} ({run.get('status')}, "
                f"{len(run.get('files') or [])} files)",
                index,
            )
        self.workflow_run_selector.setVisible(True)
        self.viewer.status = f"Loaded {len(runs)} run(s) from {path}"
        return len(runs)

    def _on_workflow_run_selected(self, combo_index: int):
        index = self.workflow_run_selector.itemData(combo_index)
        if index is not None:
            self.apply_workflow_run(self._workflow_runs[index])

    def apply_workflow_run(self, run: dict[str, Any]) -> bool:
        """Fill the widget with the settings of a recorded batch run."""
        name = run.get("function")
        if self.processing_selector.findText(name or "") < 0:
            self.viewer.status = (
                f"Function {name!r} of run {run.get('run_id')} is not available"
            )
            return False
        # Rebuilds the parameter widget when the function changes.
        self.processing_selector.setCurrentText(name)
        params = dict(run.get("params") or {})
        dimension_order = params.pop("dimension_order", None)
        if hasattr(self.param_widget_instance, "apply_parameter_values"):
            self.param_widget_instance.apply_parameter_values(params)

        order_index = self.dimension_order.findText(
            run.get("dimension_order") or dimension_order or "Auto"
        )
        if order_index >= 0:
            self.dimension_order.setCurrentIndex(order_index)
            self._dimension_order_user_set = True
            self.update_dimension_order_status()

        # The widget puts its output folder below the input folder, and a
        # blank field means "next to the input files".
        output = run.get("output_folder") or ""
        default = (
            os.path.dirname(os.path.abspath(self.file_list[0]))
            if self.file_list else None
        )
        if output and os.path.abspath(output) == default:
            output = ""
        elif output and self.input_folder:
            output = relative_path(output, self.input_folder)
        self.output_folder.setText(output)

        format_index = self.output_format.findText(
            run.get("output_format") or "tiff", _Qt.MatchFixedString
        )
        if format_index >= 0:
            self.output_format.setCurrentIndex(format_index)
        if self.thread_count.isEnabled() and run.get("thread_count"):
            self.thread_count.setValue(int(run["thread_count"]))

        self.viewer.status = f"Loaded the settings of run {run.get('run_id')}"
        return True

    def _record_run_started(
        self,
        function_name,
        function_info,
        param_values,
        output_folder,
        output_suffix,
        output_format,
        thread_count,
    ):
        self._workflow_run_id = None
        self._workflow_errors = []
        self._workflow_cancel_requested = False
        input_folder =self.input_folder or (
            os.path.dirname(self.file_list[0]) if self.file_list else None
        )
        self._workflow_log = WorkflowLog(input_folder, output_folder)
        self._workflow_run_id = self._workflow_log.run_started(
            widget="batch_processing",
            function=function_name,
            func=function_info.get("func"),
            params=param_values,
            param_schema=param_schema(function_info.get("parameters")),
            files=self.file_list,
            input_suffix=self.input_suffix,
            output_folder=output_folder,
            output_suffix=output_suffix,
            output_format=output_format,
            thread_count=thread_count,
            dimension_order=param_values.get("dimension_order"),
        )

    def _record_run_finished(self, status):
        """Write the run's end record once, whichever signal comes first."""
        run_id = getattr(self, "_workflow_run_id", None)
        if run_id is None:
            return
        self._workflow_run_id = None
        if getattr(self, "_workflow_cancel_requested", False):
            status = "cancelled"
        self._workflow_log.run_finished(
            run_id,
            status=status,
            results=self.processed_files_info,
            errors=self._workflow_errors,
        )

    def _on_worker_thread_finished(self):
        # Only reached with the run still open when the worker raised.
        self._record_run_finished("failed")
        worker = self.sender()
        if worker is not None and worker is self.worker:
            # run() died before processing_finished, which would otherwise
            # leave Start disabled and a Cancel button with nothing to stop.
            self.worker = None
            self.batch_button.setEnabled(True)
            self.cancel_button.setEnabled(False)
        if worker in self._live_workers:
            worker.wait()  # run() has returned; this only joins the thread
            self._live_workers.discard(worker)

    def update_progress(self, value):
        """Update the progress bar"""
        self.progress_bar.setValue(value)

    def file_processed(self, result):
        """Handle a processed file result"""
        self.processed_files_info.append(result)
        # Update table with this single processed file
        self.table.update_processed_files([result])

    def _warn_about_all_zero_outputs(self):
        """Say once, without a modal dialog, which outputs came out empty."""
        empty = [
            name
            for result in self.processed_files_info
            for name in result.get("all_zero_outputs", ())
        ]
        if not empty:
            return
        shown = ", ".join(empty[:5])
        if len(empty) > 5:
            shown += f" and {len(empty) - 5} more"
        message = (
            f"{len(empty)} of the outputs contain only zeros (no labels or "
            f"no signal): {shown}. Check the parameters for these files."
        )
        print(f"⚠️  {message}")
        self.viewer.status = message
        try:
            from napari.utils.notifications import show_warning

            show_warning(message)
        except ImportError:
            pass

    def processing_finished(self):
        """Handle processing completion"""
        cancelled = getattr(self, "_workflow_cancel_requested", False)

        # Update UI
        if not cancelled:
            self.progress_bar.setValue(100)
        self.batch_button.setEnabled(True)
        self.cancel_button.setEnabled(False)

        # Release the widget's handle; _live_workers keeps the thread
        # object alive until it has actually stopped.
        self.worker = None

        self._record_run_finished("finished")

        # Update status
        if cancelled:
            self.viewer.status = (
                f"Processing cancelled after "
                f"{len(self.processed_files_info)} files"
            )
            return
        self.viewer.status = (
            f"Completed processing {len(self.processed_files_info)} files"
        )
        self._warn_about_all_zero_outputs()

        # For grid overlay function, load and display the result
        if hasattr(self, "processing_selector"):
            function_name = self.processing_selector.currentText()
            if "grid" in function_name.lower():
                # Import here to avoid circular dependency
                try:
                    from napari_tmidas.processing_functions.grid_view_overlay import (
                        _grid_output_path,
                    )

                    if _grid_output_path:
                        import tifffile

                        # Load TIF image
                        grid_image = tifffile.imread(_grid_output_path)

                        # Add to viewer
                        self.viewer.add_image(
                            grid_image,
                            name=f"Grid Overlay ({len(self.file_list)} pairs)",
                            rgb=True,
                        )
                        print("\n✨ Grid overlay added to napari viewer!")

                        # Show message box with output location
                        msg = QMessageBox(self)
                        msg.setIcon(QMessageBox.Information)
                        msg.setWindowTitle("Grid Overlay Complete")
                        msg.setText(
                            f"Grid overlay created successfully!\n\nProcessed {len(self.file_list)} image pairs"
                        )
                        msg.setInformativeText(
                            f"Saved to:\n{_grid_output_path}"
                        )
                        msg.setStandardButtons(QMessageBox.Ok)
                        msg.exec()

                        # Reset the grid cache for next run
                        from napari_tmidas.processing_functions.grid_view_overlay import (
                            reset_grid_cache,
                        )

                        reset_grid_cache()
                except (FileNotFoundError, OSError, ValueError) as e:
                    print(f"Could not load grid overlay: {e}")

    def processing_error(self, filepath, error_msg):
        """Handle processing errors"""
        enhanced_error = _enhance_processing_error_message(error_msg)
        print(f"Error processing {filepath}: {enhanced_error}")
        self.viewer.status = f"Error processing {filepath}: {enhanced_error}"
        if getattr(self, "_workflow_run_id", None) is not None:
            self._workflow_errors.append({"file": filepath, "error": error_msg})

    def cancel_processing(self):
        """Cancel the current processing operation"""
        # Cancel any running cellpose subprocesses
        if cancel_cellpose_processing:
            cancel_cellpose_processing()

        if self.worker and self.worker.isRunning():
            # Do not wait() here: that blocks the GUI thread until every
            # running file is done. The worker drops the queued files and
            # emits processing_finished once the running ones have
            # returned; the UI and the end record are reset there.
            self.worker.stop()
            self._workflow_cancel_requested = True
            self.cancel_button.setEnabled(False)
            self.viewer.status = (
                "Cancelling: waiting for the files already in progress "
                "to finish"
            )


def napari_experimental_provide_dock_widget():
    """
    Provide the file selector widget to Napari
    """
    return file_selector
