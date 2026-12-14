# processing_functions/scipy_filters.py
"""
Processing functions that depend on SciPy.
"""
import numpy as np

try:
    from scipy import ndimage

    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("SciPy not available, some processing functions will be disabled")


def _spatial_blocks(label_image, dimension_order, function_name):
    """
    Split `label_image` into its spatial (Z)YX blocks, one per T/C index.

    For the label functions here that rescale objects with ``ndimage.zoom``:
    zoom scales every axis it is given, so handing it a whole TZYX stack
    scales time like space -- dropping timepoints and moving each object
    into another frame, with no error.  Blocks are views, cut exactly as
    ``_iter_dimension_blocks`` cuts them for labelling (Z kept with YX).
    """
    from napari_tmidas.processing_functions.skimage_filters import (
        _iter_dimension_blocks,
    )

    try:
        return list(_iter_dimension_blocks(label_image, dimension_order))
    except ValueError:
        raise ValueError(
            f"Cannot tell which axes of a {label_image.ndim}D label image "
            f"are spatial from dimension_order={dimension_order!r}. Select "
            "the dimension order (e.g. ZYX, TYX, TZYX) from the dimension "
            f"order dropdown: {function_name} scales Z, Y and X only, and "
            "guessing could scale the time or channel axis as well."
        ) from None

from napari_tmidas._registry import BatchProcessingRegistry
from napari_tmidas.processing_functions._chunked import (
    _is_lazy,
    chunked,
    independent_leading,
    lazy_capable,
    plane_wise_only,
)


def _is_whole(blocks, label_image) -> bool:
    """
    Whether `_spatial_blocks` returned the whole array as its only block.

    One block is not enough: a stack with a single timepoint or channel also
    yields one, but it is ``stack[0]`` -- integer-indexed, with that axis
    gone.  Returning its result as the whole answer turned a (1, Z, Y, X)
    stack into (Z, Y, X).
    """
    return len(blocks) == 1 and blocks[0][1].ndim == label_image.ndim


def _check_spatial_order(ndim, dimension_order, function_name):
    """
    Raise `_spatial_blocks`' error for a hint that cannot be resolved, and
    return the spatial block's rank -- without touching any pixels.  Run on
    a one-element stand-in, so a lazy stack is refused before it is read
    rather than after.
    """
    probe = np.empty((1,) * ndim, dtype=np.uint8)
    return _spatial_blocks(probe, dimension_order, function_name)[0][1].ndim

if SCIPY_AVAILABLE:

    @BatchProcessingRegistry.register(
        name="Resize Labels (Nearest, SciPy)",
        suffix="_scaled",
        description="Scale a label mask or label image about the image centre by a factor, with nearest-neighbor interpolation so label values are preserved. The image keeps its size.",
        parameters={
            "scale_factor": {
                "type": "float",
                "default": 1.0,
                "min": 0.01,
                "max": 10.0,
                "description": "Factor by which to resize the label image (e.g., 0.8 for 80% size, 1.2 for 120% size). 1.0 means no resizing.",
            },
        },
    )
    @lazy_capable
    def resize_labels(
        label_image: np.ndarray,
        scale_factor: float = 1.0,
        dimension_order: str = "Auto",
    ) -> np.ndarray:
        """
        Resize labeled objects while maintaining original array dimensions.

        Objects are scaled isotropically in their spatial axes (Z, Y, X) and
        centered within the original coordinate system, preserving spatial
        relationships with other data.  Time and channel axes are never
        scaled: each timepoint/channel is resized on its own.

        Parameters
        ----------
        label_image : np.ndarray
            2D (YX) or higher label image where each unique value represents
            a distinct object
        scale_factor : float
            Scaling factor (e.g., 0.8 = 80% size, 1.2 = 120% size)
        dimension_order : str
            Axis order from the batch widget's dropdown (e.g. "ZYX", "TYX",
            "TZYX").  Required for anything above 2D: a 3D stack may be a
            volume or a time series, and treating T as spatial zooms it like
            one -- dropping timepoints and moving each object into a
            different frame.

        Returns
        -------
        np.ndarray
            Resized label image with same dimensions as input

        Notes
        -----
        1. **Split.** Each 2D image or 3D volume is scaled on its own: every
           timepoint and channel separately. For 3D and larger images, set
           the dimension order (``Auto`` gives an error), so that time is not
           scaled like Z.
        2. **Scale.** Z, Y and X are all scaled by ``scale_factor``, counted
           in pixels/voxels: with anisotropic voxels, the object is scaled
           by the same number of voxels per axis, not the same distance in
           µm. Nearest-neighbor interpolation gives every new pixel the label
           of the nearest original pixel, so labels never blend and no new
           IDs appear. Shrinking can remove thin parts and small objects
           completely.
        3. **Keep the size.** The image keeps its shape: a shrunken result
           is placed in the centre and padded with 0, an enlarged one is
           cropped to its central part.

        **Objects move unless they are at the centre.** The scaling is about
        the centre of the image, not each object's centre, like zooming the
        whole image. Shrinking moves objects towards the image centre, and
        enlarging moves them outwards, so objects near the border leave the
        image. In a 40 x 40 image with ``scale_factor = 0.5``, an object at
        rows and columns 2 to 9 ends up at 11 to 14. The labels therefore
        stay aligned with the intensity image only if that is scaled about
        its centre by the same factor.
        """
        scale_factor = float(scale_factor)
        if scale_factor == 1.0:
            return label_image.copy()

        if _is_lazy(label_image):
            # Each (Z)YX volume is resized on its own, so a lazy stack maps
            # over blocks cut along the leading T/C axes.
            _check_spatial_order(
                label_image.ndim, dimension_order, "Resize Labels"
            )
            return _resize_label_stack_chunked(
                label_image,
                scale_factor=scale_factor,
                dimension_order=dimension_order,
            )
        return _resize_label_stack(label_image, scale_factor, dimension_order)

    def _resize_label_stack(
        label_image: np.ndarray, scale_factor: float, dimension_order: str
    ) -> np.ndarray:
        """Resize every spatial block of `label_image` (or of one Dask
        block of it -- the T/C split is the same either way)."""
        blocks = _spatial_blocks(label_image, dimension_order, "Resize Labels")
        if _is_whole(blocks, label_image):
            return _resize_label_block(label_image, scale_factor)
        result = np.empty_like(label_image)
        for index, block in blocks:
            result[index] = _resize_label_block(block, scale_factor)
        return result

    # independent_leading splits exactly where _iter_dimension_blocks does:
    # the leading run of T/C axes, Z kept with YX.
    _resize_label_stack_chunked = chunked(
        trailing_whole=independent_leading()
    )(_resize_label_stack)

    def _resize_label_block(
        label_image: np.ndarray, scale_factor: float
    ) -> np.ndarray:
        """Zoom every axis of `label_image` -- all of which must be spatial
        -- about its centre, keeping its shape."""
        from scipy.ndimage import zoom

        original_shape = np.array(label_image.shape)

        # Resize the labeled objects
        scaled = zoom(
            label_image,
            zoom=scale_factor,
            order=0,  # Preserve label values
            grid_mode=True,  # Consistent coordinate system
            mode="grid-constant",
            cval=0,
        ).astype(label_image.dtype)

        new_shape = np.array(scaled.shape)
        result = np.zeros(original_shape, dtype=label_image.dtype)

        # Center the resized objects in the original array
        offset = ((original_shape - new_shape) / 2).astype(int)

        if scale_factor < 1.0:
            # Place smaller objects in center
            slices = tuple(slice(o, o + s) for o, s in zip(offset, new_shape))
            result[slices] = scaled
        else:
            # Extract center region from larger objects
            slices = tuple(
                slice(-o if o < 0 else 0, s - o if o < 0 else s)
                for o, s in zip(offset, original_shape)
            )
            result = scaled[slices]

        return result

    @BatchProcessingRegistry.register(
        name="Subdivide Labels into 3 Layers",
        suffix="_layers",
        description="Subdivide each labeled object into 3 concentric layers and return a single label image where each layer receives a unique ID offset.",
        parameters={
            "is_half_body": {
                "type": bool,
                "default": False,
                "description": "Enable this if the object is cut in half (e.g., half-spheroid). This will create layers as if it were a full body, so the cut surface shows inner/middle/outer layers.",
            },
            "cut_axis": {
                "type": int,
                "default": 0,
                "min": 0,
                "max": 2,
                "description": "For half-bodies: which axis the object is cut along (0=Z, 1=Y, 2=X). Only the cut axis will be scaled 2x, not all dimensions.",
            },
        },
    )
    @lazy_capable
    def subdivide_labels_3layers(
        label_image: np.ndarray,
        is_half_body: bool = False,
        cut_axis: int = 0,
        dimension_order: str = "Auto",
    ) -> np.ndarray:
        """Subdivide labeled objects into three concentric layers.

        Each object is partitioned into inner, middle, and outer shells of
        approximately equal thickness, per timepoint/channel: only Z, Y and X
        are scaled.  Object ``n`` becomes ``n`` (core), ``n + max`` (middle)
        and ``n + 2*max`` (outer), where ``max`` is the largest label in the
        whole stack -- so a tracked object keeps the same layer IDs in every
        frame.

        Parameters
        ----------
        label_image : np.ndarray
            Label image where each unique value represents a distinct object.
        is_half_body : bool, optional
            See ``_subdivide_label_block``.
        cut_axis : int, optional
            For half-bodies: the cut axis *within the spatial block* (0=Z,
            1=Y, 2=X for a ZYX volume).
        dimension_order : str
            Axis order from the batch widget's dropdown (e.g. "ZYX", "TZYX").
            Required above 2D, for the same reason as in ``resize_labels``.

        Returns
        -------
        numpy.ndarray
            Single label image containing all three layers with unique label IDs.

        Notes
        -----
        1. **Shrink.** Make two copies of the label image, shrunk to 67% and
           33% of its size about the image centre, as **Resize Labels**
           does.
        2. **Layer.** The 33% copy is the core, the 67% copy minus the core
           is the middle layer, and the original object minus the 67% copy
           is the outer layer.
        3. **Number.** Object *n* becomes *n* (core), *n + max* (middle)
           and *n + 2 max* (outer), where *max* is the largest label ID in
           the whole file. With *max* = 10, object 3 becomes 3, 13 and 23.
           Because *max* is taken from the whole file, a tracked object gets
           the same layer IDs in every timepoint. The data type is widened if
           *3 max* doesn't fit.

        For a round object at the centre of the image, the layer boundaries
        lie at 1/3 and 2/3 of its radius, giving three layers of about equal
        thickness.

        **Only for an object at the centre of the image.** The copies are
        shrunk about the image centre, not each object's centre. For an
        object away from the centre, the core and middle layer shift
        towards the image centre and can lie partly or entirely outside the
        object: in a 60 x 60 image, the core of a disc centred at (10, 10)
        lands outside the disc. Crop the image around a single object first,
        e.g. a spheroid or organoid.

        **Half bodies** (``is_half_body``): for an object cut in half, such
        as a half-spheroid imaged up to its cut surface. Along ``cut_axis``
        (0 = Z, 1 = Y, 2 = X of a ZYX volume), the image is cropped to the
        object's extent and mirrored at the end with the larger area, which
        is taken to be the cut surface. The layers are computed for the
        completed body, and the original half is kept, so the cut surface
        shows all three layers.

        **Dimensions:** each 2D image or 3D volume (every timepoint and
        channel) is layered separately. For 3D and larger images, set the
        dimension order (``Auto`` gives an error).
        """
        name = "Subdivide Labels into 3 Layers"
        block_ndim = _check_spatial_order(
            label_image.ndim, dimension_order, name
        )
        if is_half_body and (cut_axis < 0 or cut_axis >= block_ndim):
            raise ValueError(
                f"cut_axis must be between 0 and {block_ndim - 1}, got {cut_axis}"
            )

        # Bail out before the expensive zooms if there is nothing to do.  On
        # a lazy stack this is the one whole-stack pass: the layer-ID offset
        # and result dtype must be the stack's, not each block's.
        lazy = _is_lazy(label_image)
        max_label = int(label_image.max()) if label_image.size else 0
        if max_label == 0:
            return np.zeros_like(label_image)

        # Layer IDs reach 3 * max_label; pick the narrowest dtype that holds
        # them, once for the whole stack so every block agrees.
        if np.issubdtype(label_image.dtype, np.integer):
            max_needed = max_label * 3
            for dtype in (label_image.dtype, np.uint32, np.uint64):
                if max_needed <= np.iinfo(dtype).max:
                    result_dtype = dtype
                    break
            else:
                result_dtype = np.uint64
        else:
            result_dtype = np.uint32

        layer = dict(
            is_half_body=is_half_body,
            cut_axis=cut_axis,
            max_label=max_label,
            result_dtype=np.dtype(result_dtype),
            dimension_order=dimension_order,
        )
        if lazy:
            return _subdivide_label_stack_chunked(label_image, **layer)
        return _subdivide_label_stack(label_image, **layer)

    def _subdivide_label_stack(
        label_image: np.ndarray,
        is_half_body: bool,
        cut_axis: int,
        max_label: int,
        result_dtype,
        dimension_order: str,
    ) -> np.ndarray:
        """Subdivide every spatial block of `label_image` (or of one Dask
        block of it), with the stack-wide `max_label` and `result_dtype`.

        An empty block -- a frame with no objects, which a Dask block can
        be on its own -- is zeros of `result_dtype`, so every block agrees
        on the dtype the chunked map declares."""
        blocks = _spatial_blocks(
            label_image, dimension_order, "Subdivide Labels into 3 Layers"
        )
        layer = dict(
            is_half_body=is_half_body,
            cut_axis=cut_axis,
            max_label=max_label,
            result_dtype=result_dtype,
        )
        if _is_whole(blocks, label_image) and label_image.any():
            return _subdivide_label_block(label_image, **layer)
        result = np.zeros(label_image.shape, dtype=result_dtype)
        for index, block in blocks:
            if block.any():
                result[index] = _subdivide_label_block(block, **layer)
        return result

    _subdivide_label_stack_chunked = chunked(
        trailing_whole=independent_leading()
    )(_subdivide_label_stack)

    def _subdivide_label_block(
        label_image: np.ndarray,
        is_half_body: bool,
        cut_axis: int,
        max_label: int,
        result_dtype,
    ) -> np.ndarray:
        """Subdivide the objects of one spatial block into three layers.

        Every axis of `label_image` is treated as spatial.  `max_label` and
        `result_dtype` come from the whole stack (see the caller).

        Each object is partitioned into inner, middle, and outer shells of approximately
        equal thickness. The layers are combined into a single label image using
        non-overlapping ID ranges so they remain distinguishable.

        Parameters
        ----------
        label_image : np.ndarray
            Label image where each unique value represents a distinct object.
        is_half_body : bool, optional
            If True, treats the object as a half-body (e.g., half-spheroid cut at a plane).
            Only the specified cut_axis will be scaled by 2x (not all dimensions) to avoid
            excessive memory usage. The cut surface will then show all three layers
            (inner, middle, outer) as if it were the interior of a complete object.
            Default is False.
        cut_axis : int, optional
            For half-bodies: specifies which axis the object is cut along (0=Z, 1=Y, 2=X).
            Only this axis will be scaled 2x to virtually complete the object. For a
            hemisphere cut horizontally, use axis 0 (Z). Default is 0.

        Returns
        -------
        numpy.ndarray
            Single label image containing all three layers with unique label IDs.
        """
        # Define scale factors for the three boundaries
        # To get equal thickness, we need to think about the "radius" reduction
        # For 3 equal layers, we want boundaries at 1.0, ~0.67, ~0.33
        scale_middle = 0.67  # ~67% size
        scale_inner = 0.33  # ~33% size

        original_shape = np.array(label_image.shape)

        # Store information for mapping back to original coordinates
        half_body_offset = None
        cut_at_beginning = None

        # If it's a half-body, we need to virtually "complete" the object first
        # by mirroring it along the cut axis to create a full object
        if is_half_body:
            # Validate cut_axis
            if cut_axis < 0 or cut_axis >= label_image.ndim:
                raise ValueError(
                    f"cut_axis must be between 0 and {label_image.ndim - 1}, got {cut_axis}"
                )

            # Find bounding box of the object along cut_axis
            axes_to_sum = tuple(
                i for i in range(label_image.ndim) if i != cut_axis
            )
            projection = np.sum(label_image > 0, axis=axes_to_sum)
            nonzero_indices = np.where(projection > 0)[0]

            if len(nonzero_indices) == 0:
                # Empty image
                return np.zeros_like(label_image)

            # Get bounding box along cut axis
            bbox_start = nonzero_indices[0]
            bbox_end = nonzero_indices[-1] + 1

            # Extract just the object portion along cut_axis
            extract_slices = [slice(None)] * label_image.ndim
            extract_slices[cut_axis] = slice(bbox_start, bbox_end)
            object_portion = label_image[tuple(extract_slices)]

            # Determine which end has the cut surface (max area)
            # by checking areas at both ends of the object portion
            object_projection = np.sum(object_portion > 0, axis=axes_to_sum)
            first_slice_area = object_projection[0]
            last_slice_area = object_projection[-1]

            # Mirror this portion to create a complete object
            flipped = np.flip(object_portion, axis=cut_axis)

            if first_slice_area >= last_slice_area:
                # Cut surface is at the beginning, so concatenate [flipped, original]
                # This places the cut surface (the first slice) in the middle
                work_image = np.concatenate(
                    [flipped, object_portion], axis=cut_axis
                )
                cut_at_beginning = True
            else:
                # Cut surface is at the end, so concatenate [original, flipped]
                # This places the cut surface (the last slice) in the middle
                work_image = np.concatenate(
                    [object_portion, flipped], axis=cut_axis
                )
                cut_at_beginning = False

            work_shape = np.array(work_image.shape)

            # Remember the offset for mapping back
            half_body_offset = bbox_start
        else:
            work_image = label_image
            work_shape = original_shape

        # Helper function to create a scaled version centered in working space
        def create_scaled_labels(scale_factor):
            if scale_factor == 1.0:
                return work_image.copy()

            scaled = ndimage.zoom(
                work_image,
                zoom=scale_factor,
                order=0,  # Preserve label values
                grid_mode=True,  # Consistent coordinate system
                mode="grid-constant",
                cval=0,
            ).astype(work_image.dtype)

            new_shape = np.array(scaled.shape)
            result = np.zeros(work_shape, dtype=work_image.dtype)

            # Center the resized objects in the working array
            offset = ((work_shape - new_shape) / 2).astype(int)
            slices = tuple(slice(o, o + s) for o, s in zip(offset, new_shape))
            result[slices] = scaled

            return result

        # Create the two scaled versions.  The outer boundary is `work_image`
        # itself — copying it into `full_labels` and again into `layer3`, as
        # well as materialising separate layer1/layer2/layer3 arrays, held
        # eight full-size arrays at once.  Composing straight into `result`
        # below needs only work_image + middle + inner + result + one mask.
        middle_labels = create_scaled_labels(
            scale_middle
        )  # Middle boundary (~67%)
        inner_labels = create_scaled_labels(
            scale_inner
        )  # Inner boundary (~33%)

        result = np.zeros(work_shape, dtype=result_dtype)

        # Assign core → middle shell → outer shell, in that order.  Zoom
        # rounding can leave a voxel claimed by more than one boundary, and
        # the original built the layers separately and wrote them in this
        # order, so the outer shell wins those ties.  One reusable boolean
        # mask is threaded through all three.
        #
        # Layer 1 (innermost core): the inner boundary itself
        mask = inner_labels > 0
        if mask.any():
            result[mask] = inner_labels[mask].astype(
                result_dtype, copy=False
            )

        # Layer 2 (middle shell): middle boundary minus the inner boundary
        np.logical_and(middle_labels > 0, inner_labels == 0, out=mask)
        if mask.any():
            result[mask] = (
                middle_labels[mask].astype(result_dtype, copy=False)
                + max_label
            )
        del inner_labels

        # Layer 3 (outermost shell): work_image minus the middle boundary
        np.logical_and(work_image > 0, middle_labels == 0, out=mask)
        if mask.any():
            result[mask] = work_image[mask].astype(
                result_dtype, copy=False
            ) + (2 * max_label)
        del middle_labels, mask

        # If half-body mode, extract back the original half and place in original coordinates
        if is_half_body:
            # Extract the appropriate half depending on where the cut surface was
            slices = [slice(None)] * result.ndim
            mid_point = work_shape[cut_axis] // 2

            if cut_at_beginning:
                # Cut surface was at the beginning, we concatenated [flipped, original]
                # So extract the second half to get back the original
                slices[cut_axis] = slice(mid_point, work_shape[cut_axis])
            else:
                # Cut surface was at the end, we concatenated [original, flipped]
                # So extract the first half to get back the original
                slices[cut_axis] = slice(0, mid_point)

            result_object = result[tuple(slices)]

            # Place back into original volume at original position
            final_result = np.zeros(original_shape, dtype=result.dtype)
            place_slices = [slice(None)] * result.ndim
            place_slices[cut_axis] = slice(
                half_body_offset,
                half_body_offset + result_object.shape[cut_axis],
            )
            final_result[tuple(place_slices)] = result_object
            result = final_result

        return result

    @BatchProcessingRegistry.register(
        name="Gaussian Blur",
        suffix="_blurred",
        description="Apply Gaussian blur to the image. Supports dimension_order hint (TYX, ZYX, etc.) to process frame-by-frame or apply 3D blur. For multichannel images, select which channel(s) to process.",
        parameters={
            "sigma": {
                "type": float,
                "default": 1.0,
                "min": 0.1,
                "max": 10.0,
                "description": "Standard deviation for Gaussian kernel",
            },
            "channel": {
                "type": str,
                "default": "all",
                "widget_type": "channel_selector",
                "description": "Select which channel to process (automatically detected from multichannel images)",
            },
        },
    )
    @chunked(trailing_whole=plane_wise_only(
        {"TYX", "CYX", "TCYX", "TZYX", "ZCYX", "TZCYX", "TCZYX"}
    ))
    def gaussian_blur(
        image: np.ndarray, sigma: float = 1.0, dimension_order: str = "Auto", channel: str = "all"
    ) -> np.ndarray:
        """
        Apply Gaussian blur to the image.

        Args:
            image: Input image (YX, TYX, ZYX, CYX, TCYX, TZYX, etc.)
            sigma: Standard deviation for Gaussian kernel
            dimension_order: Dimension interpretation hint (Auto, YX, TYX, ZYX, CYX, TCYX, etc.)
                            If TYX/CYX: processes each frame/channel independently (2D blur per slice)
                            If ZYX: applies 3D blur to spatial volume
                            If YX or Auto: processes as-is
            channel: Which channel to process (handled automatically by the processing worker)

        Returns:
            Blurred image with same shape as input
        """
        # Handle different dimension orders
        if dimension_order in ["TYX", "CYX"] and len(image.shape) == 3:
            # Process frame-by-frame or channel-by-channel (2D blur)
            result = np.zeros_like(image)
            for i in range(image.shape[0]):
                result[i] = ndimage.gaussian_filter(image[i], sigma=sigma)
            return result
        elif (
            dimension_order in ["TCYX", "TZYX", "ZCYX"]
            and len(image.shape) == 4
        ):
            # Process each T/Z and C slice independently (2D blur)
            result = np.zeros_like(image)
            for i in range(image.shape[0]):
                for j in range(image.shape[1]):
                    result[i, j] = ndimage.gaussian_filter(
                        image[i, j], sigma=sigma
                    )
            return result
        elif (
            dimension_order in ["TZCYX", "TCZYX"]
            and len(image.shape) == 5
        ):
            # Process each leading-axis combination independently (2D blur)
            result = np.zeros_like(image)
            for i in range(image.shape[0]):
                for j in range(image.shape[1]):
                    for k in range(image.shape[2]):
                        result[i, j, k] = ndimage.gaussian_filter(
                            image[i, j, k], sigma=sigma
                        )
            return result
        elif dimension_order == "ZYX" and len(image.shape) == 3:
            # Apply 3D blur to spatial volume
            return ndimage.gaussian_filter(image, sigma=sigma)
        else:
            # YX, Auto, or other: process as-is
            return ndimage.gaussian_filter(image, sigma=sigma)

    def _median_filter_size_tuple(dimension_order, ndim, size):
        """
        Build a per-axis window size for ndimage.median_filter matching the
        branches below: `size` on axes the filter should span spatially, 1 on
        axes that must stay independent (T, C, ...). A window of 1 along an
        axis is mathematically equivalent to looping over that axis, but lets
        scipy (or Dask, via map_overlap) handle it in a single nd call.
        """
        if dimension_order in ["TYX", "CYX"] and ndim == 3:
            return (1, size, size)
        elif dimension_order in ["TCYX", "TZYX", "ZCYX"] and ndim == 4:
            return (1, 1, size, size)
        elif dimension_order in ["TZCYX", "TCZYX"] and ndim == 5:
            return (1, 1, 1, size, size)
        elif dimension_order == "ZYX" and ndim == 3:
            return (size, size, size)
        elif ndim >= 3:
            # Auto or an unrecognized hint on data with more than 2 axes:
            # assume the last two axes are spatial (Y, X) and everything
            # before them (T, C, Z, ...) stays independent. Filtering across
            # those leading axes by default would blend unrelated
            # frames/channels together, and for Zarr chunks with size 1
            # along those axes (typical for TCZYX layouts) a >0 map_overlap
            # depth on them is invalid and raises.
            return (1,) * (ndim - 2) + (size, size)
        else:
            # YX (2D): filter every axis
            return (size,) * ndim

    def _clamp_overlap_depth(image, depth, label):
        """
        dask.array.map_overlap requires depth to be smaller than the chunk
        size along that axis, or it raises. The dimension-aware window
        sizing above already keeps depth at 0 on axes that must stay
        independent, but as a last-resort safety net for parameter
        combinations it doesn't cover (e.g. a large window on an axis that
        happens to have small chunks), clamp instead of crashing.
        """
        clamped = dict(depth)
        for axis, d in depth.items():
            if d <= 0:
                continue
            min_chunk = min(image.chunks[axis])
            max_allowed = max(0, min_chunk - 1)
            if d > max_allowed:
                print(
                    f"Warning: {label} overlap depth {d} on axis {axis} "
                    f"exceeds smallest chunk size {min_chunk}; clamping to "
                    f"{max_allowed} (results near chunk boundaries on this "
                    "axis may be slightly less accurate)."
                )
                clamped[axis] = max_allowed
        return clamped

    def _median_filter_dask(image, size: int, dimension_order: str):
        """
        Apply the median filter to a Dask array chunk-by-chunk via
        map_overlap, so only a halo of `size // 2` pixels around each chunk
        is exchanged instead of loading the whole array into memory.
        """
        import dask.array as da

        size_tuple = _median_filter_size_tuple(
            dimension_order, image.ndim, size
        )
        depth_radius = size // 2
        depth = {
            axis: (depth_radius if axis_size > 1 else 0)
            for axis, axis_size in enumerate(size_tuple)
        }
        depth = _clamp_overlap_depth(image, depth, "median filter")

        print(
            f"Applying median filter to Dask array with shape {image.shape}, "
            f"chunks {image.chunks}, window={size_tuple}, overlap depth={depth}"
        )

        return da.map_overlap(
            ndimage.median_filter,
            image,
            size=size_tuple,
            depth=depth,
            boundary="reflect",
            dtype=image.dtype,
        )

    @BatchProcessingRegistry.register(
        name="Median Filter",
        suffix="_median",
        description="Apply median filter for noise reduction. Supports dimension_order hint (TYX, ZYX, etc.) to process frame-by-frame or apply 3D filter. For multichannel images, select which channel(s) to process.",
        parameters={
            "size": {
                "type": int,
                "default": 3,
                "min": 3,
                "max": 15,
                "description": "Size of the median filter window",
            },
            "channel": {
                "type": str,
                "default": "all",
                "widget_type": "channel_selector",
                "description": "Select which channel to process (automatically detected from multichannel images)",
            },
        },
    )
    def median_filter(
        image: np.ndarray,
        size: int = 3,
        dimension_order: str = "Auto",
        channel: str = "all",
        _source_filepath: str = None,
    ) -> np.ndarray:
        """
        Apply median filter for noise reduction.

        Args:
            image: Input image (YX, TYX, ZYX, CYX, TCYX, TZYX, etc.). Can be a
                Dask array, in which case chunks are filtered in place (with a
                halo) via map_overlap instead of loading the whole array.
            size: Size of the median filter window
            dimension_order: Dimension interpretation hint (Auto, YX, TYX, ZYX, CYX, TCYX, etc.)
                            If TYX/CYX: processes each frame/channel independently (2D filter per slice)
                            If ZYX: applies 3D filter to spatial volume
                            If YX or Auto: processes as-is

        Returns:
            Filtered image with same shape as input
        """
        is_dask = hasattr(image, "chunks") and hasattr(image, "map_blocks")
        if is_dask:
            return _median_filter_dask(image, size, dimension_order)

        size_tuple = _median_filter_size_tuple(
            dimension_order, image.ndim, size
        )
        return ndimage.median_filter(image, size=size_tuple)

else:
    # Export stub functions that raise ImportError when called
    def gaussian_blur(*args, **kwargs):
        raise ImportError(
            "SciPy is not available. Please install scipy to use this function."
        )

    def median_filter(*args, **kwargs):
        raise ImportError(
            "SciPy is not available. Please install scipy to use this function."
        )
