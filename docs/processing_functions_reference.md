# Processing Function Reference

<!-- Generated from the function registry by
     `python -m napari_tmidas.function_reference`. Don't edit by hand:
     change the function's registration in the code and regenerate. -->

Every batch processing function with its parameters, defaults and source code, generated from the code itself. For what the functions are for and how to combine them, see [All processing functions](all_processing_functions.md) and the guides linked there.

The same information is available in Python:

```python
from napari_tmidas import describe, list_processing_functions

list_processing_functions()  # names of all functions
print(describe("Merge Small Labels to Neighbors"))
```

## Functions (48)

- [Adaptive Threshold (Bright Bias)](#adaptive-threshold-bright-bias)
- [Binary to Labels](#binary-to-labels)
- [CAREamics Denoise (N2V/CARE)](#careamics-denoise-n2vcare)
- [Cellpose-SAM Segmentation](#cellpose-sam-segmentation)
- [CLAHE (Adaptive Histogram Equalization)](#clahe-adaptive-histogram-equalization)
- [Compress with Zstandard](#compress-with-zstandard)
- [Convert to 8-bit (uint8)](#convert-to-8-bit-uint8)
- [Convpaint Prediction](#convpaint-prediction)
- [Extract Regionprops to CSV](#extract-regionprops-to-csv)
- [Filter Label by ID](#filter-label-by-id)
- [Filter Labels by Intensity (K-medoids)](#filter-labels-by-intensity-k-medoids)
- [Gamma Correction](#gamma-correction)
- [Gaussian Blur](#gaussian-blur)
- [Grid View: Intensity + Labels Overlay](#grid-view-intensity--labels-overlay)
- [Intersect Label Images](#intersect-label-images)
- [Invert Binary Labels](#invert-binary-labels)
- [Invert Image](#invert-image)
- [Keep Slice Range by Area](#keep-slice-range-by-area)
- [Label-Based Cropping](#label-based-cropping)
- [Labels to Binary](#labels-to-binary)
- [Manual Thresholding (8-bit)](#manual-thresholding-8-bit)
- [Max Z Projection](#max-z-projection)
- [Max Z Projection (TZYX)](#max-z-projection-tzyx)
- [Median Filter](#median-filter)
- [Merge Color Channels](#merge-color-channels)
- [Merge Small Labels to Neighbors](#merge-small-labels-to-neighbors)
- [Merge Timepoints](#merge-timepoints)
- [Mirror Labels](#mirror-labels)
- [Otsu Thresholding (instance)](#otsu-thresholding-instance)
- [Otsu Thresholding (semantic)](#otsu-thresholding-semantic)
- [Percentile Threshold (Keep Brightest)](#percentile-threshold-keep-brightest)
- [Regionprops Summary Statistics](#regionprops-summary-statistics)
- [Remove Small Labels](#remove-small-labels)
- [Resize Image by YX Scale (skimage)](#resize-image-by-yx-scale-skimage)
- [Resize Labels (Nearest, SciPy)](#resize-labels-nearest-scipy)
- [Resize Zarr by YX Scale (OME-Zarr native)](#resize-zarr-by-yx-scale-ome-zarr-native)
- [RGB to Labels](#rgb-to-labels)
- [Rolling Ball Background Subtraction](#rolling-ball-background-subtraction)
- [Semantic to Instance Segmentation](#semantic-to-instance-segmentation)
- [Split Color Channels](#split-color-channels)
- [Split TZYX into ZYX TIFs](#split-tzyx-into-zyx-tifs)
- [Spotiflow Spot Detection](#spotiflow-spot-detection)
- [Subdivide Labels into 3 Layers](#subdivide-labels-into-3-layers)
- [Track Cells with HOCT](#track-cells-with-hoct)
- [Track Cells with Trackastra](#track-cells-with-trackastra)
- [Track Cells with Ultrack (Segmentation Ensemble)](#track-cells-with-ultrack-segmentation-ensemble)
- [Track Statistics (QC)](#track-statistics-qc)
- [VisCy Virtual Staining](#viscy-virtual-staining)

---

### Adaptive Threshold (Bright Bias)

Adaptive thresholding biased to keep bright regions. Supports dimension_order hint (TYX, ZYX, etc.) so multi-dimensional stacks are thresholded per-slice instead of blending the neighborhood across T/C. For multichannel images, select which channel(s) to process.

**Output suffix:** `_adaptive_bright`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `adaptive_threshold_bright()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `block_size` | int | `35` | 3 to 201 | Size of local neighborhood (must be odd) |
| `offset` | float | `-10.0` | -128.0 to 128.0 | Constant subtracted from mean (negative = keep more bright pixels) |
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Binary to Labels

Convert binary images to label images (connected components). Supports dimension_order hint (TYX, ZYX, etc.) to process frame-by-frame or slice-by-slice. For multichannel images, select which channel to process.

**Output suffix:** `_labels`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `binary_to_labels()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

#### How it works

Every connected region of non-zero pixels/voxels becomes one label.
Pixels touching only at a corner are connected (8-connectivity in 2D,
26-connectivity in 3D), so objects that touch diagonally get the same
label. Labels are numbered from 1 in scan order. The output is a 32-bit
label image.

**Dimensions:** Z is kept together with Y and X, so an object that spans
several Z slices gets one label. Each timepoint and channel is labeled
separately, and labels restart at 1 in each: the same label in two
timepoints is not the same object. For 3D and larger images, set the
dimension order (``Auto`` gives an error), because ``ZYX`` and ``TYX``
give different results.

The input doesn't have to be strictly binary: regions of different
values stay separate even where they touch, so this finds the same
objects as **Semantic to Instance Segmentation**.

---

### CAREamics Denoise (N2V/CARE)

Denoise images using CAREamics (Noise2Void or CARE model). Supports YX (2D), ZYX (3D), TYX (2D+time), and TZYX (3D+time). For multichannel images, select which channel to denoise.

**Output suffix:** `_denoised`  
**Source:** [`careamics_denoising.py`](../src/napari_tmidas/processing_functions/careamics_denoising.py), `careamics_denoise()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to denoise (automatically detected from multichannel images) |
| `checkpoint_path` | str | `''` |  | Path to CAREamics model: checkpoint (.ckpt), BMZ archive (.zip), or model identifier (e.g., 'careamics/N2V_SEM_demo'). Leave empty to see help. |
| `tile_size` | str | `'128,128,32'` |  | Tile size as 'X,Y,Z' (e.g., '128,128,32' for 3D or '128,128' for 2D) |
| `tile_overlap` | str | `'48,48,8'` |  | Tile overlap as 'X,Y,Z' (e.g., '48,48,8' for 3D or '48,48' for 2D) |
| `batch_size` | int | `1` | 1 to 16 | Batch size for prediction (default: 1, from Flywing tutorial) |
| `use_tta` | bool | `False` |  | Use test-time augmentation (default: False, from Flywing tutorial) |
| `force_dedicated_env` | bool | `False` |  | Force using dedicated environment even if CAREamics is available |

---

### Cellpose-SAM Segmentation

Automatic instance segmentation using Cellpose 4 (Cellpose-SAM) with improved generalization. For multichannel images, select which channel to segment.

**Output suffix:** `_labels`  
**Source:** [`cellpose_segmentation.py`](../src/napari_tmidas/processing_functions/cellpose_segmentation.py), `cellpose_segmentation()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to segment (automatically detected from multichannel images) |
| `timepoint_start` | int | `0` | 0 to 100000 | Start timepoint index (0-based, inclusive). Only used when T is present. |
| `timepoint_end` | int | `-1` | -1 to 100000 | End timepoint index (0-based, inclusive). Use -1 for the last timepoint. |
| `timepoint_step` | int | `1` | 1 to 100 | Take every Nth timepoint (1 = all, 2 = every other, etc.). |
| `model_type` | str | `'cpsam_v2'` | 'cpsam_v2', 'cpsam', 'cpdino', 'cpdino-vitb' | Cellpose foundation model to use. cpsam_v2 is the recommended default. cpdino variants require dinov3 in the Cellpose environment. |
| `diameter` | float | `0.0` | 0.0 to 200.0 | Optional. Only required if your ROI diameter is outside the range 7.5–120. Set to 0 to leave unset (recommended for most users). Cellpose-SAM is trained for diameters in this range. |
| `flow_threshold` | float | `0.4` | 0.1 to 0.9 | Flow threshold (cell detection sensitivity) |
| `cellprob_threshold` | float | `0.0` | -6.0 to 6.0 | Cell probability threshold (increase to reduce splits) |
| `anisotropy` | float | `1.0` | 0.1 to 100.0 | Optional rescaling factor (3D; Z step[um] / X pixel res [um]). Highly anisotropic datasets may require values >10. |
| `flow3D_smooth` | int | `0` | 0 to 10 | Smooth flow with gaussian filter (stdev) |
| `tile_norm_blocksize` | int | `128` | 32 to 512 | Block size for tile normalization (Cellpose 4 parameter) |
| `batch_size` | int | `32` | 1 to 128 | Batch size for processing multiple images/slices at once |
| `use_distributed_segmentation` | bool | `False` |  | Use distributed blockwise segmentation (cellpose.contrib.distributed_segmentation) for large zarr volumes (for example ZYX, TZYX, TCZYX). Reduces peak memory use during inference. Non-zarr inputs are auto-converted to temporary zarr when possible. |
| `distributed_blocksize_yx` | int | `256` | 64 to 1024 | YX block edge length (voxels) for distributed segmentation. The Z block size is set automatically to the full Z extent of each slab, so the block grid is always 1 layer deep in Z. Only used when use_distributed_segmentation=True. |
| `distributed_n_workers` | int | `1` | 1 to 16 | Number of distributed workers for Cellpose block processing. Each worker can use one GPU, depending on your CUDA visibility and Dask worker-to-device assignment. Increase for multi-GPU workstations. |
| `use_convpaint_auto_mask` | bool | `False` |  | Use ConvPaint model to generate a foreground mask before distributed Cellpose. Blocks outside mask are skipped. |
| `convpaint_model_path` | str | `''` |  | Path to ConvPaint .pkl model used for auto-mask generation (required when use_convpaint_auto_mask=True). |
| `convpaint_image_downsample` | int | `4` | 1 to 16 | Downsampling for ConvPaint auto-mask inference (higher is faster, lower keeps detail). |
| `convpaint_background_label` | int | `1` | 0 to 255 | ConvPaint label id treated as background for foreground-mask conversion. |
| `convpaint_mask_dilation` | int | `2` | 0 to 20 | Binary dilation iterations applied to ConvPaint foreground mask to avoid false negatives. |
| `convpaint_min_object_fraction_of_median` | float | `0.25` | 0.0 to 2.0 | Remove ConvPaint foreground components smaller than this fraction of the slab median component size (0 disables). Helps suppress tiny speckles that would otherwise activate full distributed blocks. |
| `clip_final_labels_to_convpaint_mask` | bool | `True` |  | After Cellpose finishes, zero labels outside the fine ConvPaint mask. Keeps the final result from inheriting block-level gating artifacts. |
| `convpaint_use_cpu` | bool | `False` |  | Run ConvPaint mask generation on CPU. |
| `convpaint_force_dedicated_env` | bool | `False` |  | Force ConvPaint mask generation in dedicated environment. |
| `convpaint_z_batch_size` | int | `0` | 0 to 200 | Z-batching for ConvPaint auto-mask generation (0 disables batching). |
| `auto_load_saved_interleaved_settings` | bool | `True` |  | When restarting interleaved distributed+ConvPaint runs, automatically reuse the most recent cached run settings for the same source and channel. |
| `skip_overwrite_existing_valid_output` | bool | `True` |  | Skip writing final output when an existing TIFF already appears valid and matches expected shape/dtype. |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### CLAHE (Adaptive Histogram Equalization)

Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) to enhance local contrast, especially useful for dark images with weak bright features. For multichannel images, select which channel(s) to process.

**Output suffix:** `_clahe`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `equalize_histogram()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `clip_limit` | float | `0.01` |  | Clipping limit for contrast (0.01 = 1%). Higher values give more contrast but may amplify noise. Range: 0.001-0.1 |
| `kernel_size` | int | `0` |  | Size of the local region (0 = auto-calculate based on image size). For small features use smaller values (e.g., 32), for large features use larger values (e.g., 128) |
| `max_workers` | int | `1` | 1 to 16 | Maximum number of parallel workers for in-memory inputs (default: 1). Higher values use more memory but are faster. Range: 1-16. Ignored for Zarr and large TIFF inputs, which stream one block at a time to bound the ~28x float64 inflation of adaptive equalization. |
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

#### How it works

For large multi-dimensional datasets (TZYX), processing is parallelized across
the first dimension to utilize multiple CPU cores effectively. The max_workers
parameter controls memory usage vs speed tradeoff.

For Dask arrays from Zarr files, uses map_blocks for efficient chunk-wise processing
without loading the entire array into memory.

---

### Compress with Zstandard

Compress the processed image file using Zstandard (requires pzstd to be installed)

**Output suffix:** `_compressed`  
**Source:** [`file_compression.py`](../src/napari_tmidas/processing_functions/file_compression.py), `compress_with_zstandard()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `remove_source` | bool | `False` |  | Remove the source file after compression |
| `compression_level` | int | `3` | 1 to 22 | Compression level (1-22, higher = better compression but slower) |

---

### Convert to 8-bit (uint8)

Convert image data to 8-bit (uint8) format with proper scaling. For multichannel images, select which channel(s) to process.

**Output suffix:** `_uint8`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `convert_to_uint8()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

---

### Convpaint Prediction

Semantic segmentation using pretrained convpaint model. Supports YX (2D), ZYX (3D), TYX (2D+time), and TZYX (3D+time). For multichannel images, select which channel to segment.

**Output suffix:** `_convpaint_labels`  
**Source:** [`convpaint_prediction.py`](../src/napari_tmidas/processing_functions/convpaint_prediction.py), `convpaint_predict()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to segment (automatically detected from multichannel images) |
| `model_path` | str | `''` |  | Path to pretrained convpaint model (.pkl file). Leave empty to see help. |
| `image_downsample` | int | `2` | 1 to 8 | Downsampling factor for processing (1=no downsampling, 2=2x, etc.). Output is automatically upsampled. |
| `output_type` | str | `'semantic'` | 'semantic', 'instance' | Output type: 'semantic' (classes only) or 'instance' (each connected component labeled separately) |
| `background_label` | int | `1` | 0 to 255 | Label ID representing background class (will be set to 0 in output) |
| `use_cpu` | bool | `False` |  | Force CPU execution even if GPU is available (useful for GPU compatibility issues) |
| `force_dedicated_env` | bool | `False` |  | Force using dedicated environment even if napari-convpaint is available |
| `z_batch_size` | int | `0` | 0 to 200 | Enable Z-batching to reduce memory (0=disabled, processes all Z-planes at once). Set to 10-20 for large datasets if running out of memory. Lower values = less memory but slower. |
| `n_workers` | int | `1` | 1 to 16 | Number of timepoints segmented concurrently. Workers are pinned round-robin to the visible CUDA devices, so on a 2-GPU workstation n_workers=2 puts one timepoint on each GPU. Only used for time-series data. Raising this above the GPU count makes workers share a device and can exhaust GPU memory. |

---

### Extract Regionprops to CSV

Extract region properties from label images to single CSV. Set label_suffix (e.g., '_otsu_semantic.tif') to filter only label files and pair with intensity images. All results saved to one CSV per folder.

**Output suffix:** `_regionprops`  
**Source:** [`regionprops_analysis.py`](../src/napari_tmidas/processing_functions/regionprops_analysis.py), `extract_regionprops_folder()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `max_spatial_dims` | int | `2` | 2 to 3 | Spatial dimensions: 2=2D slices (YX), 3=3D volumes (ZYX) |
| `overwrite_existing` | bool | `False` |  | Overwrite existing CSV file if it exists |
| `label_suffix` | str | `''` |  | Label suffix to remove for finding intensity image (e.g., '_otsu_semantic.tif'). Only files with this suffix are processed. Removes suffix to find intensity image. Leave empty to skip intensity. |
| `size` | bool | `True` |  | Size (pixel count) |
| `centroid` | bool | `True` |  | Centroid Y,X coords |
| `bbox` | bool | `True` |  | Bounding box coords |
| `perimeter` | bool | `False` |  | Perimeter (2D) |
| `eccentricity` | bool | `False` |  | Eccentricity (2D) |
| `extent` | bool | `False` |  | Extent (area/bbox ratio) |
| `solidity` | bool | `False` |  | Solidity (2D, SLOW) |
| `major_axis` | bool | `False` |  | Major axis (2D) |
| `minor_axis` | bool | `False` |  | Minor axis (2D) |
| `orientation` | bool | `False` |  | Orientation angle (2D) |
| `mean_intensity` | bool | `True` |  | Mean intensity |
| `median_intensity` | bool | `True` |  | Median intensity |
| `std_intensity` | bool | `True` |  | Std intensity |
| `max_intensity` | bool | `False` |  | Max intensity |
| `min_intensity` | bool | `False` |  | Min intensity |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Filter Label by ID

Keep only the specified label ID, set all other labels to background (0)

**Output suffix:** `_filtered`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `filter_label_by_id()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `label_id` | int | `1` | >= 1 | Label ID to keep (all others become background) |

#### How it works

Pixels/voxels whose value is ``label_id`` keep it; everything else
becomes 0. The data type and shape stay the same. Each pixel is checked
on its own, so the dimension order doesn't matter, and in a time series
the label is kept in every timepoint: with tracked labels, whose ID stays
the same over time, this extracts one track.

If no pixel has the ID, the output is empty (all 0) and is still saved.
Hover over an object in napari to see its ID.

---

### Filter Labels by Intensity (K-medoids)

Filter out labels with low intensity using k-medoids clustering. Streams the stack plane by plane, so memory stays flat regardless of size. Finds the matching intensity image (.tif or .zarr) in the same folder. Choose 2 clusters for simple low/high separation, or 3 clusters when you have distinct noise/signal/strong-signal populations.

**Output suffix:** `_intensity_filtered`  
**Source:** [`intensity_label_filter.py`](../src/napari_tmidas/processing_functions/intensity_label_filter.py), `filter_labels_by_intensity()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `n_clusters` | int | `2` |  | Number of clusters (2 or 3). Use 2 for simple low/high separation, 3 for noise/diffuse/strong separation. |
| `label_suffix` | str | `'auto'` |  | Suffix that turns the label filename into the intensity filename, e.g. '_hoct_tracked'. 'auto' tries known conventions. Fails loudly if no intensity image is found. |
| `intensity_channel` | int | `0` | 0 to 100 | Channel to measure when the intensity image has a channel axis the label image does not. |
| `save_stats` | bool | `True` |  | Save clustering statistics to CSV file |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Gamma Correction

Apply gamma correction to the image (>1: enhance bright regions, <1: enhance dark regions). For multichannel images, select which channel(s) to process.

**Output suffix:** `_gamma`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `gamma_correction()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `gamma` | float | `1.0` | 0.1 to 10.0 | Gamma correction factor |
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

---

### Gaussian Blur

Apply Gaussian blur to the image. Supports dimension_order hint (TYX, ZYX, etc.) to process frame-by-frame or apply 3D blur. For multichannel images, select which channel(s) to process.

**Output suffix:** `_blurred`  
**Source:** [`scipy_filters.py`](../src/napari_tmidas/processing_functions/scipy_filters.py), `gaussian_blur()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `sigma` | float | `1.0` | 0.1 to 10.0 | Standard deviation for Gaussian kernel |
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Grid View: Intensity + Labels Overlay

Create grid view of intensity images with optional colored label overlay for selected files

**Output suffix:** `_grid_overlay.tif`  
**Source:** [`grid_view_overlay.py`](../src/napari_tmidas/processing_functions/grid_view_overlay.py), `create_grid_overlay()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `label_suffix` | str | `'_labels.tif'` |  | Example: _labels.tif. Leave empty for intensity-only grid. |

#### How it works

- Intensity is shown in grayscale
- When labels are used: each label gets a unique color with 60% opacity
- Images are automatically normalized for display
- Grid columns are automatically determined based on number of images
- Only processes files selected by user's suffix filter in batch processing

---

### Intersect Label Images

Compute the voxel-wise intersection of paired label images identified by suffix

**Output suffix:** `_intersected`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `intersect_label_images()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `primary_suffix` | str | `'_a.tif'` |  | Suffix (including extension) of the primary label image |
| `secondary_suffix` | str | `'_b.tif'` |  | Suffix (including extension) of the paired label image |

#### How it works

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

---

### Invert Binary Labels

Invert a binary label image (non-zero becomes 0, zero becomes 255)

**Output suffix:** `_inverted`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `invert_binary_labels()`

No parameters.

#### How it works

Background (0) becomes 255 and every non-zero pixel/voxel becomes 0,
whatever its value. The output is 8-bit, with the input's shape. Each
pixel is converted on its own, so the dimension order doesn't matter.

On a label image this gives the space between the objects as one mask.
The label IDs are lost: inverting twice gives the mask that **Labels to
Binary** makes, not the original labels.

---

### Invert Image

Invert pixel values in the image using scikit-image's invert function. For multichannel images, select which channel(s) to process.

**Output suffix:** `_inverted`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `invert_image()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

---

### Keep Slice Range by Area

Zero out label content outside the min/max area slice range (preserves image shape for alignment)

**Output suffix:** `_area_range`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `keep_slice_range_by_area()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `axis` | int | `0` |  | Axis index representing the slice dimension (negative values count from the end) |

#### How it works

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

---

### Label-Based Cropping

Crop images using user-drawn labels. Optional expansion across Z and/or time.

**Output suffix:** `_cropped`  
**Source:** [`label_based_cropping.py`](../src/napari_tmidas/processing_functions/label_based_cropping.py), `label_based_cropping()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `label_image_path` | str | `''` |  | Path to the label image file. If empty, auto-detects based on intensity image name. |
| `expand_z` | bool | `False` |  | If True, expand 2D labels across Z for 3D/4D images and per-frame labels across Z. |
| `expand_time` | bool | `False` |  | If True, expand a single 2D label across all time frames (T) for 4D images. |
| `output_format` | str | `'same'` |  | Output format: 'same' (keep original), 'tif' (save as TIFF), or 'npy' (save as NumPy) |

---

### Labels to Binary

Convert a label image to a binary mask (255 for non-zero, 0 otherwise)

**Output suffix:** `_binary`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `labels_to_binary()`

No parameters.

#### How it works

Every pixel/voxel with a non-zero label becomes 255 and background (0)
stays 0. The output is 8-bit, with the input's shape. Each pixel is
converted on its own, so the dimension order doesn't matter.

All labels become one foreground, so objects that touch can no longer be
told apart. **Binary to Labels** numbers the connected regions again.

---

### Manual Thresholding (8-bit)

Threshold image using a fixed threshold to obtain a binary image. For multichannel images, select which channel(s) to process.

**Output suffix:** `_thresh`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `simple_thresholding()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `threshold` | int | `128` | 0 to 255 | Threshold value |
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

---

### Max Z Projection

Maximum intensity projection along the z-axis. For multichannel images, select which channel(s) to process.

**Output suffix:** `_max_z`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `max_z_projection()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

---

### Max Z Projection (TZYX)

Maximum intensity projection along the Z-axis for TZYX data. For multichannel images, select which channel(s) to process.

**Output suffix:** `_maxZ_tzyx`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `max_z_projection_tzyx()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

---

### Median Filter

Apply median filter for noise reduction. Supports dimension_order hint (TYX, ZYX, etc.) to process frame-by-frame or apply 3D filter. For multichannel images, select which channel(s) to process.

**Output suffix:** `_median`  
**Source:** [`scipy_filters.py`](../src/napari_tmidas/processing_functions/scipy_filters.py), `median_filter()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `size` | int | `3` | 3 to 15 | Size of the median filter window |
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Merge Color Channels

Merges separate channel images from a folder into a single multi-channel image

**Output suffix:** `_merged_colors`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `merge_channels()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel_substring` | str | `'_channel_'` |  | Substring before channel number |

---

### Merge Small Labels to Neighbors

Merge fragmented labels smaller than a size threshold into the touching neighbor they share the longest border with. Fragments touching only each other are merged and kept if together they reach the threshold; otherwise they are removed.

**Output suffix:** `_merged`  
**Source:** [`merge_small_labels.py`](../src/napari_tmidas/processing_functions/merge_small_labels.py), `merge_small_labels()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `min_size` | int | `100` | 1 to 10000000 | Labels with fewer voxels than this are merged into the touching neighbor they share the longest border with. |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

#### How it works

Each 2D image or 3D volume is processed on its own:

1. **Count.** Count the pixels/voxels of every label. Labels with fewer
   than ``min_size`` are *small*.
2. **Find neighbors.** For each small label, collect the labels it
   touches, including diagonally (8-connectivity in 2D, 26-connectivity
   in 3D). Background is not a neighbor.
3. **Merge or remove.** A small label that touches nothing is removed
   (set to 0). Otherwise it takes the ID of the neighbor it shares the
   **longest border** with, not the biggest neighbor. Neighbors at or
   above ``min_size`` always win over small ones, so a fragment joins a
   real object whenever it touches one.
4. **Repeat** until no small labels are left.

Small labels that touch only each other are merged into one label,
which is kept if together they reach ``min_size`` and removed
otherwise. Labels at or above ``min_size`` keep their ID and pixels, and
two of them are never merged. IDs are not renumbered.

Set ``min_size`` below the size of your smallest real object and above
the size of typical fragments. A 3D file is read as one volume unless
the dimension order is ``TYX``; nothing is merged across time.

Details and examples:
https://github.com/MercaderLabAnatomy/napari-tmidas/blob/main/docs/merge_small_labels.md

---

### Merge Timepoints

Merge folder timepoints into time series. Processes each folder ONCE (skips redundant calls). Set thread count to 1!

**Output suffix:** `_merge_timeseries`  
**Source:** [`timepoint_merger.py`](../src/napari_tmidas/processing_functions/timepoint_merger.py), `merge_timepoint_folder_advanced()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `subsample_factor` | int | `1` | 1 to 10 | Take every Nth timepoint (1 = all timepoints, 2 = every other, etc.) |
| `max_timepoints` | int | `0` | 0 to 10000 | Maximum number of timepoints to include (0 = no limit) |
| `start_timepoint` | int | `0` | 0 to 1000 | Starting timepoint index (0-based) |
| `memory_efficient` | bool | `False` |  | No longer needed: every merge streams to disk one timepoint at a time. Kept so saved workflows still load. |
| `overwrite_existing` | bool | `False` |  | Overwrite existing merged file if it exists |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Mirror Labels

Mirror labels at their largest slice area along an axis, keeping original image shape

**Output suffix:** `_mirrored`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `mirror_labels()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `axis` | int | `0` |  | Axis along which to mirror the labels |

#### How it works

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

---

### Otsu Thresholding (instance)

Threshold image using Otsu's method to obtain a multi-label image. Supports dimension_order hint (TYX, ZYX, etc.) to process frame-by-frame or slice-by-slice. For multichannel images, select which channel to process.

**Output suffix:** `_otsu_labels`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `otsu_thresholding_instance()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Otsu Thresholding (semantic)

Threshold image using Otsu's method to obtain a binary image. Supports dimension_order hint (TYX, ZYX, etc.) to process frame-by-frame or slice-by-slice. For multichannel images, select which channel(s) to process.

**Output suffix:** `_otsu_semantic`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `otsu_thresholding()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Percentile Threshold (Keep Brightest)

Keep only pixels above a brightness percentile, zero out the rest. For multichannel images, select which channel(s) to process.

**Output suffix:** `_percentile`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `percentile_threshold()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `percentile` | float | `90.0` | 0.0 to 100.0 | Keep pixels brighter than this percentile (0-100) |
| `output_type` | str | `'original'` | 'original', 'binary' | Output original values or binary mask |
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

---

### Regionprops Summary Statistics

Calculate summary statistics (count, sum, mean, median, std) of regionprops per file. Groups labels by file and optional dimensions (T/C/Z). Results saved to single CSV per folder.

**Output suffix:** `_regionprops_summary`  
**Source:** [`regionprops_analysis.py`](../src/napari_tmidas/processing_functions/regionprops_analysis.py), `extract_regionprops_summary_folder()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `max_spatial_dims` | int | `2` | 2 to 3 | Spatial dimensions: 2=2D slices (YX), 3=3D volumes (ZYX) |
| `overwrite_existing` | bool | `False` |  | Overwrite existing CSV file if it exists |
| `label_suffix` | str | `''` |  | Label suffix to remove for finding intensity image (e.g., '_otsu_semantic.tif'). Only files with this suffix are processed. Leave empty to skip intensity. |
| `group_by_dimensions` | bool | `False` |  | Group by T/C/Z dimensions (if present) in addition to filename |
| `size` | bool | `True` |  | Include size (area) statistics |
| `mean_intensity` | bool | `True` |  | Include mean intensity statistics |
| `median_intensity` | bool | `True` |  | Include median intensity statistics |
| `std_intensity` | bool | `True` |  | Include std intensity statistics |
| `max_intensity` | bool | `False` |  | Include max intensity statistics |
| `min_intensity` | bool | `False` |  | Include min intensity statistics |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Remove Small Labels

Remove small labels from label images. Streams TIFF/Zarr stacks plane by plane, so memory stays flat regardless of stack size.

**Output suffix:** `_rm_small`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `remove_small_objects()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `min_size` | int | `100` | 1 to 100000 | Labels with this many pixels/voxels or fewer are removed |

#### How it works

1. **Count.** Count the pixels/voxels of every label ID: in a 2D
   image, in a whole 3D volume, and in 4D or 5D data in each 3D
   volume (each timepoint/channel) separately.
2. **Remove.** Labels with ``min_size`` pixels/voxels **or fewer**
   are set to 0: with ``min_size = 100``, a label of exactly 100
   voxels is removed. All other labels keep their ID and pixels, and
   IDs are not renumbered.

Things to check:

- **Sizes are per label ID, not per connected region.** Two separate
  pieces with the same ID count together. A binary mask (0/255) is a
  single label, so it is either kept whole or removed whole; run
  **Binary to Labels** first to size each object.
- **No dimension order.** A 3D file is always counted as one volume.
  For a 2D time series (TYX), a label is counted over all frames
  together: a tracked object whose ID is the same in every frame is
  kept if its total size over time exceeds ``min_size``.
- **Merge Small Labels to Neighbors** merges small labels into the
  object they touch instead of removing them, and counts a label as
  small only below ``min_size``, not at it.

---

### Resize Image by YX Scale (skimage)

Resize intensity images by a YX scale factor for faster downstream processing while preserving T/Z axes. For multichannel images, select which channel(s) to process.

**Output suffix:** `_yx_resized`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `resize_image_fixed_yx()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `scale_factor` | float | `0.5` | 0.0001 to 100.0 | YX scale factor. For example, 0.5 resizes both Y and X to half size. |
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Resize Labels (Nearest, SciPy)

Scale a label mask or label image about the image centre by a factor, with nearest-neighbor interpolation so label values are preserved. The image keeps its size.

**Output suffix:** `_scaled`  
**Source:** [`scipy_filters.py`](../src/napari_tmidas/processing_functions/scipy_filters.py), `resize_labels()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `scale_factor` | float | `1.0` | 0.01 to 10.0 | Factor by which to resize the label image (e.g., 0.8 for 80% size, 1.2 for 120% size). 1.0 means no resizing. |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

#### How it works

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

---

### Resize Zarr by YX Scale (OME-Zarr native)

Resize a zarr file using OME-Zarr native I/O. Reads the source zarr lazily via dask, resizes each YX plane with skimage (chunk-by-chunk), and writes a new OME-Zarr with preserved axes metadata and the source pyramid depth using a YX scale factor. Falls back to the skimage path for TIFF inputs.

**Output suffix:** `_yx_resized`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `resize_zarr_native()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `scale_factor` | float | `0.5` | 0.0001 to 100.0 | YX scale factor. For example, 0.5 resizes both Y and X to half size. |
| `channel` | str | `'all'` |  | Select which channel to process. |

---

### RGB to Labels

Convert RGB images to label images using a color map

**Output suffix:** `_labels`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `rgb_to_labels()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `blue_label` | int | `1` | 0 to 255 | Label value for blue objects |
| `green_label` | int | `2` | 0 to 255 | Label value for green objects |
| `red_label` | int | `3` | 0 to 255 | Label value for red objects |

#### How it works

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

---

### Rolling Ball Background Subtraction

Remove uneven background using rolling ball algorithm (like ImageJ). For multichannel images, select which channel(s) to process.

**Output suffix:** `_rollingball`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `rolling_ball_background()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `radius` | int | `50` | 5 to 200 | Radius of rolling ball (larger = remove broader background) |
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

---

### Semantic to Instance Segmentation

Convert semantic segmentation masks to instance segmentation labels using connected components. Supports dimension_order hint (TYX, ZYX, etc.) to process frame-by-frame or slice-by-slice. For multichannel images, select which channel to process.

**Output suffix:** `_instance`  
**Source:** [`skimage_filters.py`](../src/napari_tmidas/processing_functions/skimage_filters.py), `semantic_to_instance()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to process (automatically detected from multichannel images) |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

#### How it works

1. **Separate the classes.** Each non-zero value of the mask is a
   class (with a binary mask, there is one class).
2. **Find the objects.** Within each class, every connected region
   becomes one object. Pixels touching only at a corner are
   connected (8-connectivity in 2D, 26-connectivity in 3D). Regions
   of different classes stay separate even where they touch.
3. **Number them.** The objects of the lowest class value get IDs 1
   to *n*, the next class continues at *n + 1*, and so on, so every
   ID is unique. The output is a 32-bit label image; it doesn't
   record which class an object came from.

**Dimensions:** Z is kept together with Y and X, so an object that
spans several Z slices gets one ID. Each timepoint and channel is
labeled separately, and IDs restart at 1 in each: the same ID in two
timepoints is not the same object. For 3D and larger images, set the
dimension order (``Auto`` gives an error), because ``ZYX`` and
``TYX`` give different results.

This finds the same objects as **Binary to Labels**; only the
numbering order differs.

---

### Split Color Channels

Splits the color channels of the image

**Output suffix:** `_split`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `split_channels()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `num_channels` | int | `3` | 2 to 4 | Number of color channels in the image |
| `time_steps` | int | `0` | 0 to 1000 | Number of time steps - leave at 0 if: (1) not a time series, (2) using sort_by_timepoints, or (3) timepoints vary per image |
| `output_format` | str | `'python'` | 'python', 'fiji' | Output dimension order: python (standard) or fiji (ImageJ/Fiji compatible) |
| `sort_by_timepoints` | bool | `False` |  | Auto-organize images by timepoint count into T1/, T10/, etc. subfolders (leave time_steps at 0 when using this) |

---

### Split TZYX into ZYX TIFs

Splits a 4D TZYX image stack into separate 3D ZYX TIFs for each time point using parallel processing

**Output suffix:** `_split`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `split_tzyx_stack()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `output_name_format` | str | `'{basename}_t{timepoint:03d}'` |  | Format for output filenames. Use {basename} and {timepoint} as placeholders |
| `preserve_scale` | bool | `True` |  | Preserve scale/resolution metadata when saving |
| `use_compression` | bool | `True` |  | Apply zlib compression to output files |
| `num_workers` | int | `1` | 1 to 16 | Number of worker processes for parallel processing |

---

### Spotiflow Spot Detection

Detect spots in fluorescence microscopy images using Spotiflow and return as label masks. For multichannel images, select which channel to detect spots in.

**Output suffix:** `_spot_labels`  
**Source:** [`spotiflow_detection.py`](../src/napari_tmidas/processing_functions/spotiflow_detection.py), `spotiflow_detect_spots()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel to detect spots in (automatically detected from multichannel images) |
| `pretrained_model` | str | `'general'` | 'general', 'hybiss', 'synth_complex', 'synth_3d', 'smfish_3d' | Pretrained model to use (general, hybiss, synth_complex, synth_3d, smfish_3d) |
| `model_path` | str | `''` |  | Path to custom trained model folder (leave empty to use pretrained model) |
| `subpixel` | bool | `True` |  | Enable subpixel localization for more accurate spot coordinates |
| `peak_mode` | str | `'fast'` | 'fast', 'skimage' | Peak detection mode |
| `normalizer` | str | `'percentile'` | 'percentile', 'minmax' | Image normalization method |
| `normalizer_low` | float | `1.0` | 0.0 to 50.0 | Lower percentile for normalization |
| `normalizer_high` | float | `99.8` | 50.0 to 100.0 | Upper percentile for normalization |
| `prob_thresh` | float | `None` | 0.0 to 1.0 | Probability threshold (leave empty or 0.0 for automatic) |
| `n_tiles` | str | `'auto'` |  | Number of tiles for prediction (e.g., '(2,2)' or 'auto') |
| `exclude_border` | bool | `True` |  | Exclude spots near image borders |
| `scale` | str | `'auto'` |  | Scaling factor (e.g., '(1,1)' or 'auto') |
| `min_distance` | int | `2` | 1 to 10 | Minimum distance between detected spots |
| `spot_radius` | int | `3` | 1 to 20 | Radius of spots in the label mask (in pixels, used for fallback method) |
| `axes` | str | `'auto'` |  | Axes order (e.g., 'ZYX', 'YX', or 'auto' for automatic detection) |
| `output_csv` | bool | `True` |  | Save spot coordinates as CSV file alongside the mask |
| `force_dedicated_env` | bool | `False` |  | Force using dedicated environment even if Spotiflow is available |
| `force_cpu` | bool | `False` |  | Force CPU execution (disable GPU) to avoid CUDA compatibility issues |

---

### Subdivide Labels into 3 Layers

Subdivide each labeled object into 3 concentric layers and return a single label image where each layer receives a unique ID offset.

**Output suffix:** `_layers`  
**Source:** [`scipy_filters.py`](../src/napari_tmidas/processing_functions/scipy_filters.py), `subdivide_labels_3layers()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `is_half_body` | bool | `False` |  | Enable this if the object is cut in half (e.g., half-spheroid). This will create layers as if it were a full body, so the cut surface shows inner/middle/outer layers. |
| `cut_axis` | int | `0` | 0 to 2 | For half-bodies: which axis the object is cut along (0=Z, 1=Y, 2=X). The end of each object with the larger area is taken as the cut surface. |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

#### How it works

Each object is layered on its own:

1. **Shrink.** Shrink the object to 67% and to 33% of its size,
   about its own centre (its centroid).
2. **Layer.** Voxels inside the 33% copy are the core, voxels inside
   the 67% copy but not the core are the middle layer, and the rest
   of the object is the outer layer. Only the object's own voxels
   are layered, so the layers always lie inside it, and objects that
   touch don't affect each other.
3. **Number.** Object *n* becomes *n* (core), *n + max* (middle)
   and *n + 2 max* (outer), where *max* is the largest label ID in
   the whole file. With *max* = 10, object 3 becomes 3, 13 and 23.
   Because *max* is taken from the whole file, a tracked object gets
   the same layer IDs in every timepoint. The data type is widened if
   *3 max* doesn't fit.

For a round object, the layer boundaries lie at 1/3 and 2/3 of its
radius, giving three layers of about equal thickness. For an
elongated object, the layers are thicker along its long axis. If the
object is not convex (e.g. C-shaped), its centre can lie outside it,
and the core and middle layer can then be small or missing.

**Half bodies** (``is_half_body``): for an object cut in half, such
as a half-spheroid imaged up to its cut surface. Along ``cut_axis``
(0 = Z, 1 = Y, 2 = X of a ZYX volume), the end of the object with
the larger area is taken to be the cut surface, separately for each
object. The object is shrunk about the centre of the cut surface
instead of its centroid, as if it were the complete body, so the cut
surface shows all three layers.

**Dimensions:** each 2D image or 3D volume (every timepoint and
channel) is layered separately. For 3D and larger images, set the
dimension order (``Auto`` gives an error).

---

### Track Cells with HOCT

Track cells across time using HOCT (Higher-Order Cell Tracking Transformer, github.com/royerlab/hoct), a transformer-based tracker. Expects TYX or TZYX label images with a matching raw image of the same shape (or a multichannel raw image, with optional channel selection). Supports TIFF and zarr inputs.

**Output suffix:** `_hoct_tracked`  
**Source:** [`hoct_tracking.py`](../src/napari_tmidas/processing_functions/hoct_tracking.py), `hoct_tracking()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `''` |  | Optional raw-image channel index for multichannel input. Leave empty to use the default first channel. |
| `model` | str | `''` |  | Checkpoint path or registered HOCT model name. Leave empty to auto-download the default pretrained model. |
| `device` | str | `'cuda'` | 'cuda', 'cpu', 'mps' | Compute device for inference. HOCT falls back to CPU automatically if the requested device is unavailable. |
| `window` | int | `5` | 1 to 50 | Temporal window size for the frame dataset (HOCT --window). |
| `max_distance` | float | `300.0` | 1.0 to 5000.0 | Maximum distance for candidate tracking edges (HOCT --max-distance): in µm when a voxel size is known (from 'scale' or the raw image), otherwise in pixels. |
| `neighbors` | int | `5` | 1 to 50 | Maximum number of candidate neighbors per node (HOCT --neighbors). |
| `max_dt` | int | `3` | 1 to 20 | Maximum temporal gap in frames for candidate edges, allowing bridging of missed detections (HOCT --max-dt). |
| `allow_divisions` | bool | `True` |  | Let one cell continue as two. Untick for cells that do not divide during the movie: a second cell nearby is then never taken for a daughter cell. |
| `tile` | str | `'auto'` | 'auto', 'on', 'off' | Tiled inference mode for large volumes. 'auto' enables tiling when the candidate graph is dense enough to risk GPU OOM. |
| `scale` | str | `''` |  | Voxel size in µm as space-separated '1 y x' or '1 z y x' (e.g. '1 3.84 1.3 1.3'); the first value is time and is always 1. Leave empty to read the voxel size from the raw image's metadata; type 'pixels' to track in pixel and frame units. |
| `gurobi_license` | str | `''` |  | Path to a Gurobi license file (.lic) for HOCT's ILP solver. Leave empty to auto-detect ~/gurobi.lic; only needed to override the bundled size-limited pip license. |
| `gpus` | str | `''` |  | Comma-separated GPU ids to use (e.g. '0' or '0,1'). Leave empty to auto-detect and use all available GPUs. Set to 'cpu' or 'none' to disable GPU pinning. Each pinned GPU runs its own subprocess, so this also bounds how many movies are held in RAM at once (see 'stage_inputs', which is what keeps that per-movie cost small). |
| `workers_per_gpu` | int | `1` | 1 to 8 | Number of concurrent HOCT jobs to run per GPU. Increase if a single card has enough VRAM to run more than one tracking job at once (multi-GPU workstations benefit most). Only used when device='cuda'. |
| `stage_inputs` | str | `'auto'` | 'auto', 'on', 'off' | Stage large TIFF inputs into temporary Zarr stores so HOCT reads them one timepoint at a time instead of loading the whole movie into RAM (a 4D label TIFF can be tens of GB). 'auto' stages inputs above 1 GB, 'off' restores the old load-everything behaviour. |
| `label_pattern` | str | `'_labels.tif'` |  | Filename ending that marks the label images. The matching raw image is found in the same folder by removing it, e.g. cell_labels.tif -> cell.tif (or .tiff/.zarr). |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Track Cells with Trackastra

Track cells across time using TrackAstra deep learning (expects TYX or TZYX label images). Supports TIFF and zarr inputs with optional channel selection for multichannel images.

**Output suffix:** `_tracked`  
**Source:** [`trackastra_tracking.py`](../src/napari_tmidas/processing_functions/trackastra_tracking.py), `trackastra_tracking()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `model` | str | `'ctc'` |  | general_2d (nuclei/cells/particles) or ctc (Cell Tracking Challenge; 2D/3D) |
| `mode` | str | `'greedy'` |  | greedy (fast), ilp (accurate with divisions), greedy_nodiv |
| `channel` | str | `''` |  | Optional raw-image channel index for multichannel input. Leave empty to use the default first channel. |
| `batch_size` | str | `'Auto'` |  | GPU prediction batch size. 'Auto' uses the model default (4 on CUDA); lower it (e.g. 1) if you hit CUDA out-of-memory. On OOM the run auto-shrinks the batch and finally falls back to CPU. |
| `gurobi_license` | str | `''` |  | Path to a Gurobi license file (.lic) for the 'ilp' mode solver. Leave empty to auto-detect ~/gurobi.lic; only needed to override the bundled size-limited pip license. Ignored by 'greedy' modes. |
| `gpus` | str | `''` |  | Comma-separated GPU ids to use (e.g. '0' or '0,1'). Leave empty to auto-detect and use all available GPUs. Set to 'cpu' or 'none' to disable GPU pinning. Each pinned GPU runs its own subprocess that loads the full raw+segmentation arrays into RAM, so restrict this on large datasets to limit memory use, not just VRAM. |
| `workers_per_gpu` | int | `1` | 1 to 8 | Number of concurrent Trackastra jobs to run per GPU. Increase if a single card has enough VRAM to run more than one tracking job at once (multi-GPU workstations benefit most). |
| `label_pattern` | str | `'_labels.tif'` |  | Filename ending that marks the label images. The matching raw image is found in the same folder by removing it, e.g. cell_labels.tif -> cell.tif (or .tiff/.zarr). |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### Track Cells with Ultrack (Segmentation Ensemble)

Track cells using ultrack with segmentation ensemble (sets of label images from different segmentation methods). Important: Use one of the label suffixes when loading files (e.g., load only '*_cp_labels.tif' files) to avoid redundant processing. The function will automatically find other ensemble members based on the provided suffixes.

**Output suffix:** `_ultrack`  
**Source:** [`ultrack_tracking.py`](../src/napari_tmidas/processing_functions/ultrack_tracking.py), `ultrack_ensemble_tracking()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `label_suffixes` | str | `'_cp_labels.tif,_convpaint_labels.tif'` |  | Comma-separated label file suffixes for ensemble (e.g., '_cp_labels.tif,_convpaint_labels.tif'). Files should be named like: 'sample_cp_labels.tif', 'sample_convpaint_labels.tif'. CRITICAL: In the file loader, select ONLY ONE label type per sample (e.g., load only '*_cp_labels.tif'). The function will find other ensemble members automatically. |
| `gurobi_license` | str | `''` |  | Path to a Gurobi license file (.lic) for the ilp solver. Leave empty to auto-detect ~/gurobi.lic (or an already-exported GRB_LICENSE_FILE); otherwise falls back to the default solver. |
| `min_area` | int | `200` | 1 to 10000 | Minimum cell area in pixels (ensemble example default: 200) |
| `max_neighbors` | int | `5` | 1 to 20 | Maximum number of candidate neighbors for linking (ultrack default: 5) |
| `max_distance` | float | `40.0` | 1.0 to 200.0 | Maximum distance between cells for linking in pixels (ensemble example default: 40) |
| `appear_weight` | float | `-0.1` | -10.0 to 0.0 | Weight for cell appearance - more negative = higher penalty (ensemble example default: -0.1) |
| `disappear_weight` | float | `-2.0` | -10.0 to 0.0 | Weight for cell disappearance - more negative = higher penalty (ensemble example default: -2.0) |
| `division_weight` | float | `-0.01` | -10.0 to 0.0 | Weight for cell division - more negative = higher penalty (ensemble example default: -0.01) |
| `enable_gpu` | bool | `True` |  | Enable GPU acceleration with PyTorch (default: ON, supports Blackwell sm_120). Turn OFF for CPU-only mode (NumPy/scipy). |
| `window_size` | int | `10` | 0 to 500 | Number of timepoints per ILP optimization window (0 = entire timelapse at once). Smaller windows solve much faster but lose long-range tracking context. Recommended: 5-20 for large datasets. |
| `solution_gap` | float | `0.001` | 0.0 to 0.1 | ILP solver optimality gap tolerance (0.0 = exact optimal, takes longest). 0.001 = stop at 0.1% gap. Higher values terminate faster at a small quality cost. |

---

### Track Statistics (QC)

Check tracking results: for each tracked label image (TYX or TZYX, as written by Trackastra, HOCT or Ultrack) count tracks, their lengths, gaps, and tracks that start late or end early. Writes one row per file to track_statistics.csv in the output folder and, optionally, a per-file table of track positions that the results table shows as a Tracks layer.

**Output suffix:** `_track_qc`  
**Source:** [`track_qc.py`](../src/napari_tmidas/processing_functions/track_qc.py), `track_statistics_qc()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `min_track_length` | int | `3` | 1 to 100000 | Tracks present in fewer frames than this are counted as short |
| `save_track_table` | bool | `True` |  | Also write <file>_label_tracks.csv with every object's position per frame |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

---

### VisCy Virtual Staining

Virtual staining of phase/DIC images using VSCyto3D deep learning model. Predicts nuclei and membrane channels. For multichannel input images, select which channel contains phase/DIC data.

**Output suffix:** `_virtual_stain`  
**Source:** [`viscy_virtual_staining.py`](../src/napari_tmidas/processing_functions/viscy_virtual_staining.py), `viscy_virtual_staining()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `channel` | str | `'all'` |  | Select which channel contains phase/DIC data (automatically detected from multichannel images) |
| `z_batch_size` | int | `15` | 15 to 15 | Z slices per batch (must be 15 for VSCyto3D model) |
| `output_channel` | str | `'both'` | 'both', 'nuclei', 'membrane' | Which channel(s) to output: 'both' (2 channels), 'nuclei' only, or 'membrane' only |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.
