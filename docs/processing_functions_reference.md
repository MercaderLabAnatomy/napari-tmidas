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

---

### Intersect Label Images

Compute the voxel-wise intersection of paired label images identified by suffix

**Output suffix:** `_intersected`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `intersect_label_images()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `primary_suffix` | str | `'_a.tif'` |  | Suffix (including extension) of the primary label image |
| `secondary_suffix` | str | `'_b.tif'` |  | Suffix (including extension) of the paired label image |

---

### Invert Binary Labels

Invert a binary label image (non-zero becomes 0, zero becomes 255)

**Output suffix:** `_inverted`  
**Source:** [`basic.py`](../src/napari_tmidas/processing_functions/basic.py), `invert_binary_labels()`

No parameters.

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
| `min_size` | int | `100` | 1 to 100000 | Remove labels smaller than: |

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

Resize a label mask or label image by a scale factor using nearest-neighbor interpolation (scipy.ndimage.zoom, grid_mode=True) to preserve label integrity without shifting position.

**Output suffix:** `_scaled`  
**Source:** [`scipy_filters.py`](../src/napari_tmidas/processing_functions/scipy_filters.py), `resize_labels()`

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `scale_factor` | float | `1.0` | 0.01 to 10.0 | Factor by which to resize the label image (e.g., 0.8 for 80% size, 1.2 for 120% size). 1.0 means no resizing. |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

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
| `cut_axis` | int | `0` | 0 to 2 | For half-bodies: which axis the object is cut along (0=Z, 1=Y, 2=X). Only the cut axis will be scaled 2x, not all dimensions. |

The batch widget also asks for the **dimension order** (`Auto`, `YX`, `CYX`, `TYX`, `ZYX`, `CZYX`, `TCYX`, `TZYX`, `ZCYX`, `TZCYX`, `TCZYX`); it is preset from the file's axes metadata when there is any.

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
| `tile` | str | `'auto'` | 'auto', 'on', 'off' | Tiled inference mode for large volumes. 'auto' enables tiling when the candidate graph is dense enough to risk GPU OOM. |
| `scale` | str | `''` |  | Voxel size as space-separated 't y x' or 't z y x' (seconds, µm; e.g. '12 3.84 1.3 1.3'). Leave empty to read it from the raw image's metadata (pixel size and frame interval); type 'pixels' to track in pixel and frame units. |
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
