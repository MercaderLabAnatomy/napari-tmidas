# All Batch Processing Functions

Complete reference of all functions available in the batch processing widget.
Functions are grouped by category, and each function name links to its source code. For every parameter with its type, default and allowed values, see the [Function Reference](processing_functions_reference.md). AI-based functions that require deep-learning models or dedicated environments, and functions with more options, link to their own documentation.

---

## Label Image Operations

| Function | Suffix | Description |
|---|---|---|
| **[Labels to Binary](../src/napari_tmidas/processing_functions/basic.py)** | `_binary` | Convert a label image to a binary mask (non-zero → 255, zero → 0) |
| **[Invert Binary Labels](../src/napari_tmidas/processing_functions/basic.py)** | `_inverted` | Invert a binary label image (non-zero → 0, zero → 255) |
| **[Binary to Labels](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_labels` | Convert a binary image to instance labels via connected components |
| **[Filter Label by ID](../src/napari_tmidas/processing_functions/basic.py)** | `_filtered` | Keep only a specific label ID; set all others to background (0) |
| **[Mirror Labels](../src/napari_tmidas/processing_functions/basic.py)** | `_mirrored` | Mirror labels at the slice with the largest area along a chosen axis |
| **[Intersect Label Images](../src/napari_tmidas/processing_functions/basic.py)** | `_intersected` | Voxel-wise intersection of paired label images identified by suffix |
| **[Keep Slice Range by Area](../src/napari_tmidas/processing_functions/basic.py)** | `_area_range` | Zero out content outside the min/max non-zero area slice range |
| **[Remove Small Labels](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_rm_small` | Remove labels with at most a given number of pixels/voxels (sizes counted per label ID) |
| **[Merge Small Labels to Neighbors](../src/napari_tmidas/processing_functions/merge_small_labels.py)** | `_merged` | Merge labels below a size threshold into the touching neighbor they share the longest border with; fragments touching only each other are kept if together they reach the threshold. See [merge_small_labels.md](merge_small_labels.md) |
| **[Semantic to Instance Segmentation](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_instance` | Convert a semantic mask to instance labels via connected components |
| **[Resize Labels (Nearest, SciPy)](../src/napari_tmidas/processing_functions/scipy_filters.py)** | `_scaled` | Scale the objects of a label image about the image centre (nearest-neighbor); the image keeps its size |
| **[Subdivide Labels into 3 Layers](../src/napari_tmidas/processing_functions/scipy_filters.py)** | `_layers` | Split each label object into 3 concentric layers with unique IDs |
| **[RGB to Labels](../src/napari_tmidas/processing_functions/basic.py)** | `_labels` | Convert an RGB image to a label image using a fixed color map |

---

## Intensity Image Filters

| Function | Suffix | Description |
|---|---|---|
| **[Gaussian Blur](../src/napari_tmidas/processing_functions/scipy_filters.py)** | `_blurred` | Gaussian blur (scipy). Supports dimension hints (YX, ZYX, TYX) for 2D or 3D blur |
| **[Median Filter](../src/napari_tmidas/processing_functions/scipy_filters.py)** | `_median` | Median filter for noise reduction (scipy). Supports dimension hints |
| **[CLAHE (Adaptive Histogram Equalization)](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_clahe` | Enhance local contrast using CLAHE (skimage). Good for dark images with weak features |
| **[Gamma Correction](../src/napari_tmidas/processing_functions/basic.py)** | `_gamma` | Apply gamma correction (>1 enhances bright regions, <1 enhances dark) |
| **[Invert Image](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_inverted` | Invert pixel values using skimage's dtype-aware invert |
| **[Rolling Ball Background Subtraction](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_rollingball` | Remove uneven background (like ImageJ's rolling ball algorithm) |
| **[Percentile Threshold (Keep Brightest)](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_percentile` | Zero out pixels below a brightness percentile; keep or binarize the rest |
| **[Adaptive Threshold (Bright Bias)](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_adaptive_bright` | Local adaptive thresholding biased towards bright regions |

---

## Thresholding & Segmentation

| Function | Suffix | Description |
|---|---|---|
| **[Manual Thresholding (8-bit)](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_thresh` | Fixed-value threshold to produce a binary image |
| **[Otsu Thresholding (semantic)](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_otsu_semantic` | Otsu auto-threshold → binary image. Supports per-frame/slice processing |
| **[Otsu Thresholding (instance)](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_otsu_labels` | Otsu auto-threshold → instance label image |

---

## Projections, Conversion & Resizing

| Function | Suffix | Description |
|---|---|---|
| **[Max Z Projection](../src/napari_tmidas/processing_functions/basic.py)** | `_max_z` | Maximum intensity projection along Z, reducing 3D to 2D |
| **[Max Z Projection (TZYX)](../src/napari_tmidas/processing_functions/basic.py)** | `_maxZ_tzyx` | Memory-efficient max-Z projection for 4D TZYX data → TYX |
| **[Convert to 8-bit (uint8)](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_uint8` | Rescale and convert any image to 8-bit uint8 |
| **[Resize Image by YX Scale (skimage)](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_yx_resized` | Resize YX planes by a scale factor; preserves T/Z axes. For TIFF inputs |
| **[Resize Zarr by YX Scale (OME-Zarr native)](../src/napari_tmidas/processing_functions/skimage_filters.py)** | `_yx_resized` | Same as above but reads/writes OME-Zarr natively with preserved pyramid and metadata |

---

## Channel Operations

| Function | Suffix | Description |
|---|---|---|
| **[Split Color Channels](../src/napari_tmidas/processing_functions/basic.py)** | `_split` | Split a multi-channel image into separate single-channel files |
| **[Merge Color Channels](../src/napari_tmidas/processing_functions/basic.py)** | `_merged_colors` | Merge separate channel files from a folder into one multi-channel image |

---

## Time Series Operations

| Function | Suffix | Description |
|---|---|---|
| **[Split TZYX into ZYX TIFs](../src/napari_tmidas/processing_functions/basic.py)** | `_split` | Save each time point of a 4D stack as a separate 3D ZYX TIF (parallel) |
| **[Merge Timepoints](../src/napari_tmidas/processing_functions/timepoint_merger.py)** | `_merge_timeseries` | Merge per-timepoint files in a folder into a single time-series stack |

---

## Analysis

| Function | Suffix | Description |
|---|---|---|
| **[Extract Regionprops to CSV](../src/napari_tmidas/processing_functions/regionprops_analysis.py)** | `_regionprops` | Measure region properties (area, centroid, intensity, …) for all labels; saves one CSV per folder. See [regionprops_analysis.md](regionprops_analysis.md) |
| **[Regionprops Summary Statistics](../src/napari_tmidas/processing_functions/regionprops_analysis.py)** | `_regionprops_summary` | Per-file summary statistics (count, mean, std, …) of regionprops. See [regionprops_summary.md](regionprops_summary.md) |
| **[Track Statistics (QC)](../src/napari_tmidas/processing_functions/track_qc.py)** | `track_statistics.csv` | Per-file track counts, lengths, gaps and late/early tracks for tracked TYX/TZYX labels. See [track_statistics.md](track_statistics.md) |
| **[Filter Labels by Intensity (K-medoids)](../src/napari_tmidas/processing_functions/intensity_label_filter.py)** | `_intensity_filtered` | Remove low-intensity labels using k-medoids clustering on paired intensity images. See [intensity_label_filter.md](intensity_label_filter.md) |

---

## Visualization & Cropping

| Function | Suffix | Description |
|---|---|---|
| **[Grid View: Intensity + Labels Overlay](../src/napari_tmidas/processing_functions/grid_view_overlay.py)** | `_grid_overlay.tif` | Assemble selected images into a grid with optional colored label overlay. See [grid_view_overlay.md](grid_view_overlay.md) |
| **[Label-Based Cropping](../src/napari_tmidas/processing_functions/label_based_cropping.py)** | `_cropped` | Crop images using user-drawn label ROIs with optional Z/time expansion. See [label_based_cropping.md](label_based_cropping.md) |

---

## Utilities

| Function | Suffix | Description |
|---|---|---|
| **[Compress with Zstandard](../src/napari_tmidas/processing_functions/file_compression.py)** | `_compressed` | Compress the output file with Zstandard (requires `pzstd`) |

---

## AI-Based Processing

These functions require deep-learning models or dedicated conda environments. Follow the linked documentation for setup and usage.

| Function | Suffix | Documentation |
|---|---|---|
| **[Cellpose-SAM Segmentation](../src/napari_tmidas/processing_functions/cellpose_segmentation.py)** | `_labels` | Instance segmentation with Cellpose 4. See [cellpose_segmentation.md](cellpose_segmentation.md) |
| **[Convpaint Prediction](../src/napari_tmidas/processing_functions/convpaint_prediction.py)** | `_convpaint_labels` | Semantic/instance segmentation with a pretrained Convpaint model. See [convpaint_prediction.md](convpaint_prediction.md) |
| **[CAREamics Denoise (N2V/CARE)](../src/napari_tmidas/processing_functions/careamics_denoising.py)** | `_denoised` | Denoising with Noise2Void or CARE models. See [careamics_denoising.md](careamics_denoising.md) |
| **[Spotiflow Spot Detection](../src/napari_tmidas/processing_functions/spotiflow_detection.py)** | `_spot_labels` | Fluorescence spot detection using Spotiflow. See [spotiflow_detection.md](spotiflow_detection.md) |
| **[Track Cells with HOCT](../src/napari_tmidas/processing_functions/hoct_tracking.py)** | `_hoct_tracked` | Cell tracking using the HOCT deep-learning transformer tracker. See [hoct_tracking.md](hoct_tracking.md) |
| **[Track Cells with Trackastra](../src/napari_tmidas/processing_functions/trackastra_tracking.py)** | `_tracked` | Cell tracking using the TrackAstra deep-learning tracker. See [trackastra_tracking.md](trackastra_tracking.md) |
| **[Track Cells with Ultrack (Segmentation Ensemble)](../src/napari_tmidas/processing_functions/ultrack_tracking.py)** | `_ultrack` | Cell tracking from a segmentation ensemble via Ultrack. See [ultrack_tracking.md](ultrack_tracking.md) |
| **[VisCy Virtual Staining](../src/napari_tmidas/processing_functions/viscy_virtual_staining.py)** | `_virtual_stain` | Virtual staining of phase/DIC images using VSCyto3D. See [viscy_virtual_staining.md](viscy_virtual_staining.md) |
