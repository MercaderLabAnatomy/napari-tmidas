# Merge Small Labels to Neighbors

Cleans up a label image after segmentation and before tracking. Labels smaller
than a size threshold are merged into the label they touch, or removed if they
touch nothing. This fixes two common segmentation problems in one step:

- **Fragmented objects:** one cell or nucleus split into a large label plus
  smaller pieces. The pieces are merged back into the large label.
- **Small false positives:** isolated specks that touch no object are removed.

**Output suffix:** `_merged`
**Source:** [`merge_small_labels.py`](../src/napari_tmidas/processing_functions/merge_small_labels.py)

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `min_size` | `100` | Size threshold in pixels (2D) or voxels (3D). Labels with fewer pixels/voxels than this count as small. |
| Dimension order | from file metadata, else `Auto` | How to read the axes of the image. See [Dimensions](#dimensions). |

Labels at or above `min_size` keep their ID and all their pixels (they only
gain the fragments merged into them), and two such labels that touch each
other are never merged.

### Choosing `min_size`

Set it **below the size of your smallest real object (ROI)** and above the size
of typical fragments and specks. When it is clearly smaller than the ROIs, a
group of small labels touching only each other is almost always noise, and a
real object is never treated as small.

If `min_size` is larger than some real objects, those objects are merged into
a touching neighbor or removed.

## How it works

Each 2D image or 3D volume is processed on its own:

1. **Count.** Count the pixels/voxels of every label. Labels below `min_size`
   are *small*.
2. **Find neighbors.** For each small label, dilate it by one pixel with full
   connectivity (8-connectivity in 2D, 26-connectivity in 3D) and collect the
   labels it touches. Background (0) is not a neighbor.
3. **Merge or remove.**
   - **Touches nothing:** the label is removed (set to 0).
   - **Touches labels:** it takes the ID of the neighbor it shares the
     **longest border** with (the most touching pixels/voxels), not the
     biggest neighbor. Neighbors at or above `min_size` always win over small
     ones, so a fragment joins a real object whenever it touches one, even
     along a shorter border.
4. **Repeat** until no small labels are left (at most 50 rounds; one or two
   are enough in practice).

### Fragments touching only each other

Small labels that touch only other small labels are merged into one label.
That label is:

- **kept** if together the fragments reach `min_size`, for example an
  over-segmented object split into several small pieces;
- **removed** if together they stay below `min_size`.

If such a group also touches a real object, it ends up in that object.

### Examples

With `min_size = 100` (`200` for the "real object wins" row):

| Situation | Result |
|---|---|
| 30 px fragment touching a 800 px cell | Becomes part of the cell |
| 28 px fragment touching a 1000 px label along 2 px and a 200 px label along 10 px | Joins the 200 px label (longest border) |
| 9 px fragment touching a 225 px cell along 2 px and a 152 px fragment along 8 px | Joins the cell (real object wins) |
| 50 px fragment touching a cell, plus a 50 px fragment touching only the first | Both join the cell |
| Two 60 px fragments touching only each other | One 120 px label, kept |
| Three fragments (60 + 10 + 60 px) touching only each other | One 130 px label, kept |
| Two 25 px fragments touching only each other | Removed (50 px < 100) |
| 5 px speck touching nothing | Removed |

## Dimensions

| Data | Dimension order | Processed as |
|---|---|---|
| 2D | `YX` | one 2D image |
| 3D | `ZYX` or `Auto` | one 3D volume |
| 3D time series of 2D frames | `TYX` | each frame separately |
| 4D | `TZYX` | each timepoint separately, as a 3D volume |
| 5D | `TCZYX` | each timepoint and channel separately |

A 3D file is ambiguous: `ZYX` and `TYX` give different results, because in a
3D volume labels touch across Z. Choose `TYX` for a 2D time series. The
dropdown is preset from the file's axes metadata when it has any.

Timepoints are processed independently, so nothing is merged across time.
Label IDs are not renumbered: merged labels take an existing ID, and removed
IDs leave gaps.

## Large files

TIFF and Zarr inputs are streamed: one 2D frame or 3D volume is in memory at a
time, so stacks much larger than RAM can be processed, and the result is
written as a TIFF. Other formats are loaded whole. The output keeps the
input's data type.

## See also

- **Remove Small Labels** (`_rm_small`): removes small labels instead of
  merging them.
- [Batch Label Inspection](batch_label_inspection.md): fix remaining errors by
  hand, including click-to-merge for over-segmented objects.
- [All processing functions](all_processing_functions.md)
