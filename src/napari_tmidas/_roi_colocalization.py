"""
ROI Colocalization Analysis for Napari
-------------------------------------
This module provides a GUI for analyzing colocalization between ROIs in multiple channel label images.
It can process images with 2 or 3 channels and generate statistics about their overlap.

The colocalization analysis counts how many labels from one channel overlap with regions in another channel,
and can optionally calculate sizes of these overlapping regions.
"""

import concurrent.futures

# contextlib is used to suppress exceptions
import csv
import os
from collections import defaultdict
from difflib import SequenceMatcher

import numpy as np
import tifffile
from magicgui import magic_factory
from napari.viewer import Viewer
from qtpy.QtCore import Qt, QThread, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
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
from skimage import measure

from napari_tmidas._workflow_log import WorkflowLog, relative_path


def convert_semantic_to_instance_labels(image, connectivity=None):
    """
    Convert semantic labels (where all objects have the same value) to instance labels.

    Args:
        image: Label image that may contain semantic labels
        connectivity: Connectivity for connected component analysis (1, 2, or None for full)

    Returns:
        Image with instance labels (each connected component gets unique label)
    """
    if image is None or np.all(image == 0):
        return image

    # Get unique non-zero values
    unique_labels = np.unique(image[image != 0])

    # Quick check: if there's only one unique non-zero value, it's definitely semantic
    # Otherwise, apply connected components to the entire mask at once (much faster)
    if len(unique_labels) == 1:
        # Single semantic label - just label connected components of the binary mask
        mask = image > 0
        return measure.label(mask, connectivity=connectivity)
    else:
        # Multiple labels - could be instance or semantic
        # Apply connected components to entire non-zero region at once
        # This is MUCH faster than iterating over each label value
        mask = image > 0
        return measure.label(mask, connectivity=connectivity)


def longest_common_substring(s1, s2):
    """Finds the longest common substring between two strings."""
    matcher = SequenceMatcher(None, s1, s2)
    match = matcher.find_longest_match(0, len(s1), 0, len(s2))
    return s1[match.a : match.a + match.size]


def _shared_affixes(names):
    """The prefix and suffix that every name in *names* shares."""
    names = list(names)
    if len(names) < 2:
        return "", ""
    prefix = os.path.commonprefix(names)
    suffix = os.path.commonprefix([name[::-1] for name in names])[::-1]
    return prefix, suffix


def _strip_affixes(name, prefix, suffix):
    """*name* with a shared *prefix* and *suffix* removed.

    Channel folders are conventionally filled with ``<sample>_c1_labels.tif``
    / ``<sample>_c2_labels.tif``.  Matching on the raw filename latches onto
    whichever convention the files share rather than onto the sample: with
    the widget's own default pattern the shared ``_labels.tif`` is longer
    than most sample identifiers, so every file scores the same match
    against every other, ties resolve to whichever came first, and the group
    key collides so all but one pair is silently dropped.  What identifies a
    file is only the part that differs from its siblings.

    Falls back to the full name when stripping would leave nothing (a
    degenerate set of identical names).
    """
    end = len(name) - len(suffix)
    part = name[len(prefix) : end] if end > len(prefix) else ""
    return part or name


def group_files_by_common_substring(file_lists, channels):
    """
    Groups files across channels based on the longest common substring in their filenames.

    Args:
        file_lists (dict): A dictionary where keys are channel names and values are lists of file paths.
        channels (list): A list of channel names corresponding to the keys in file_lists.

    Returns:
        dict: A dictionary where keys are common substrings (without suffixes) and values are lists of file paths grouped by substring.
    """
    # Extract the base filenames for each channel
    base_files = {
        channel: [os.path.basename(file) for file in file_lists[channel]]
        for channel in channels
    }

    # Match on what actually distinguishes the files, not on the naming
    # convention they all share.
    affixes = {
        channel: _shared_affixes(base_files[channel]) for channel in channels
    }
    key_of = {
        channel: {
            name: _strip_affixes(name, *affixes[channel])
            for name in base_files[channel]
        }
        for channel in channels
    }
    # The group key is also the identifier shown in the results table, so
    # keep the prefix there: "sample01" reads better than "01".
    label_of = {
        name: _strip_affixes(name, "", affixes[channels[0]][1])
        for name in base_files[channels[0]]
    }

    # Create a dictionary to store groups
    groups = defaultdict(lambda: dict.fromkeys(channels))

    # Iterate over all files in the first channel
    for file1 in base_files[channels[0]]:
        # Start with the first file as the "common substring"
        common_substring = key_of[channels[0]][file1]
        group_key = label_of[file1]

        # Iterate over the other channels to find matching files
        matched_files = {channels[0]: file1}
        for channel in channels[1:]:
            best_match = None
            best_common = ""

            # Compare the current common substring with files in the current channel
            for file2 in base_files[channel]:
                current_common = longest_common_substring(
                    common_substring, key_of[channel][file2]
                )
                if len(current_common) > len(best_common):
                    best_match = file2
                    best_common = current_common

            # If a match is found, update the common substring and store the match
            if best_match:
                common_substring = best_common
                matched_files[channel] = best_match
            else:
                # If no match is found, skip this file
                break

        # If matches were found for all channels, add them to the group
        if len(matched_files) == len(channels):
            # Key on channel 1's own identity: two different samples must
            # never land in the same group, however much their names share.
            groups[group_key] = {
                channel: file_lists[channel][
                    base_files[channel].index(matched_files[channel])
                ]
                for channel in channels
            }

    # Filter out incomplete groups (e.g., missing files for required channels)
    valid_groups = {
        key: list(group.values())
        for key, group in groups.items()
        if all(group[channel] for channel in channels)
    }

    return valid_groups


COLOCALIZATION_WIDGET = "roi_colocalization"


class _ColocalizationRecord:
    """
    The workflow-log record of one colocalization run, written by the widget
    and by the replayer. Never raises.

    Settings go in ``params`` (keyword arguments of ColocalizationWorker,
    plus ``channel_names``); the matched file sets go in ``extra.pairs``.
    One result per file set whose analysis finished, with the overlay image
    as ``processed_file`` when one was saved.
    """

    def __init__(
        self,
        file_pairs,
        channel_names,
        settings,
        output_folder,
        thread_count=None,
        channel_folders=(),
        channel_patterns=(),
        extra=None,
    ):
        self.results = []
        self.errors = []
        self.log = None
        self.run_id = None
        try:
            pairs = [
                tuple(os.path.abspath(p) for p in pair) for pair in file_pairs
            ]
            self._pair_by_name = {os.path.basename(p[0]): p for p in pairs}
            # error_occurred reports a file set as str(tuple)
            self._pair_by_text = {
                str(original): pair
                for original, pair in zip(file_pairs, pairs, strict=False)
            }
            files = list(dict.fromkeys(p for pair in pairs for p in pair))
            input_folder = (
                os.path.commonpath([os.path.dirname(p) for p in files])
                if files
                else None
            )
            self.log = WorkflowLog(input_folder, output_folder or None)
            base = self.log.input_folder
            record_extra = {
                "pairs": [
                    [relative_path(p, base) for p in pair] for pair in pairs
                ],
                "channel_folders": [
                    relative_path(os.path.abspath(f), base)
                    for f in channel_folders
                    if f
                ],
                "channel_patterns": list(channel_patterns),
            }
            if output_folder:
                record_extra["csv_file"] = relative_path(
                    os.path.join(
                        output_folder,
                        f"{'_'.join(channel_names)}_colocalization.csv",
                    ),
                    base,
                )
            record_extra.update(extra or {})
            self.run_id = self.log.run_started(
                widget=COLOCALIZATION_WIDGET,
                params={"channel_names": list(channel_names), **settings},
                files=files,
                output_folder=output_folder or None,
                output_format="csv",
                thread_count=thread_count,
                replayable=True,
                extra=record_extra,
            )
        except Exception as exc:  # noqa: BLE001 - logging must never break a run
            print(
                f"Workflow log: could not record the colocalization run: {exc}"
            )

    def add_result(self, result):
        try:
            pair = self._pair_by_name.get(result.get("filename"))
            entry = {"original_file": pair[0] if pair else None}
            if result.get("output_path"):
                entry["processed_file"] = result["output_path"]
            self.results.append(entry)
        except Exception as exc:  # noqa: BLE001 - logging must never break a run
            print(
                f"Workflow log: could not record a colocalization result: {exc}"
            )

    def add_error(self, file_pair_text, message):
        try:
            pair = self._pair_by_text.get(file_pair_text)
            # A failed CSV setup reports "CSV file" instead of a file set.
            self.errors.append(
                {"file": pair[0] if pair else None, "error": message}
            )
        except Exception as exc:  # noqa: BLE001 - logging must never break a run
            print(
                f"Workflow log: could not record a colocalization error: {exc}"
            )

    def finish(self, status):
        """Write ``run_finished`` once; later calls do nothing."""
        run_id, self.run_id = self.run_id, None
        if run_id and self.log is not None:
            self.log.run_finished(
                run_id, status=status, results=self.results, errors=self.errors
            )


class ColocalizationWorker(QThread):
    """Worker thread for processing label images"""

    progress_updated = Signal(int)  # Current progress
    file_processed = Signal(dict)  # Results for a processed file
    processing_finished = Signal()  # Signal when all processing is done
    error_occurred = Signal(str, str)  # filepath, error message

    def __init__(
        self,
        file_pairs,
        channel_names,
        get_sizes=False,
        size_method="median",
        output_folder=None,
        channel2_is_labels=True,
        channel3_is_labels=True,
        count_positive=False,
        threshold_method="percentile",
        threshold_value=75.0,
        save_images=True,
        convert_to_instances_c2=False,
        convert_to_instances_c3=False,
        count_c2_positive_for_c3=False,
    ):
        super().__init__()
        self.file_pairs = file_pairs
        self.channel_names = channel_names
        self.get_sizes = get_sizes
        self.size_method = size_method
        self.output_folder = output_folder
        self.channel2_is_labels = channel2_is_labels
        self.channel3_is_labels = channel3_is_labels
        self.count_positive = count_positive
        self.threshold_method = threshold_method
        self.threshold_value = threshold_value
        self.save_images = save_images
        self.convert_to_instances_c2 = convert_to_instances_c2
        self.convert_to_instances_c3 = convert_to_instances_c3
        self.count_c2_positive_for_c3 = count_c2_positive_for_c3
        self.stop_requested = False
        self.thread_count = max(1, (os.cpu_count() or 4) - 1)  # Default value

    def run(self):
        """Process files in a separate thread"""
        # Track processed files
        processed_files_info = []
        total_files = len(self.file_pairs)

        # Create output folder if it doesn't exist
        csv_path = None
        if self.output_folder:
            try:
                # Make sure the directory exists with all parent directories
                os.makedirs(self.output_folder, exist_ok=True)

                # Set up CSV path
                channels_str = "_".join(self.channel_names)
                csv_path = os.path.join(
                    self.output_folder, f"{channels_str}_colocalization.csv"
                )

                # Create CSV header
                header = [
                    "Filename",
                    f"{self.channel_names[0]}_label_id",
                ]

                # Add c2_label_id column if in individual mode
                if (
                    self.size_method == "individual"
                    and self.channel2_is_labels
                ):
                    header.append(f"{self.channel_names[1]}_label_id")

                # Add Channel 2 columns based on whether it's labels or intensity
                if self.channel2_is_labels:
                    if self.size_method != "individual":
                        # Aggregate mode: add count of C2 labels in C1
                        header.append(
                            f"{self.channel_names[1]}_in_{self.channel_names[0]}_count"
                        )
                    # Individual mode: no aggregate C2 statistics needed
                else:
                    # Channel 2 is intensity: add intensity statistics
                    header.extend(
                        [
                            f"{self.channel_names[1]}_in_{self.channel_names[0]}_mean",
                            f"{self.channel_names[1]}_in_{self.channel_names[0]}_median",
                            f"{self.channel_names[1]}_in_{self.channel_names[0]}_std",
                            f"{self.channel_names[1]}_in_{self.channel_names[0]}_max",
                        ]
                    )

                if self.get_sizes:
                    header.append(f"{self.channel_names[0]}_size")
                    if self.channel2_is_labels:
                        if self.size_method == "individual":
                            # Individual mode: one row per c2 label with its size
                            header.append(f"{self.channel_names[1]}_size")
                        else:
                            header.append(
                                f"{self.channel_names[1]}_in_{self.channel_names[0]}_size"
                            )

                if len(self.channel_names) == 3:
                    if self.channel2_is_labels and self.channel3_is_labels:
                        # Both ch2 and ch3 are labels - original 3-channel label mode
                        header.extend(
                            [
                                f"{self.channel_names[2]}_in_{self.channel_names[1]}_in_{self.channel_names[0]}_count",
                                f"{self.channel_names[2]}_not_in_{self.channel_names[1]}_but_in_{self.channel_names[0]}_count",
                            ]
                        )

                        if self.get_sizes:
                            if self.size_method == "individual":
                                # Individual mode: c3 size within each c2 label
                                header.append(
                                    f"{self.channel_names[2]}_in_{self.channel_names[1]}_size"
                                )
                            else:
                                header.extend(
                                    [
                                        f"{self.channel_names[2]}_in_{self.channel_names[1]}_in_{self.channel_names[0]}_size",
                                        f"{self.channel_names[2]}_not_in_{self.channel_names[1]}_but_in_{self.channel_names[0]}_size",
                                    ]
                                )

                        # Add positive counting columns if requested
                        if self.count_c2_positive_for_c3:
                            header.extend(
                                [
                                    f"{self.channel_names[1]}_in_{self.channel_names[0]}_positive_for_{self.channel_names[2]}_count",
                                    f"{self.channel_names[1]}_in_{self.channel_names[0]}_negative_for_{self.channel_names[2]}_count",
                                    f"{self.channel_names[1]}_in_{self.channel_names[0]}_percent_positive_for_{self.channel_names[2]}",
                                ]
                            )
                    elif (
                        self.channel2_is_labels and not self.channel3_is_labels
                    ):
                        # Ch2 is labels, Ch3 is intensity
                        if self.size_method == "individual":
                            # Individual mode: intensity statistics per c2 label
                            header.extend(
                                [
                                    f"{self.channel_names[2]}_in_{self.channel_names[1]}_mean",
                                    f"{self.channel_names[2]}_in_{self.channel_names[1]}_median",
                                    f"{self.channel_names[2]}_in_{self.channel_names[1]}_std",
                                ]
                            )
                            # Note: positive counting is not available in individual mode
                            # Individual mode provides per-label statistics, not aggregate counts
                        else:
                            # Aggregate statistics (original behavior)
                            header.extend(
                                [
                                    f"{self.channel_names[2]}_in_{self.channel_names[1]}_in_{self.channel_names[0]}_mean",
                                    f"{self.channel_names[2]}_in_{self.channel_names[1]}_in_{self.channel_names[0]}_median",
                                    f"{self.channel_names[2]}_in_{self.channel_names[1]}_in_{self.channel_names[0]}_std",
                                    f"{self.channel_names[2]}_in_{self.channel_names[1]}_in_{self.channel_names[0]}_max",
                                    f"{self.channel_names[2]}_not_in_{self.channel_names[1]}_but_in_{self.channel_names[0]}_mean",
                                    f"{self.channel_names[2]}_not_in_{self.channel_names[1]}_but_in_{self.channel_names[0]}_median",
                                    f"{self.channel_names[2]}_not_in_{self.channel_names[1]}_but_in_{self.channel_names[0]}_std",
                                    f"{self.channel_names[2]}_not_in_{self.channel_names[1]}_but_in_{self.channel_names[0]}_max",
                                ]
                            )

                            # Add positive counting columns if requested (only in aggregate mode)
                            if self.count_positive:
                                header.extend(
                                    [
                                        f"{self.channel_names[1]}_in_{self.channel_names[0]}_positive_for_{self.channel_names[2]}_count",
                                        f"{self.channel_names[1]}_in_{self.channel_names[0]}_negative_for_{self.channel_names[2]}_count",
                                        f"{self.channel_names[1]}_in_{self.channel_names[0]}_percent_positive_for_{self.channel_names[2]}",
                                        f"{self.channel_names[2]}_threshold_used",
                                    ]
                                )
                    elif (
                        not self.channel2_is_labels and self.channel3_is_labels
                    ):
                        # Ch2 is intensity, Ch3 is labels
                        header.append(
                            f"{self.channel_names[2]}_in_{self.channel_names[0]}_count"
                        )
                        if self.get_sizes:
                            header.append(
                                f"{self.channel_names[2]}_in_{self.channel_names[0]}_size"
                            )
                    else:
                        # Both Ch2 and Ch3 are intensity
                        header.extend(
                            [
                                f"{self.channel_names[2]}_in_{self.channel_names[0]}_mean",
                                f"{self.channel_names[2]}_in_{self.channel_names[0]}_median",
                                f"{self.channel_names[2]}_in_{self.channel_names[0]}_std",
                                f"{self.channel_names[2]}_in_{self.channel_names[0]}_max",
                            ]
                        )

                # print(f"CSV Header: {header}")

                # check if the file already exists and overwrite it
                if os.path.exists(csv_path):
                    # If it exists, remove it
                    os.remove(csv_path)  # this
                    # if it fails, tell the user to delete it manually:
                    if os.path.exists(csv_path):
                        raise Exception(
                            f"Failed to remove existing CSV file: {csv_path}"
                        )

                # Try to create and initialize CSV file
                with open(csv_path, "w", newline="") as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(header)

            except Exception as e:  # noqa: BLE001 - reported; continues without a CSV file
                import traceback

                traceback.print_exc()
                csv_path = None
                self.error_occurred.emit(
                    "CSV file", f"Failed to set up CSV file: {str(e)}"
                )

        # Create a thread pool for concurrent processing
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.thread_count
        ) as executor:
            # Submit tasks
            future_to_file = {
                executor.submit(self.process_file_pair, file_pair): file_pair
                for file_pair in self.file_pairs
            }

            # Process as they complete
            for i, future in enumerate(
                concurrent.futures.as_completed(future_to_file)
            ):
                # Check if cancellation was requested
                if self.stop_requested:
                    break

                file_pair = future_to_file[future]
                try:
                    result = future.result()
                    if result:
                        processed_files_info.append(result)
                        self.file_processed.emit(result)

                        # Write to CSV if output folder is specified and CSV setup worked
                        if csv_path and "csv_rows" in result:
                            try:
                                with open(
                                    csv_path, "a", newline=""
                                ) as csvfile:
                                    writer = csv.writer(csvfile)
                                    writer.writerows(result["csv_rows"])
                            except Exception as e:  # noqa: BLE001 - reported; continues with the next file set
                                # Log the error but continue processing
                                print(f"Error writing to CSV file: {str(e)}")

                except Exception as e:  # noqa: BLE001 - reported through the error signal, continue the batch
                    import traceback

                    traceback.print_exc()
                    self.error_occurred.emit(str(file_pair), str(e))

                # Update progress
                self.progress_updated.emit(int((i + 1) / total_files * 100))

        # Signal that processing is complete
        self.processing_finished.emit()

    def process_file_pair(self, file_pair):
        """Process a pair of files containing label images"""
        try:
            # Extract file paths
            filepath_c1 = file_pair[0]  # Channel 1
            filepath_c2 = file_pair[1]  # Channel 2
            filepath_c3 = (
                file_pair[2] if len(file_pair) > 2 else None
            )  # Channel 3 (optional)

            # Load label images
            image_c1 = tifffile.imread(filepath_c1)
            image_c2 = tifffile.imread(filepath_c2)
            image_c3 = tifffile.imread(filepath_c3) if filepath_c3 else None

            # Debugging: Check if images are identical (possible file selection error)
            if image_c3 is not None and np.array_equal(image_c2, image_c3):
                print(
                    "WARNING: Channel 2 and Channel 3 contain IDENTICAL data!"
                )
                print(f"  C2 file: {os.path.basename(filepath_c2)}")
                print(f"  C3 file: {os.path.basename(filepath_c3)}")
                print(
                    "  This likely indicates the same file was selected for both channels."
                )

            # Ensure all images have the same shape
            if image_c1.shape != image_c2.shape:
                raise ValueError(
                    f"Image shapes don't match: {image_c1.shape} vs {image_c2.shape}"
                )
            if filepath_c3 and image_c1.shape != image_c3.shape:
                raise ValueError(
                    f"Image shapes don't match: {image_c1.shape} vs {image_c3.shape}"
                )

            # Get base filename for the output
            base_filename = os.path.basename(filepath_c1)

            # Process colocalization
            results = self.process_colocalization(
                base_filename, image_c1, image_c2, image_c3
            )

            # Generate output image if needed
            if self.output_folder:
                self.save_output_image(results, file_pair)

            return results

        except (Exception, ValueError) as e:
            import traceback

            traceback.print_exc()
            raise ValueError(f"Error processing {file_pair}: {str(e)}") from e

    def process_colocalization(
        self, filename, image_c1, image_c2, image_c3=None
    ):
        """Process colocalization between channels"""
        # Convert semantic labels to instance labels if requested
        if (
            self.convert_to_instances_c2
            and self.channel2_is_labels
            and image_c2 is not None
        ):
            image_c2 = convert_semantic_to_instance_labels(image_c2)

        if (
            self.convert_to_instances_c3
            and self.channel3_is_labels
            and image_c3 is not None
        ):
            image_c3 = convert_semantic_to_instance_labels(image_c3)

        # Get unique label IDs in image_c1
        label_ids = self.get_nonzero_labels(image_c1)

        # Pre-calculate sizes for image_c1 if needed
        roi_sizes = {}
        if self.get_sizes:
            roi_sizes = self.calculate_all_rois_size(image_c1)

        # Handle intensity images for channel 2 and 3
        image_c2_intensity = None
        image_c3_intensity = None

        if not self.channel2_is_labels:
            image_c2_intensity = image_c2

        if image_c3 is not None and not self.channel3_is_labels:
            image_c3_intensity = image_c3

        # Process each label
        csv_rows = []
        results = []

        # Restrict each label's work to its own bounding box.  Every statistic
        # below is local to the ROI, so a full-array `image_c1 == label_id`
        # scan per label made this O(labels x voxels) — thousands of passes
        # over a whole-slide image. find_objects gets every box in one pass.
        bboxes = None
        if np.issubdtype(image_c1.dtype, np.integer):
            from scipy.ndimage import find_objects

            bboxes = find_objects(image_c1)

        def _crop(array, window):
            if array is None or window is None:
                return array
            return array[window]

        for label_id in label_ids:
            window = None
            if bboxes is not None and 0 < label_id <= len(bboxes):
                window = bboxes[label_id - 1]
                if window is None:
                    continue  # label absent from the image

            row_or_rows = self.process_single_roi(
                filename,
                label_id,
                _crop(image_c1, window),
                _crop(image_c2, window),
                _crop(image_c3, window),
                roi_sizes,
                _crop(image_c2_intensity, window),
                _crop(image_c3_intensity, window),
            )

            # Check if we got multiple rows (individual mode) or single row
            if len(row_or_rows) == 0:
                # No rows returned (e.g., no C2 labels in this C1 ROI in individual mode)
                continue
            elif isinstance(row_or_rows[0], list):
                # Multiple rows returned (one per c2 label)
                for row in row_or_rows:
                    csv_rows.append(row)
                    # For individual mode, skip creating result_dict (simplified visualization)
                continue
            else:
                # Single row returned
                row = row_or_rows
                csv_rows.append(row)

            # Extract results as dictionary (only for non-individual mode).
            # The row layout up to this point depends on channel2_is_labels
            # exactly as process_single_roi built it: a single count column
            # when ch2 is labels, or four intensity-stat columns otherwise
            # (and, when get_sizes, an extra ch2 size column only in the
            # labels case) -- so the starting offset must branch the same
            # way, or every column read from here on lands one or more
            # slots away from the value its key claims to hold.
            if self.channel2_is_labels:
                result_dict = {
                    "label_id": label_id,
                    "ch2_in_ch1_count": row[2],
                }
                idx = 3
                if self.get_sizes:
                    result_dict["ch1_size"] = row[idx]
                    result_dict["ch2_in_ch1_size"] = row[idx + 1]
                    idx += 2
            else:
                result_dict = {
                    "label_id": label_id,
                    "ch2_in_ch1_mean": row[2],
                    "ch2_in_ch1_median": row[3],
                    "ch2_in_ch1_std": row[4],
                    "ch2_in_ch1_max": row[5],
                }
                idx = 6
                if self.get_sizes:
                    result_dict["ch1_size"] = row[idx]
                    idx += 1

            if image_c3 is not None:
                # Map CSV row columns to result_dict depending on channel modes
                if self.channel2_is_labels and self.channel3_is_labels:
                    # Both ch2 and ch3 are labels: two counts (in c2 & not in c2)
                    result_dict["ch3_in_ch2_in_ch1_count"] = row[idx]
                    result_dict["ch3_not_in_ch2_but_in_ch1_count"] = row[
                        idx + 1
                    ]
                    idx += 2

                    if self.get_sizes:
                        result_dict["ch3_in_ch2_in_ch1_size"] = row[idx]
                        result_dict["ch3_not_in_ch2_but_in_ch1_size"] = row[
                            idx + 1
                        ]
                elif self.channel2_is_labels and not self.channel3_is_labels:
                    # ch2 labels, ch3 intensity: many intensity stats were appended
                    # Map the first group of intensity stats to ch3_in_ch2_in_ch1_* keys
                    result_dict["ch3_in_ch2_in_ch1_mean"] = row[idx]
                    result_dict["ch3_in_ch2_in_ch1_median"] = row[idx + 1]
                    result_dict["ch3_in_ch2_in_ch1_std"] = row[idx + 2]
                    result_dict["ch3_in_ch2_in_ch1_max"] = row[idx + 3]
                    result_dict["ch3_not_in_ch2_but_in_ch1_mean"] = row[
                        idx + 4
                    ]
                    result_dict["ch3_not_in_ch2_but_in_ch1_median"] = row[
                        idx + 5
                    ]
                    result_dict["ch3_not_in_ch2_but_in_ch1_std"] = row[idx + 6]
                    result_dict["ch3_not_in_ch2_but_in_ch1_max"] = row[idx + 7]
                    idx += 8

                    # If positive counting (intensity mode) appended extra columns
                    if self.count_positive:
                        result_dict["ch2_in_ch1_positive_for_ch3_count"] = row[
                            idx
                        ]
                        result_dict["ch2_in_ch1_negative_for_ch3_count"] = row[
                            idx + 1
                        ]
                        result_dict["ch2_in_ch1_percent_positive_for_ch3"] = (
                            row[idx + 2]
                        )
                        result_dict["ch3_threshold_used"] = row[idx + 3]
                        idx += 4
                elif not self.channel2_is_labels and self.channel3_is_labels:
                    # ch2 intensity, ch3 labels: single count (ch3 in ch1)
                    result_dict["ch3_in_ch1_count"] = row[idx]
                    idx += 1

                    if self.get_sizes:
                        result_dict["ch3_in_ch1_size"] = row[idx]
                        idx += 1
                else:
                    # Both channels are intensity: map intensity stats
                    result_dict["ch3_in_ch1_mean"] = row[idx]
                    result_dict["ch3_in_ch1_median"] = row[idx + 1]
                    result_dict["ch3_in_ch1_std"] = row[idx + 2]
                    result_dict["ch3_in_ch1_max"] = row[idx + 3]
                    idx += 4

            results.append(result_dict)

        # Create output
        output = {
            "filename": filename,
            "results": results,
            "csv_rows": csv_rows,
        }

        return output

    def process_single_roi(
        self,
        filename,
        label_id,
        image_c1,
        image_c2,
        image_c3,
        roi_sizes,
        image_c2_intensity=None,
        image_c3_intensity=None,
    ):
        """Process a single ROI for colocalization analysis.

        Returns:
            list or list of lists: Single row for non-individual mode,
                                  list of rows (one per c2 label) for individual mode
        """
        # Create masks once
        mask_roi = image_c1 == label_id

        # Check if we should create individual rows for each c2 label
        if (
            self.size_method == "individual"
            and self.channel2_is_labels
            and (
                image_c3 is not None
                and not self.channel3_is_labels
                or self.get_sizes
            )
        ):
            # Individual mode: return one row per c2 label
            return self._process_individual_c2_labels(
                filename,
                label_id,
                image_c1,
                image_c2,
                image_c3,
                roi_sizes,
                mask_roi,
                image_c2_intensity,
                image_c3_intensity,
            )

        # Build the result row
        row = [filename, int(label_id)]

        # Handle Channel 2 based on whether it's labels or intensity
        if self.channel2_is_labels:
            mask_c2 = image_c2 != 0
            # Calculate counts
            c2_in_c1_count = self.count_unique_nonzero(
                image_c2, mask_roi & mask_c2
            )
            row.append(c2_in_c1_count)
        else:
            # Channel 2 is intensity - calculate intensity statistics
            intensity_img = (
                image_c2_intensity
                if image_c2_intensity is not None
                else image_c2
            )
            stats_c2 = self.calculate_intensity_stats(intensity_img, mask_roi)
            row.extend(
                [
                    stats_c2["mean"],
                    stats_c2["median"],
                    stats_c2["std"],
                    stats_c2["max"],
                ]
            )

        # Add size information if requested
        if self.get_sizes:
            size = roi_sizes.get(int(label_id), 0)
            row.append(size)

            if self.channel2_is_labels:
                # Calculate aggregate size (non-individual mode handles this)
                c2_in_c1_size = self.calculate_coloc_size(
                    image_c1, image_c2, label_id
                )
                row.append(c2_in_c1_size)

        # Handle third channel if present
        if image_c3 is not None:
            if self.channel2_is_labels and self.channel3_is_labels:
                # Both ch2 and ch3 are labels - original 3-channel label mode
                mask_c2 = image_c2 != 0
                mask_c3 = image_c3 != 0

                # Calculate third channel statistics
                c3_in_c2_in_c1_count = self.count_unique_nonzero(
                    image_c3, mask_roi & mask_c2 & mask_c3
                )
                c3_not_in_c2_but_in_c1_count = self.count_unique_nonzero(
                    image_c3, mask_roi & ~mask_c2 & mask_c3
                )

                row.extend(
                    [c3_in_c2_in_c1_count, c3_not_in_c2_but_in_c1_count]
                )

                # Add size information for third channel if requested
                if self.get_sizes:
                    # Calculate aggregate sizes (non-individual mode)
                    c3_in_c2_in_c1_size = self.calculate_coloc_size(
                        image_c1,
                        image_c2,
                        label_id,
                        mask_c2=True,
                        image_c3=image_c3,
                    )
                    c3_not_in_c2_but_in_c1_size = self.calculate_coloc_size(
                        image_c1,
                        image_c2,
                        label_id,
                        mask_c2=False,
                        image_c3=image_c3,
                    )
                    row.extend(
                        [c3_in_c2_in_c1_size, c3_not_in_c2_but_in_c1_size]
                    )

                # Count C2 objects positive for C3 if requested
                if self.count_c2_positive_for_c3:
                    positive_counts = self.count_c2_positive_for_c3_labels(
                        image_c2, image_c3, mask_roi
                    )
                    row.extend(
                        [
                            positive_counts["c2_positive_for_c3_count"],
                            positive_counts["c2_negative_for_c3_count"],
                            positive_counts["c2_percent_positive_for_c3"],
                        ]
                    )
            elif self.channel2_is_labels and not self.channel3_is_labels:
                # Ch2 is labels, Ch3 is intensity
                mask_c2 = image_c2 != 0
                intensity_img = (
                    image_c3_intensity
                    if image_c3_intensity is not None
                    else image_c3
                )

                # Calculate aggregate intensity statistics (non-individual mode)
                # Calculate intensity where c2 is present in c1
                mask_c2_in_c1 = mask_roi & mask_c2
                stats_c2_in_c1 = self.calculate_intensity_stats(
                    intensity_img, mask_c2_in_c1
                )

                # Calculate intensity where c2 is NOT present in c1
                mask_not_c2_in_c1 = mask_roi & ~mask_c2
                stats_not_c2_in_c1 = self.calculate_intensity_stats(
                    intensity_img, mask_not_c2_in_c1
                )

                # Add intensity statistics to row
                row.extend(
                    [
                        stats_c2_in_c1["mean"],
                        stats_c2_in_c1["median"],
                        stats_c2_in_c1["std"],
                        stats_c2_in_c1["max"],
                        stats_not_c2_in_c1["mean"],
                        stats_not_c2_in_c1["median"],
                        stats_not_c2_in_c1["std"],
                        stats_not_c2_in_c1["max"],
                    ]
                )

                # Count positive Channel 2 objects if requested
                if self.count_positive:
                    positive_counts = self.count_positive_objects(
                        image_c2,
                        intensity_img,
                        mask_roi,
                        self.threshold_method,
                        self.threshold_value,
                    )
                    row.extend(
                        [
                            positive_counts["positive_c2_objects"],
                            positive_counts["negative_c2_objects"],
                            positive_counts["percent_positive"],
                            positive_counts["threshold_used"],
                        ]
                    )
            elif not self.channel2_is_labels and self.channel3_is_labels:
                # Ch2 is intensity, Ch3 is labels - count Ch3 objects in Ch1
                mask_c3 = image_c3 != 0
                c3_in_c1_count = self.count_unique_nonzero(
                    image_c3, mask_roi & mask_c3
                )
                row.append(c3_in_c1_count)

                if self.get_sizes:
                    c3_in_c1_size = self.calculate_coloc_size(
                        image_c1, image_c3, label_id
                    )
                    row.append(c3_in_c1_size)
            else:
                # Both Ch2 and Ch3 are intensity - just add Ch3 stats to Ch1 ROIs
                intensity_img = (
                    image_c3_intensity
                    if image_c3_intensity is not None
                    else image_c3
                )
                stats_c3 = self.calculate_intensity_stats(
                    intensity_img, mask_roi
                )
                row.extend(
                    [
                        stats_c3["mean"],
                        stats_c3["median"],
                        stats_c3["std"],
                        stats_c3["max"],
                    ]
                )

        return row

    def save_output_image(self, results, file_pair):
        """Generate and save visualization of colocalization results"""
        if not self.output_folder or not self.save_images:
            return

        try:
            # Load images again to avoid memory issues
            filepath_c1 = file_pair[0]  # Channel 1
            image_c1 = tifffile.imread(filepath_c1)

            # Check if we have channel 2 and 3
            has_c2 = len(file_pair) > 1
            has_c3 = len(file_pair) > 2

            # Create output filename
            channels_str = "_".join(self.channel_names)
            base_name = os.path.splitext(os.path.basename(filepath_c1))[0]
            output_path = os.path.join(
                self.output_folder, f"{base_name}_{channels_str}_coloc.tif"
            )

            # Create a more informative visualization
            # Start with the original first channel labels
            output_image = np.zeros((3,) + image_c1.shape, dtype=np.uint32)

            # First layer: original labels from channel 1 (the assignment
            # already copies — .copy() only added a full-size temporary)
            output_image[0] = image_c1

            def _overlap_layer(label_ids):
                """Channel 1 restricted to *label_ids*, in a single pass.

                The value written under each label is channel 1's own label,
                so np.isin replaces one full-array scan per overlapping ROI.
                """
                if not label_ids:
                    return np.zeros_like(image_c1)
                return np.where(
                    np.isin(image_c1, np.asarray(label_ids)), image_c1, 0
                )

            # Process results to create visualization
            if "results" in results:
                # Second layer: labels that have overlap with channel 2
                if has_c2:
                    output_image[1] = _overlap_layer(
                        [
                            result["label_id"]
                            for result in results["results"]
                            if result["ch2_in_ch1_count"] > 0
                        ]
                    )

                # Third layer: labels that have overlap with channel 3
                if has_c3:
                    output_image[2] = _overlap_layer(
                        [
                            result["label_id"]
                            for result in results["results"]
                            if result.get("ch3_in_ch2_in_ch1_count", 0) > 0
                        ]
                    )

            # Save the visualization output
            tifffile.imwrite(output_path, output_image, compression="zlib")

            # Add the output path to the results
            results["output_path"] = output_path

        except Exception as e:  # noqa: BLE001 - reported; the measurements are still returned
            print(f"Error saving output image: {str(e)}")
            import traceback

            traceback.print_exc()

    # Helper functions
    def get_nonzero_labels(self, image):
        """Get unique, non-zero labels from an image."""
        mask = image != 0
        labels = np.unique(image[mask])
        return [int(x) for x in labels]

    def count_unique_nonzero(self, array, mask):
        """Count unique non-zero values in array where mask is True."""
        unique_vals = np.unique(array[mask])
        count = len(unique_vals)

        # Remove 0 from count if present
        if count > 0 and 0 in unique_vals:
            count -= 1

        return count

    def calculate_all_rois_size(self, image):
        """Calculate sizes of all ROIs in the given image.

        np.bincount does this in a single pass with no full-size copy, unlike
        regionprops on an ``.astype(np.uint32)`` duplicate — which also
        refuses anything with more than 3 dimensions.
        """
        sizes = {}
        try:
            if not image.size:
                return sizes
            areas = np.bincount(image.ravel())
            for label in np.nonzero(areas)[0]:
                if label:
                    sizes[int(label)] = int(areas[label])
        except Exception as e:  # noqa: BLE001 - reported; sizes stay incomplete
            print(f"Error calculating ROI sizes: {str(e)}")
        return sizes

    @staticmethod
    def _labels_in_roi(image_c2, mask_roi):
        """Group the Channel 2 voxels inside an ROI by label, in one pass.

        Returns ``(unique_labels, group_index, roi_selector)``. *roi_selector*
        picks the same voxels out of any other channel
        (``other[mask_roi][roi_selector]``), so every per-label statistic
        becomes a single ``np.bincount`` over *group_index* instead of one
        full-array ``image_c2 == label`` scan per label.
        """
        c2_vals = image_c2[mask_roi]
        fg = c2_vals != 0
        c2_vals = c2_vals[fg]
        if c2_vals.size == 0:
            return (
                np.empty(0, dtype=image_c2.dtype),
                np.empty(0, dtype=np.intp),
                fg,
            )
        uniq, inv = np.unique(c2_vals, return_inverse=True)
        return uniq, np.ravel(inv), fg

    def calculate_coloc_size(
        self, image_c1, image_c2, label_id, mask_c2=None, image_c3=None
    ):
        """Calculate the size of colocalization between channels."""
        # Create mask for current ROI
        mask = image_c1 == int(label_id)

        # Handle mask_c2 parameter
        if mask_c2 is not None:
            if mask_c2:
                # sizes where c2 is present
                mask = mask & (image_c2 != 0)
                target_image = image_c3 if image_c3 is not None else image_c2
            else:
                # sizes where c2 is NOT present
                mask = mask & (image_c2 == 0)
                if image_c3 is None:
                    # If no image_c3, just return count of mask pixels
                    return np.count_nonzero(mask)
                target_image = image_c3
        else:
            target_image = image_c2

        # Calculate size of overlap
        masked_image = target_image * mask
        size = np.count_nonzero(masked_image)

        return int(size)

    def calculate_intensity_stats(self, intensity_image, mask):
        """
        Calculate intensity statistics for a masked region.

        Args:
            intensity_image: Raw intensity image
            mask: Boolean mask defining the region

        Returns:
            dict: Dictionary with mean, median, std, max, min intensity
        """
        # Get intensity values within the mask
        intensity_values = intensity_image[mask]

        if len(intensity_values) == 0:
            return {
                "mean": 0.0,
                "median": 0.0,
                "std": 0.0,
                "max": 0.0,
                "min": 0.0,
            }

        stats = {
            "mean": float(np.mean(intensity_values)),
            "median": float(np.median(intensity_values)),
            "std": float(np.std(intensity_values)),
            "max": float(np.max(intensity_values)),
            "min": float(np.min(intensity_values)),
        }

        return stats

    def _process_individual_c2_labels(
        self,
        filename,
        c1_label_id,
        image_c1,
        image_c2,
        image_c3,
        roi_sizes,
        mask_roi,
        image_c2_intensity,
        image_c3_intensity,
    ):
        """
        Process each C2 label individually, returning one row per C2 label.

        Returns:
            list of lists: One row per C2 label within the C1 ROI
        """
        # One grouped pass over the ROI replaces a full-array
        # `image_c2 == label` scan per Channel 2 object.
        c2_labels, groups, roi_sel = self._labels_in_roi(image_c2, mask_roi)

        if c2_labels.size == 0:
            # No c2 labels in this ROI, return empty list (no rows)
            return []

        n_labels = c2_labels.size
        c2_sizes = np.bincount(groups, minlength=n_labels)

        c3_counts = c3_sizes = None
        c3_stats = None
        if image_c3 is not None:
            c3_vals = image_c3[mask_roi][roi_sel]
            if self.channel3_is_labels:
                nonzero = c3_vals != 0
                c3_sizes = np.bincount(
                    groups,
                    weights=nonzero.astype(np.float64),
                    minlength=n_labels,
                )
                # Distinct (c2 object, c3 label) pairs; counting each object's
                # pairs is the number of unique non-zero C3 labels it contains
                pairs = np.unique(
                    np.stack(
                        (groups[nonzero], c3_vals[nonzero].astype(np.int64)),
                        axis=1,
                    ),
                    axis=0,
                )
                c3_counts = np.bincount(pairs[:, 0], minlength=n_labels)
            else:
                intensity_img = (
                    image_c3_intensity
                    if image_c3_intensity is not None
                    else image_c3
                )
                c3_stats = self._grouped_intensity_stats(
                    intensity_img[mask_roi][roi_sel], groups, n_labels
                )

        rows = []
        c1_size = (
            roi_sizes.get(int(c1_label_id), 0) if self.get_sizes else None
        )

        for index, c2_label in enumerate(c2_labels.tolist()):
            # Start row with filename, c1_label_id, c2_label_id
            row = [filename, int(c1_label_id), int(c2_label)]

            # Add size information if requested
            if self.get_sizes:
                row.append(c1_size)  # C1 ROI size (same for all c2 labels)

                # C2 label size
                row.append(int(c2_sizes[index]))

            # Handle C3 channel based on its type
            if image_c3 is not None:
                if self.channel3_is_labels:
                    # C3 is labels: count unique C3 labels in this C2 label
                    row.append(int(c3_counts[index]))

                    # Add C3 size if requested
                    if self.get_sizes:
                        row.append(int(c3_sizes[index]))
                else:
                    # C3 is intensity: statistics of C3 inside this C2 label
                    row.extend(
                        [
                            c3_stats["mean"][index],
                            c3_stats["median"][index],
                            c3_stats["std"][index],
                        ]
                    )

            rows.append(row)

        return rows

    @staticmethod
    def _grouped_intensity_stats(values, groups, n_groups):
        """Per-group mean/median/std of *values*, grouped by *groups*.

        Sorting once and slicing each group out of the sorted array costs
        O(n log n) for the whole ROI, where masking the image per group cost
        O(groups x voxels).
        """
        values = values.astype(np.float64, copy=False)
        counts = np.bincount(groups, minlength=n_groups)
        sums = np.bincount(groups, weights=values, minlength=n_groups)
        means = np.divide(
            sums, counts, out=np.zeros(n_groups), where=counts > 0
        )

        order = np.argsort(groups, kind="stable")
        ordered = values[order]
        bounds = np.concatenate(([0], np.cumsum(counts)))

        medians = np.zeros(n_groups)
        stds = np.zeros(n_groups)
        for index in range(n_groups):
            block = ordered[bounds[index] : bounds[index + 1]]
            if block.size:
                medians[index] = np.median(block)
                stds[index] = np.std(block)

        return {
            "mean": means.tolist(),
            "median": medians.tolist(),
            "std": stds.tolist(),
        }

    def calculate_individual_c2_intensities(
        self, image_c2, intensity_c3, mask_roi
    ):
        """
        Calculate individual Channel 3 intensity values for each Channel 2 label.

        Args:
            image_c2: Label image of Channel 2 (e.g., nuclei)
            intensity_c3: Intensity image of Channel 3
            mask_roi: Boolean mask for the ROI from Channel 1

        Returns:
            dict: Dictionary mapping c2_label_id -> intensity value (mean of c3 in that c2 label)
        """
        c2_labels, groups, roi_sel = self._labels_in_roi(image_c2, mask_roi)
        if c2_labels.size == 0:
            return {}

        values = intensity_c3[mask_roi][roi_sel].astype(np.float64)
        counts = np.bincount(groups, minlength=c2_labels.size)
        sums = np.bincount(groups, weights=values, minlength=c2_labels.size)
        means = sums / counts  # every group holds at least one voxel

        return {
            int(label): float(mean)
            for label, mean in zip(c2_labels.tolist(), means.tolist(), strict=False)
        }

    def calculate_individual_c2_sizes(self, image_c2, mask_roi, image_c3=None):
        """
        Calculate individual sizes for each Channel 2 label within the ROI.

        Args:
            image_c2: Label image of Channel 2
            mask_roi: Boolean mask for the ROI from Channel 1
            image_c3: Optional Channel 3 image (if provided, calculate c3 size within each c2 label)

        Returns:
            dict: Dictionary mapping c2_label_id -> size (pixel count)
        """
        c2_labels, groups, roi_sel = self._labels_in_roi(image_c2, mask_roi)
        if c2_labels.size == 0:
            return {}

        if image_c3 is not None:
            # Voxels of this c2 label that also carry a c3 label
            overlap = (image_c3[mask_roi][roi_sel] != 0).astype(np.float64)
            sizes = np.bincount(
                groups, weights=overlap, minlength=c2_labels.size
            )
        else:
            sizes = np.bincount(groups, minlength=c2_labels.size)

        return {
            int(label): int(size)
            for label, size in zip(c2_labels.tolist(), sizes.tolist(), strict=False)
        }

    def count_positive_objects(
        self,
        image_c2,
        intensity_c3,
        mask_roi,
        threshold_method="percentile",
        threshold_value=75.0,
    ):
        """
        Count Channel 2 objects that are positive for Channel 3 signal.

        Args:
            image_c2: Label image of Channel 2 (e.g., nuclei)
            intensity_c3: Intensity image of Channel 3 (e.g., KI67)
            mask_roi: Boolean mask for the ROI from Channel 1
            threshold_method: 'percentile' or 'absolute'
            threshold_value: Threshold value (0-100 for percentile, or absolute intensity)

        Returns:
            dict: Dictionary with counts and threshold info
        """
        c2_labels, groups, roi_sel = self._labels_in_roi(image_c2, mask_roi)

        if c2_labels.size == 0:
            return {
                "total_c2_objects": 0,
                "positive_c2_objects": 0,
                "negative_c2_objects": 0,
                "percent_positive": 0.0,
                "threshold_used": 0.0,
            }

        # Channel 3 intensities inside the ROI wherever Channel 2 exists
        intensity_in_c2 = intensity_c3[mask_roi][roi_sel].astype(np.float64)

        # Calculate threshold
        if threshold_method == "percentile":
            threshold = float(
                np.percentile(intensity_in_c2, threshold_value)
            )
        else:  # absolute
            threshold = threshold_value

        # Count positive objects
        counts = np.bincount(groups, minlength=c2_labels.size)
        sums = np.bincount(
            groups, weights=intensity_in_c2, minlength=c2_labels.size
        )
        positive_count = int(np.count_nonzero(sums / counts >= threshold))

        total_count = int(c2_labels.size)
        negative_count = total_count - positive_count
        percent_positive = (
            (positive_count / total_count * 100) if total_count > 0 else 0.0
        )

        return {
            "total_c2_objects": total_count,
            "positive_c2_objects": positive_count,
            "negative_c2_objects": negative_count,
            "percent_positive": percent_positive,
            "threshold_used": threshold,
        }

    def count_c2_positive_for_c3_labels(self, image_c2, image_c3, mask_roi):
        """
        Count Channel 2 objects that contain at least one Channel 3 object (label-based).

        Args:
            image_c2: Label image of Channel 2 (e.g., nuclei)
            image_c3: Label image of Channel 3 (e.g., Ki67 spots)
            mask_roi: Boolean mask for the ROI from Channel 1

        Returns:
            dict: Dictionary with positive/negative counts and percentage
        """
        c2_labels, groups, roi_sel = self._labels_in_roi(image_c2, mask_roi)

        if c2_labels.size == 0:
            return {
                "total_c2_objects": 0,
                "c2_positive_for_c3_count": 0,
                "c2_negative_for_c3_count": 0,
                "c2_percent_positive_for_c3": 0.0,
            }

        # Count how many C2 objects contain at least one C3 voxel
        has_c3 = (image_c3[mask_roi][roi_sel] != 0).astype(np.float64)
        overlaps = np.bincount(
            groups, weights=has_c3, minlength=c2_labels.size
        )
        positive_count = int(np.count_nonzero(overlaps))

        total_count = int(c2_labels.size)
        negative_count = total_count - positive_count
        percent_positive = (
            (positive_count / total_count * 100) if total_count > 0 else 0.0
        )

        return {
            "total_c2_objects": total_count,
            "c2_positive_for_c3_count": positive_count,
            "c2_negative_for_c3_count": negative_count,
            "c2_percent_positive_for_c3": percent_positive,
        }

    def stop(self):
        """Request worker to stop processing"""
        self.stop_requested = True


class ColocalizationResultsWidget(QWidget):
    """Widget to display colocalization results"""

    def __init__(self, viewer, channel_names):
        super().__init__()
        self.viewer = viewer
        self.channel_names = channel_names
        self.file_results = {}  # Store results by filename

        # Create layout
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        # Add information label at top
        info_label = QLabel(
            "Click on a result to view it in the viewer. For more detailed results please check the generated CSV file."
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("font-style: italic;")
        self.layout.addWidget(info_label)

        # Create results table
        self.table = QTableWidget()
        self.table.setColumnCount(2)  # Just two columns
        self.table.setHorizontalHeaderLabels(["Identifier", "Coloc Count"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.cellClicked.connect(
            self.on_table_clicked
        )  # Connect cell click event
        self.layout.addWidget(self.table)

        # Add explanation for coloc count
        count_explanation = QLabel(
            "Coloc Count: Number of objects with colocalization"
        )
        count_explanation.setStyleSheet("font-style: italic;")
        self.layout.addWidget(count_explanation)

    def add_result(self, result):
        """Add a result to the table."""
        filename = result["filename"]
        self.file_results[filename] = result

        # Add to table
        row = self.table.rowCount()
        self.table.insertRow(row)

        # Use the common substring as the identifier
        identifier = result.get("common_substring", filename)
        id_item = QTableWidgetItem(identifier)
        id_item.setToolTip(filename)  # Show full filename on hover
        id_item.setData(Qt.UserRole, filename)  # Store for reference
        self.table.setItem(row, 0, id_item)

        # Label count for colocalization
        if "csv_rows" in result and result["csv_rows"]:
            ch2_in_ch1_counts = [r[2] for r in result["csv_rows"]]
            total_coloc = sum(1 for c in ch2_in_ch1_counts if c > 0)
            count_item = QTableWidgetItem(f"{total_coloc} ")
        else:
            count_item = QTableWidgetItem("0 ")
        self.table.setItem(row, 1, count_item)

        # If there's an output file, store it with the row
        if "output_path" in result:
            # Store output path as data in all cells
            for col in range(2):
                item = self.table.item(row, col)
                if item:
                    item.setData(Qt.UserRole + 1, result["output_path"])

    def _extract_identifier(self, filename):
        """
        Extract the identifier for the given filename.

        This method assumes that the longest common substring (used as the key in
        `group_files_by_common_substring`) is already available in the results.
        """
        # Check if the filename exists in the results
        if filename in self.file_results:
            # Use the common substring (key) as the identifier
            return self.file_results[filename].get(
                "common_substring", filename
            )

        # Fallback to the base filename if no common substring is available
        return os.path.splitext(os.path.basename(filename))[0]

    def on_table_clicked(self, row, column):
        """Handle clicking on a table cell"""
        # Get the filename from the row
        filename_item = self.table.item(row, 0)
        if not filename_item:
            return

        filename = filename_item.data(Qt.UserRole)
        if filename not in self.file_results:
            return

        # Get the result object
        # result = self.file_results[filename]

        # Get output path if available (stored in UserRole+1)
        item = self.table.item(row, column)
        output_path = item.data(Qt.UserRole + 1) if item else None

        # Display result visualization
        if output_path and os.path.exists(output_path):
            # Clear existing layers
            self.viewer.layers.clear()

            # Load and display the visualization
            try:
                image = tifffile.imread(output_path)
                self.viewer.add_labels(
                    image,
                    name=f"Colocalization: {os.path.basename(output_path)}",
                )
                self.viewer.status = (
                    f"Loaded visualization for {os.path.basename(filename)}"
                )
            except Exception as e:  # noqa: BLE001 - shown to the user in the viewer status
                self.viewer.status = f"Error loading visualization: {str(e)}"
        else:
            self.viewer.status = "No visualization available for this result"


class ColocalizationAnalysisWidget(QWidget):
    """
    Widget for ROI colocalization analysis
    """

    def __init__(
        self, viewer: Viewer, channel_folders=None, channel_patterns=None
    ):
        super().__init__()
        self.viewer = viewer
        self.channel_folders = channel_folders or []
        self.channel_patterns = channel_patterns or []
        self.file_pairs = []  # Will hold matched files for analysis
        self.file_results = {}  # Store results by filename
        self.worker = None
        self._workflow = None

        # Ensure default channel names are set
        self.channel_names = ["CH1", "CH2", "CH3"][
            : len(self.channel_folders) or 3
        ]

        # Create main layout
        layout = QVBoxLayout()
        self.setLayout(layout)

        # Channel selection section
        # channels_layout = QFormLayout()

        # Channel 1 (primary/reference channel)
        self.ch1_label = QLabel("Channel 1 (Reference):")
        self.ch1_folder = QLineEdit()
        self.ch1_pattern = QLineEdit()
        self.ch1_pattern.setPlaceholderText("*_labels.tif")
        self.ch1_pattern.setToolTip(
            "Glob pattern for matching files. Wildcards:\n"
            "* = any characters (e.g., *_labels.tif)\n"
            "? = single character (e.g., *_labels?.tif)\n"
            "[seq] = character in sequence (e.g., *_labels[0-9]*.tif for _labels1, _labels23, etc.)"
        )
        self.ch1_browse = QPushButton("Browse...")
        self.ch1_browse.clicked.connect(lambda: self.browse_folder(0))

        ch1_layout = QHBoxLayout()
        ch1_layout.addWidget(self.ch1_label)
        ch1_layout.addWidget(self.ch1_folder)
        ch1_layout.addWidget(self.ch1_pattern)
        ch1_layout.addWidget(self.ch1_browse)
        layout.addLayout(ch1_layout)

        # Channel 2
        self.ch2_label = QLabel("Channel 2:")
        self.ch2_folder = QLineEdit()
        self.ch2_pattern = QLineEdit()
        self.ch2_pattern.setPlaceholderText("*_labels.tif")
        self.ch2_pattern.setToolTip(
            "Glob pattern for matching files. Wildcards:\n"
            "* = any characters (e.g., *_labels.tif)\n"
            "? = single character (e.g., *_labels?.tif)\n"
            "[seq] = character in sequence (e.g., *_labels[0-9]*.tif for _labels1, _labels23, etc.)"
        )
        self.ch2_browse = QPushButton("Browse...")
        self.ch2_browse.clicked.connect(lambda: self.browse_folder(1))

        ch2_layout = QHBoxLayout()
        ch2_layout.addWidget(self.ch2_label)
        ch2_layout.addWidget(self.ch2_folder)
        ch2_layout.addWidget(self.ch2_pattern)
        ch2_layout.addWidget(self.ch2_browse)
        layout.addLayout(ch2_layout)

        # Channel 3 (optional)
        self.ch3_label = QLabel("Channel 3 (Optional):")
        self.ch3_folder = QLineEdit()
        self.ch3_folder.textChanged.connect(lambda: self.update_ch3_controls())
        self.ch3_pattern = QLineEdit()
        self.ch3_pattern.setPlaceholderText("*_labels.tif")
        self.ch3_pattern.setToolTip(
            "Glob pattern for matching files. Wildcards:\n"
            "* = any characters (e.g., *_labels.tif or *.tif for intensity)\n"
            "? = single character (e.g., *_labels?.tif)\n"
            "[seq] = character in sequence (e.g., *_labels[0-9]*.tif for _labels1, _labels23, etc.)"
        )
        self.ch3_browse = QPushButton("Browse...")
        self.ch3_browse.clicked.connect(lambda: self.browse_folder(2))

        ch3_layout = QHBoxLayout()
        ch3_layout.addWidget(self.ch3_label)
        ch3_layout.addWidget(self.ch3_folder)
        ch3_layout.addWidget(self.ch3_pattern)
        ch3_layout.addWidget(self.ch3_browse)
        layout.addLayout(ch3_layout)

        # Analysis options
        options_layout = QFormLayout()

        # Get sizes option
        self.get_sizes_checkbox = QCheckBox("Calculate Region Sizes")
        self.get_sizes_checkbox.toggled.connect(self._on_get_sizes_changed)
        options_layout.addRow(self.get_sizes_checkbox)

        # Save images option
        self.save_images_checkbox = QCheckBox("Save Output Images")
        self.save_images_checkbox.setChecked(
            False
        )  # Default to not saving images
        self.save_images_checkbox.setToolTip(
            "Save visualization images showing colocalization results.\n"
            "Uncheck to only generate CSV output (faster)."
        )
        options_layout.addRow(self.save_images_checkbox)

        # Size calculation method
        self.size_method_layout = QHBoxLayout()
        self.size_method_label = QLabel("Size Calculation Method:")
        self.size_method_median = QCheckBox("Median")
        self.size_method_median.setChecked(True)
        self.size_method_median.setToolTip(
            "Aggregate mode: One row per C1 ROI\n"
            "Size = median size of C2 objects in this C1 ROI"
        )
        self.size_method_sum = QCheckBox("Sum")
        self.size_method_sum.setToolTip(
            "Aggregate mode: One row per C1 ROI\n"
            "Size = total size of all C2 objects in this C1 ROI"
        )
        self.size_method_individual = QCheckBox("Individual")
        self.size_method_individual.setToolTip(
            "Individual mode: One row per C2 object (not per C1 ROI)\n"
            "Each C2 label gets its own row with individual stats.\n"
            "\n"
            "Note: Positive counting is disabled in Individual mode.\n"
            "You get per-object C3 mean/median/std values instead."
        )

        # Connect to make them mutually exclusive
        self.size_method_median.toggled.connect(
            lambda checked: (
                self._update_size_method_checkboxes("median", checked)
                if checked
                else None
            )
        )
        self.size_method_sum.toggled.connect(
            lambda checked: (
                self._update_size_method_checkboxes("sum", checked)
                if checked
                else None
            )
        )
        self.size_method_individual.toggled.connect(
            lambda checked: (
                self._update_size_method_checkboxes("individual", checked)
                if checked
                else None
            )
        )

        self.size_method_layout.addWidget(self.size_method_label)
        self.size_method_layout.addWidget(self.size_method_median)
        self.size_method_layout.addWidget(self.size_method_sum)
        self.size_method_layout.addWidget(self.size_method_individual)
        options_layout.addRow(self.size_method_layout)

        # Initially disable size method controls
        self._update_size_method_controls_state()

        # Channel 2 mode selection
        self.ch2_is_labels_checkbox = QCheckBox(
            "Channel 2 is Labels (uncheck for intensity)"
        )
        self.ch2_is_labels_checkbox.setChecked(True)
        self.ch2_is_labels_checkbox.setToolTip(
            "Check: C2 contains labeled objects (e.g., nuclei segmentation)\n"
            "  → Counts C2 objects in C1 ROIs\n"
            "\n"
            "Uncheck: C2 contains intensity values (e.g., fluorescence)\n"
            "  → Calculates C2 intensity statistics in C1 ROIs"
        )
        self.ch2_is_labels_checkbox.toggled.connect(self.on_ch2_mode_changed)
        options_layout.addRow(self.ch2_is_labels_checkbox)

        # Channel 3 mode selection
        self.ch3_is_labels_checkbox = QCheckBox(
            "Channel 3 is Labels (uncheck for intensity)"
        )
        self.ch3_is_labels_checkbox.setChecked(True)
        self.ch3_is_labels_checkbox.setEnabled(
            False
        )  # Disabled until ch3 folder is set
        self.ch3_is_labels_checkbox.setToolTip(
            "COMMON MODES:\n"
            "\n"
            "C2=Labels + C3=Intensity (UNCHECKED):\n"
            "  → Measures C3 intensity within C2 objects\n"
            "  → Also measures C3 where C2 doesn't exist\n"
            "  → Use Individual mode for per-C2-object stats\n"
            "  → Use Aggregate + Count Positive to threshold C2 objects\n"
            "\n"
            "C2=Labels + C3=Labels (CHECKED):\n"
            "  → Counts C3 objects within C2 objects\n"
            "  → Counts C3 objects outside C2 but in C1\n"
            "\n"
            "C2=Intensity + C3=Intensity (UNCHECKED):\n"
            "  → Measures both C2 and C3 intensity in C1 ROIs"
        )
        self.ch3_is_labels_checkbox.toggled.connect(self.on_ch3_mode_changed)
        options_layout.addRow(self.ch3_is_labels_checkbox)

        # Semantic to instance label conversion options
        self.convert_c2_checkbox = QCheckBox(
            "Convert C2 Semantic to Instance Labels"
        )
        self.convert_c2_checkbox.setChecked(False)
        self.convert_c2_checkbox.setToolTip(
            "Enable if C2 contains semantic labels (all objects have same value).\n"
            "This will find connected components and assign unique labels to each object."
        )
        options_layout.addRow(self.convert_c2_checkbox)

        self.convert_c3_checkbox = QCheckBox(
            "Convert C3 Semantic to Instance Labels"
        )
        self.convert_c3_checkbox.setChecked(False)
        self.convert_c3_checkbox.setToolTip(
            "Enable if C3 contains semantic labels (all objects have same value).\n"
            "This will find connected components and assign unique labels to each object."
        )
        self.convert_c3_checkbox.setEnabled(
            False
        )  # Disabled until ch3 folder is set
        options_layout.addRow(self.convert_c3_checkbox)

        # Count C2 positive for C3 (both labels)
        self.count_c2_positive_checkbox = QCheckBox(
            "Count C2 Objects Positive for C3 (both labels)"
        )
        self.count_c2_positive_checkbox.setChecked(False)
        self.count_c2_positive_checkbox.setEnabled(False)
        self.count_c2_positive_checkbox.setToolTip(
            "When both C2 and C3 are labels, count how many C2 objects contain\n"
            "at least one C3 object (binary: positive/negative per C2 object)."
        )
        self.ch3_is_labels_checkbox.toggled.connect(
            self.update_c2_positive_state
        )
        self.ch2_is_labels_checkbox.toggled.connect(
            self.update_c2_positive_state
        )
        options_layout.addRow(self.count_c2_positive_checkbox)

        # Positive counting option (only for intensity mode)
        self.count_positive_checkbox = QCheckBox(
            "Count Positive C2 Objects (Aggregate mode only)"
        )
        self.count_positive_checkbox.setEnabled(False)  # Disabled initially
        self.count_positive_checkbox.setToolTip(
            "Available when: C2 is labels AND C3 is intensity AND aggregate mode\n"
            "\n"
            "Counts how many C2 objects are 'positive' for C3 signal based on\n"
            "mean C3 intensity within each C2 object vs. threshold.\n"
            "\n"
            "Outputs: positive_count, negative_count, percent_positive, threshold\n"
            "\n"
            "Note: Individual mode provides per-object C3 stats instead of counts."
        )
        self.count_positive_checkbox.toggled.connect(
            self.on_count_positive_changed
        )
        options_layout.addRow(self.count_positive_checkbox)

        # Threshold method selection
        self.threshold_layout = QHBoxLayout()
        self.threshold_label = QLabel("Threshold Method:")
        self.threshold_percentile = QCheckBox("Percentile")
        self.threshold_percentile.setChecked(True)
        self.threshold_absolute = QCheckBox("Absolute")
        self.threshold_percentile.setEnabled(False)
        self.threshold_absolute.setEnabled(False)

        # Connect to make them mutually exclusive
        self.threshold_percentile.toggled.connect(
            lambda checked: (
                self.threshold_absolute.setChecked(not checked)
                if checked
                else None
            )
        )
        self.threshold_absolute.toggled.connect(
            lambda checked: (
                self.threshold_percentile.setChecked(not checked)
                if checked
                else None
            )
        )

        self.threshold_layout.addWidget(self.threshold_label)
        self.threshold_layout.addWidget(self.threshold_percentile)
        self.threshold_layout.addWidget(self.threshold_absolute)
        options_layout.addRow(self.threshold_layout)

        # Threshold value input
        self.threshold_value_layout = QHBoxLayout()
        self.threshold_value_label = QLabel("Threshold Value:")
        self.threshold_value_input = QLineEdit("75.0")
        self.threshold_value_input.setPlaceholderText(
            "e.g., 75 for 75th percentile"
        )
        self.threshold_value_input.setEnabled(False)
        self.threshold_value_layout.addWidget(self.threshold_value_label)
        self.threshold_value_layout.addWidget(self.threshold_value_input)
        options_layout.addRow(self.threshold_value_layout)

        layout.addLayout(options_layout)

        # Output folder selection
        output_layout = QHBoxLayout()
        output_label = QLabel("Output Folder:")
        self.output_folder = QLineEdit()
        output_browse = QPushButton("Browse...")
        output_browse.clicked.connect(self.browse_output)

        output_layout.addWidget(output_label)
        output_layout.addWidget(self.output_folder)
        output_layout.addWidget(output_browse)
        layout.addLayout(output_layout)

        # Thread count selector
        thread_layout = QHBoxLayout()
        thread_label = QLabel("Number of threads:")
        thread_layout.addWidget(thread_label)

        self.thread_count = QSpinBox()
        self.thread_count.setMinimum(1)
        self.thread_count.setMaximum(os.cpu_count() or 4)
        self.thread_count.setValue(max(1, (os.cpu_count() or 4) - 1))
        thread_layout.addWidget(self.thread_count)

        layout.addLayout(thread_layout)

        # Find matching files button
        find_button = QPushButton("Find Matching Files")
        find_button.clicked.connect(self.find_matching_files)
        layout.addWidget(find_button)

        # Match results label
        self.match_label = QLabel("No files matched yet")
        layout.addWidget(self.match_label)

        # Progress bar (hidden initially)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # Start/cancel buttons
        button_layout = QHBoxLayout()

        self.analyze_button = QPushButton("Start Colocalization Analysis")
        self.analyze_button.clicked.connect(self.start_analysis)
        self.analyze_button.setEnabled(False)  # Disabled until files are found

        self.cancel_button = QPushButton("Cancel Analysis")
        self.cancel_button.clicked.connect(self.cancel_analysis)
        self.cancel_button.setEnabled(False)  # Disabled initially

        button_layout.addWidget(self.analyze_button)
        button_layout.addWidget(self.cancel_button)
        layout.addLayout(button_layout)

        # Status label
        self.status_label = QLabel("")
        layout.addWidget(self.status_label)

        # Results widget (will be created when needed)
        self.results_widget = None

        # Fill in values if provided
        if self.channel_folders:
            if len(self.channel_folders) > 0:
                self.ch1_folder.setText(self.channel_folders[0])
            if len(self.channel_folders) > 1:
                self.ch2_folder.setText(self.channel_folders[1])
            if len(self.channel_folders) > 2:
                self.ch3_folder.setText(self.channel_folders[2])

        if self.channel_patterns:
            if len(self.channel_patterns) > 0:
                self.ch1_pattern.setText(self.channel_patterns[0])
            if len(self.channel_patterns) > 1:
                self.ch2_pattern.setText(self.channel_patterns[1])
            if len(self.channel_patterns) > 2:
                self.ch3_pattern.setText(self.channel_patterns[2])

    def browse_folder(self, channel_index):
        """Browse for a channel folder"""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Channel Folder",
            os.path.expanduser("~"),
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks,
        )
        if folder:
            if channel_index == 0:
                self.ch1_folder.setText(folder)
            elif channel_index == 1:
                self.ch2_folder.setText(folder)
            elif channel_index == 2:
                self.ch3_folder.setText(folder)
                # Enable ch3 checkbox when folder is set
                self.update_ch3_controls()

    def update_ch3_controls(self):
        """Enable/disable channel 3 controls based on whether folder is set"""
        ch3_folder = self.ch3_folder.text().strip()
        # Expand user path (~/...) and normalize the path
        if ch3_folder:
            ch3_folder = os.path.expanduser(ch3_folder)
            ch3_folder = os.path.abspath(ch3_folder)
        has_ch3 = bool(ch3_folder and os.path.isdir(ch3_folder))

        # Enable/disable ch3 checkbox
        self.ch3_is_labels_checkbox.setEnabled(has_ch3)

        # Enable/disable ch3 semantic conversion checkbox
        self.convert_c3_checkbox.setEnabled(has_ch3)

        # Update positive counting state based on ch3 availability
        self.update_positive_counting_state()
        self.update_c2_positive_state()

    def browse_output(self):
        """Browse for output folder"""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Output Folder",
            os.path.expanduser("~"),
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks,
        )
        if folder:
            self.output_folder.setText(folder)

    def _update_size_method_checkboxes(self, selected, checked):
        """Make size method checkboxes mutually exclusive"""
        if not checked:
            return
        if selected == "median":
            self.size_method_sum.setChecked(False)
            self.size_method_individual.setChecked(False)
        elif selected == "sum":
            self.size_method_median.setChecked(False)
            self.size_method_individual.setChecked(False)
        elif selected == "individual":
            self.size_method_median.setChecked(False)
            self.size_method_sum.setChecked(False)

    def _on_get_sizes_changed(self, checked):
        """Enable/disable size method controls based on get_sizes checkbox"""
        self._update_size_method_controls_state()

    def _update_size_method_controls_state(self):
        """Update the enabled state of size method controls"""
        enabled = self.get_sizes_checkbox.isChecked()
        self.size_method_label.setEnabled(enabled)
        self.size_method_median.setEnabled(enabled)
        self.size_method_sum.setEnabled(enabled)
        self.size_method_individual.setEnabled(enabled)

    def on_ch2_mode_changed(self, checked):
        """Handle channel 2 mode change (labels vs intensity)"""
        # When ch2 is intensity, positive counting doesn't apply
        # Positive counting only works when ch2 is labels and ch3 is intensity
        self.update_positive_counting_state()

    def on_ch3_mode_changed(self, checked):
        """Handle channel 3 mode change (labels vs intensity)"""
        # Enable/disable positive counting based on mode
        # Positive counting only available when ch2 is labels and ch3 is intensity
        self.update_positive_counting_state()

    def update_positive_counting_state(self):
        """Update the state of positive counting controls based on ch2 and ch3 modes"""
        # Positive counting only works when ch2 is labels and ch3 is intensity
        ch2_is_labels = self.ch2_is_labels_checkbox.isChecked()
        ch3_is_labels = self.ch3_is_labels_checkbox.isChecked()

        # Enable positive counting only when ch2 is labels AND ch3 is intensity
        can_count_positive = ch2_is_labels and not ch3_is_labels
        self.count_positive_checkbox.setEnabled(can_count_positive)

        if not can_count_positive:
            # Disable positive counting if conditions aren't met
            self.count_positive_checkbox.setChecked(False)

    def on_count_positive_changed(self, checked):
        """Handle positive counting checkbox change"""
        # Enable/disable threshold controls
        self.threshold_percentile.setEnabled(checked)
        self.threshold_absolute.setEnabled(checked)
        self.threshold_value_input.setEnabled(checked)

    def update_c2_positive_state(self):
        """Update the state of C2 positive for C3 counting based on ch2 and ch3 modes"""
        # Get folder and mode states
        ch3_folder = self.ch3_folder.text().strip()
        has_ch3 = bool(ch3_folder and os.path.isdir(ch3_folder))

        # C2 positive counting only works when BOTH ch2 and ch3 are labels
        ch2_is_labels = self.ch2_is_labels_checkbox.isChecked()
        ch3_is_labels = self.ch3_is_labels_checkbox.isChecked()

        # Enable only when ch3 exists AND both are labels
        can_count_c2_positive = has_ch3 and ch2_is_labels and ch3_is_labels
        self.count_c2_positive_checkbox.setEnabled(can_count_c2_positive)

        if not can_count_c2_positive:
            self.count_c2_positive_checkbox.setChecked(False)

    def find_matching_files(self):
        """Find matching files across channels using the updated grouping function."""
        # Get channel folders and patterns
        ch1_folder = self.ch1_folder.text().strip()
        ch1_pattern = self.ch1_pattern.text().strip() or "*_labels.tif"

        ch2_folder = self.ch2_folder.text().strip()
        ch2_pattern = self.ch2_pattern.text().strip() or "*_labels.tif"

        ch3_folder = self.ch3_folder.text().strip()
        ch3_pattern = self.ch3_pattern.text().strip() or "*_labels.tif"

        # Expand user paths (~/...) and normalize paths
        if ch1_folder:
            ch1_folder = os.path.expanduser(ch1_folder)
            ch1_folder = os.path.abspath(ch1_folder)
        if ch2_folder:
            ch2_folder = os.path.expanduser(ch2_folder)
            ch2_folder = os.path.abspath(ch2_folder)
        if ch3_folder:
            ch3_folder = os.path.expanduser(ch3_folder)
            ch3_folder = os.path.abspath(ch3_folder)

        # Validate required folders
        if not ch1_folder or not os.path.isdir(ch1_folder):
            self.status_label.setText(
                "Channel 1 folder is required and must exist"
            )
            return

        if not ch2_folder or not os.path.isdir(ch2_folder):
            self.status_label.setText(
                "Channel 2 folder is required and must exist"
            )
            return

        # Find files in each folder
        import glob

        ch1_files = sorted(glob.glob(os.path.join(ch1_folder, ch1_pattern)))
        ch2_files = sorted(glob.glob(os.path.join(ch2_folder, ch2_pattern)))

        # Check if files were found
        if not ch1_files:
            self.status_label.setText(
                f"No files matching pattern '{ch1_pattern}' found in Channel 1 folder"
            )
            self.match_label.setText("No matching files found")
            self.analyze_button.setEnabled(False)
            return

        if not ch2_files:
            self.status_label.setText(
                f"No files matching pattern '{ch2_pattern}' found in Channel 2 folder"
            )
            self.match_label.setText("No matching files found")
            self.analyze_button.setEnabled(False)
            return

        # Check if third channel is provided
        use_ch3 = bool(ch3_folder and os.path.isdir(ch3_folder))
        if use_ch3:
            ch3_files = sorted(
                glob.glob(os.path.join(ch3_folder, ch3_pattern))
            )
            if not ch3_files:
                self.status_label.setText(
                    f"No files matching pattern '{ch3_pattern}' found in Channel 3 folder"
                )
                self.match_label.setText("No matching files found")
                self.analyze_button.setEnabled(False)
                return
        else:
            ch3_files = []

        # Prepare file lists for grouping
        file_lists = {
            "CH1": ch1_files,
            "CH2": ch2_files,
        }
        if use_ch3:
            file_lists["CH3"] = ch3_files

        # Group files by common substring
        grouped_files = group_files_by_common_substring(
            file_lists, list(file_lists.keys())
        )

        # Convert grouped files into file pairs/triplets and store the common substring
        self.file_pairs = []
        for common_substring, files in grouped_files.items():
            print(f"Group key (common substring): {common_substring}")
            self.file_pairs.append(tuple(files))
            for file in files:
                # Store the stripped common substring in the results
                self.file_results[file] = {
                    "common_substring": common_substring
                }
                print(f"Stored {file} with group key: {common_substring}")

        # Update status
        if self.file_pairs:
            count = len(self.file_pairs)
            channels = 3 if use_ch3 else 2
            self.match_label.setText(
                f"Found {count} matching file sets across {channels} channels"
            )
            self.analyze_button.setEnabled(True)
            self.status_label.setText("Ready to analyze")
        else:
            self.match_label.setText("No matching files found across channels")
            self.analyze_button.setEnabled(False)
            self.status_label.setText("No files to analyze")

    def start_analysis(self):
        """Start the colocalization analysis"""
        if not self.file_pairs:
            self.status_label.setText("No file pairs to analyze")
            return

        # Get settings
        get_sizes = self.get_sizes_checkbox.isChecked()
        save_images = self.save_images_checkbox.isChecked()

        # Determine size method
        if self.size_method_median.isChecked():
            size_method = "median"
        elif self.size_method_sum.isChecked():
            size_method = "sum"
        elif self.size_method_individual.isChecked():
            size_method = "individual"
        else:
            size_method = "median"  # Default fallback

        output_folder = self.output_folder.text().strip()

        # Get new settings for channel mode and positive counting
        channel2_is_labels = self.ch2_is_labels_checkbox.isChecked()
        channel3_is_labels = self.ch3_is_labels_checkbox.isChecked()
        count_positive = self.count_positive_checkbox.isChecked()
        threshold_method = (
            "percentile"
            if self.threshold_percentile.isChecked()
            else "absolute"
        )

        # Get threshold value
        try:
            threshold_value = float(self.threshold_value_input.text())
        except ValueError:
            threshold_value = 75.0  # Default value
            self.threshold_value_input.setText("75.0")

        # Create output folder if it doesn't exist and is specified
        if output_folder:
            try:
                # Create all necessary directories
                os.makedirs(output_folder, exist_ok=True)

                # Try to create a test file to check write permissions
                test_path = os.path.join(output_folder, ".test_write")
                try:
                    with open(test_path, "w") as f:
                        f.write("test")
                    os.remove(test_path)  # Clean up after test
                except (PermissionError, OSError) as e:
                    self.status_label.setText(
                        f"Cannot write to output folder: {str(e)}"
                    )
                    return

            except (OSError, PermissionError) as e:
                self.status_label.setText(
                    f"Error creating output folder: {str(e)}"
                )
                return

        # Update UI
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.analyze_button.setEnabled(False)
        self.cancel_button.setEnabled(True)

        # Determine actual channel names based on folder names
        # file_pairs contains tuples of (ch1_file, ch2_file) or (ch1_file, ch2_file, ch3_file)
        ch1_folder = self.ch1_folder.text().strip()
        ch2_folder = self.ch2_folder.text().strip()
        ch3_folder = self.ch3_folder.text().strip()

        # Expand paths for consistent handling
        if ch1_folder:
            ch1_folder = os.path.expanduser(ch1_folder)
            ch1_folder = os.path.abspath(ch1_folder)
        if ch2_folder:
            ch2_folder = os.path.expanduser(ch2_folder)
            ch2_folder = os.path.abspath(ch2_folder)
        if ch3_folder:
            ch3_folder = os.path.expanduser(ch3_folder)
            ch3_folder = os.path.abspath(ch3_folder)

        active_channel_names = [
            os.path.basename(ch1_folder) if ch1_folder else "CH1",
            os.path.basename(ch2_folder) if ch2_folder else "CH2",
        ]

        # Only add third channel if it exists
        num_channels = len(self.file_pairs[0]) if self.file_pairs else 2
        if num_channels == 3 and ch3_folder:
            active_channel_names.append(os.path.basename(ch3_folder))

        # Get conversion settings
        convert_to_instances_c2 = self.convert_c2_checkbox.isChecked()
        convert_to_instances_c3 = self.convert_c3_checkbox.isChecked()
        count_c2_positive_for_c3 = self.count_c2_positive_checkbox.isChecked()

        # Create worker thread
        self.worker = ColocalizationWorker(
            self.file_pairs,
            active_channel_names,
            get_sizes,
            size_method,
            output_folder,
            channel2_is_labels,
            channel3_is_labels,
            count_positive,
            threshold_method,
            threshold_value,
            save_images,
            convert_to_instances_c2,
            convert_to_instances_c3,
            count_c2_positive_for_c3,
        )

        # Set thread count
        self.worker.thread_count = self.thread_count.value()

        self._workflow = _ColocalizationRecord(
            self.file_pairs,
            active_channel_names,
            {
                "get_sizes": get_sizes,
                "size_method": size_method,
                "channel2_is_labels": channel2_is_labels,
                "channel3_is_labels": channel3_is_labels,
                "count_positive": count_positive,
                "threshold_method": threshold_method,
                "threshold_value": threshold_value,
                "save_images": save_images,
                "convert_to_instances_c2": convert_to_instances_c2,
                "convert_to_instances_c3": convert_to_instances_c3,
                "count_c2_positive_for_c3": count_c2_positive_for_c3,
            },
            output_folder,
            thread_count=self.thread_count.value(),
            channel_folders=[ch1_folder, ch2_folder]
            + ([ch3_folder] if len(active_channel_names) == 3 else []),
            channel_patterns=[
                self.ch1_pattern.text().strip() or "*_labels.tif",
                self.ch2_pattern.text().strip() or "*_labels.tif",
            ]
            + (
                [self.ch3_pattern.text().strip() or "*_labels.tif"]
                if len(active_channel_names) == 3
                else []
            ),
        )

        # Connect signals
        self.worker.progress_updated.connect(self.update_progress)
        self.worker.file_processed.connect(self.file_processed)
        self.worker.processing_finished.connect(self.processing_finished)
        self.worker.error_occurred.connect(self.processing_error)

        # Start processing
        self.worker.start()

        # Update status
        self.status_label.setText(
            f"Processing {len(self.file_pairs)} file pairs with {self.thread_count.value()} threads"
        )

        # Create results widget if needed
        if not self.results_widget:
            self.results_widget = ColocalizationResultsWidget(
                self.viewer, active_channel_names
            )
            self.viewer.window.add_dock_widget(
                self.results_widget,
                name="Colocalization Results",
                area="right",
            )

    def update_progress(self, value):
        """Update the progress bar"""
        self.progress_bar.setValue(value)

    def file_processed(self, result):
        """Handle a processed file result"""
        if getattr(self, "_workflow", None) is not None:
            self._workflow.add_result(result)
        if self.results_widget:
            self.results_widget.add_result(result)

    def processing_finished(self):
        """Handle processing completion"""
        self._finish_workflow_run("finished")
        # Update UI
        self.progress_bar.setValue(100)
        self.analyze_button.setEnabled(True)
        self.cancel_button.setEnabled(False)

        # Clean up worker - safely
        if self.worker:
            if self.worker.isRunning():
                # This shouldn't happen, but just in case
                self.worker.stop()
                self.worker.wait()
            self.worker = None

        # Update status
        self.status_label.setText("Analysis complete")

        # Hide progress bar after a delay - use QTimer instead of threading
        from qtpy.QtCore import QTimer

        QTimer.singleShot(2000, lambda: self.progress_bar.setVisible(False))

    def processing_error(self, filepath, error_msg):
        """Handle processing errors"""
        if getattr(self, "_workflow", None) is not None:
            self._workflow.add_error(filepath, error_msg)
        print(f"Error processing {filepath}: {error_msg}")
        self.status_label.setText(f"Error: {error_msg}")

    def cancel_analysis(self):
        """Cancel the current processing operation"""
        if self.worker and self.worker.isRunning():
            # Close the run now: a terminated worker never signals the end,
            # and a late processing_finished then finds nothing to write.
            self._finish_workflow_run("cancelled")
            self.worker.stop()
            # Wait for the worker to finish with timeout
            if not self.worker.wait(1000):  # Wait up to 1 second
                # Force termination if it doesn't respond
                self.worker.terminate()
                self.worker.wait()

            # Clear the worker reference
            self.worker = None

            # Update UI
            self.analyze_button.setEnabled(True)
            self.cancel_button.setEnabled(False)
            self.status_label.setText("Analysis cancelled")
            self.progress_bar.setVisible(False)

    def _finish_workflow_run(self, status):
        record = getattr(self, "_workflow", None)
        if record is not None:
            record.finish(status)


# This is the key change: use magic_factory to create a widget that Napari can understand
@magic_factory(call_button="Start ROI Colocalization Analysis")
def roi_colocalization_analyzer(viewer: Viewer):
    """
    Analyze colocalization between ROIs in multiple channel label images.

    This tool helps find and measure overlaps between labeled regions across
    different channels, generating statistics such as overlap counts and sizes.
    """
    # Create the analysis widget
    analysis_widget = ColocalizationAnalysisWidget(viewer)

    # Add to viewer
    viewer.window.add_dock_widget(
        analysis_widget, name="ROI Colocalization Analysis", area="right"
    )

    # Instead of using destroyed signal which doesn't exist,
    # we can use the removed event from napari's dock widget
    def _on_widget_removed(event):
        if hasattr(analysis_widget, "closeEvent"):
            # Call closeEvent to properly clean up
            analysis_widget.closeEvent(None)

    # Make sure we clean up on our own closeEvent as well
    original_close = getattr(analysis_widget, "closeEvent", lambda x: None)

    def enhanced_close_event(event):
        # Make sure worker threads are stopped
        if (
            hasattr(analysis_widget, "worker")
            and analysis_widget.worker
            and analysis_widget.worker.isRunning()
        ):
            analysis_widget._finish_workflow_run("cancelled")
            analysis_widget.worker.stop()
            if not analysis_widget.worker.wait(1000):
                analysis_widget.worker.terminate()
                analysis_widget.worker.wait()
            analysis_widget.worker = None

        # Call original closeEvent
        original_close(event)

    # Replace the closeEvent
    analysis_widget.closeEvent = enhanced_close_event

    return analysis_widget


def replay_colocalization_run(
    run,
    *,
    input_folder=None,
    output_folder=None,
    dry_run=False,
    on_progress=print,
):
    """
    Repeat a recorded colocalization run headless (no viewer, no widget).

    ``input_folder`` / ``output_folder`` override the recorded folders; an
    output folder that was inside the input folder moves with it. File sets
    with a missing file are skipped; when none is left, the recorded channel
    folders are matched again with the recorded patterns. With ``dry_run``
    nothing is written.
    """
    import glob
    import inspect

    from napari_tmidas._workflow_replay import resolve_output_folder

    if run.get("widget") != COLOCALIZATION_WIDGET:
        raise ValueError(
            f"Run {run.get('run_id')} comes from {run.get('widget')!r}, "
            "not the ROI colocalization widget"
        )
    extra = run.get("extra") or {}
    params = dict(run.get("params") or {})
    channel_names = params.pop("channel_names", None)
    in_folder = os.path.abspath(input_folder or run.get("input_folder") or ".")

    def full(path):
        return path if os.path.isabs(path) else os.path.join(in_folder, path)

    pairs = [tuple(full(p) for p in pair) for pair in extra.get("pairs") or []]
    present = [p for p in pairs if all(os.path.exists(f) for f in p)]
    if len(present) < len(pairs):
        on_progress(
            f"Warning: {len(pairs) - len(present)} recorded file set(s) have "
            "missing files and are skipped"
        )
    folders = [full(f) for f in extra.get("channel_folders") or []]
    patterns = extra.get("channel_patterns") or []
    if not present and len(folders) >= 2 and len(patterns) == len(folders):
        file_lists = {
            f"CH{i + 1}": sorted(glob.glob(os.path.join(folder, pattern)))
            for i, (folder, pattern) in enumerate(zip(folders, patterns, strict=False))
        }
        present = [
            tuple(files)
            for files in group_files_by_common_substring(
                file_lists, list(file_lists)
            ).values()
        ]
        on_progress(
            f"Matched the channel folders again: {len(present)} file set(s)"
        )

    accepted = set(inspect.signature(ColocalizationWorker.__init__).parameters)
    for name in list(params):
        if name not in accepted or name in ("file_pairs", "output_folder"):
            on_progress(
                f"Warning: setting {name!r} no longer exists; ignoring the "
                f"recorded value {params.pop(name)!r}"
            )
    if not channel_names:
        channel_names = [
            os.path.basename(os.path.dirname(p)) for p in (present or [()])[0]
        ]
    if output_folder or run.get("output_folder"):
        out_folder = resolve_output_folder(run, in_folder, output_folder)
    else:
        out_folder = None
    threads = run.get("thread_count")

    plan = {
        "run_id": None,
        "replayed_from": run.get("run_id"),
        "params": params,
        "channel_names": channel_names,
        "input_folder": in_folder,
        "files": present,
        "output_folder": out_folder,
    }
    on_progress(
        f"Replay of {run.get('run_id')}: colocalization of "
        f"{len(present)} file set(s) from {in_folder} -> "
        f"{out_folder or 'no output folder (results are only returned)'}"
    )
    if dry_run:
        for key, value in params.items():
            on_progress(f"  {key} = {value!r}")
        return {**plan, "dry_run": True}
    if not present:
        raise FileNotFoundError(f"No complete file sets found in {in_folder}")

    worker = ColocalizationWorker(
        present, channel_names, output_folder=out_folder, **params
    )
    if threads:
        worker.thread_count = int(threads)
    record = _ColocalizationRecord(
        present,
        channel_names,
        params,
        out_folder,
        thread_count=worker.thread_count,
        channel_folders=folders,
        channel_patterns=patterns,
        extra={"replayed_from": run.get("run_id")},
    )
    new_run_id = record.run_id

    def on_result(result):
        record.add_result(result)
        on_progress(f"  done: {result.get('filename')}")

    def on_error(file_pair_text, message):
        record.add_error(file_pair_text, message)
        on_progress(f"  error: {file_pair_text}: {message}")

    worker.file_processed.connect(on_result)
    worker.error_occurred.connect(on_error)
    status = "failed"
    try:
        # Synchronously on this thread; the signals are delivered directly.
        worker.run()
        status = "finished"
    finally:
        record.finish(status)

    on_progress(
        f"Replay finished: {len(record.results)} file set(s), "
        f"{len(record.errors)} error(s)"
    )
    return {
        **plan,
        "run_id": new_run_id,
        "status": status,
        "results": record.results,
        "errors": record.errors,
        "log_path": getattr(record.log, "path", None),
    }
