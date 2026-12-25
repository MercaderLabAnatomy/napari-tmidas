"""Test multichannel processing with channel selection"""
import json

import numpy as np
import pytest
import tifffile

from napari_tmidas._file_selector import (
    detect_channels_for_file,
    detect_channels_in_image,
    resolve_cellpose_dim_order,
)


class TestChannelDetection:
    """Test channel detection in various image formats"""

    def test_detect_single_channel_2d(self):
        """Test detection in single channel 2D image"""
        image = np.random.rand(100, 100)
        num_channels, channel_axis = detect_channels_in_image(image)
        assert num_channels == 1
        assert channel_axis is None

    def test_detect_cyx_format(self):
        """Test detection in CYX format (3 channels)"""
        image = np.random.rand(3, 100, 100)
        num_channels, channel_axis = detect_channels_in_image(image)
        assert num_channels == 3
        assert channel_axis == 0

    def test_detect_czyx_format(self):
        """Test detection in CZYX format (2 channels)"""
        image = np.random.rand(2, 10, 100, 100)
        num_channels, channel_axis = detect_channels_in_image(image)
        assert num_channels == 2
        assert channel_axis == 0

    def test_detect_tcyx_format(self):
        """Test detection in TCYX format"""
        image = np.random.rand(10, 3, 100, 100)
        num_channels, channel_axis = detect_channels_in_image(image)
        assert num_channels == 3
        assert channel_axis == 1

    def test_detect_tczyx_format(self):
        """Test detection in TCZYX format"""
        image = np.random.rand(10, 2, 5, 100, 100)
        num_channels, channel_axis = detect_channels_in_image(image)
        assert num_channels == 2
        assert channel_axis == 1

    def test_detect_tzcyx_format(self):
        """Test detection in TZCYX format from ImageJ-generated TIFF stacks."""
        # Keep a small synthetic tensor to validate axis inference without
        # allocating large arrays that can OOM constrained CI runners.
        image = np.random.rand(4, 8, 2, 32, 32)
        num_channels, channel_axis = detect_channels_in_image(image)
        assert num_channels == 2
        assert channel_axis == 2

    def test_detect_tiff_axes_metadata_tzcyx(self, tmp_path):
        """Prefer TIFF axes metadata over shape heuristics when available."""
        image = np.random.randint(
            0, 255, size=(47, 25, 2, 32, 32), dtype=np.uint8
        )
        path = tmp_path / "imagej_tzcyx.tif"
        tifffile.imwrite(
            path,
            image,
            imagej=True,
            metadata={"axes": "TZCYX"},
        )

        num_channels, channel_axis = detect_channels_for_file(str(path))
        assert num_channels == 2
        assert channel_axis == 2

    def test_detect_tiff_tzyx_is_single_channel(self, tmp_path):
        """A TZYX TIFF has no channel axis: the T axis must not be read as
        channels even though its length falls in the heuristic's 2-16 range."""
        image = np.random.randint(
            0, 255, size=(11, 12, 32, 32), dtype=np.uint16
        )
        path = tmp_path / "tzyx.tif"
        tifffile.imwrite(path, image, imagej=True, metadata={"axes": "TZYX"})

        num_channels, channel_axis = detect_channels_for_file(str(path), image)
        assert num_channels == 1
        assert channel_axis is None

    def test_resolve_cellpose_dim_order_tzyx_all_channels(self, tmp_path):
        """'all' on a genuine single-channel TZYX must resolve, not raise."""
        image = np.random.randint(
            0, 255, size=(11, 12, 32, 32), dtype=np.uint16
        )
        path = tmp_path / "tzyx_all.tif"
        tifffile.imwrite(path, image, imagej=True, metadata={"axes": "TZYX"})

        assert (
            resolve_cellpose_dim_order(
                str(path), image, channel_param="all",
                dimension_order_hint="Auto",
            )
            == "TZYX"
        )
        # Explicit hint is honored end-to-end.
        assert (
            resolve_cellpose_dim_order(
                str(path), image, channel_param="all",
                dimension_order_hint="ZYX",
            )
            == "ZYX"
        )

    def test_resolve_cellpose_dim_order_tiff_tzcyx(self, tmp_path):
        """Cellpose dim_order should strip C from TIFF axes metadata."""
        image = np.random.randint(
            0, 255, size=(47, 25, 2, 32, 32), dtype=np.uint8
        )
        path = tmp_path / "cellpose_tzcyx.tif"
        tifffile.imwrite(
            path,
            image,
            imagej=True,
            metadata={"axes": "TZCYX"},
        )

        dim_order = resolve_cellpose_dim_order(
            str(path), image, channel_param="0", dimension_order_hint="Auto"
        )
        assert dim_order == "TZYX"

    def test_resolve_cellpose_dim_order_zarr_tczyx(self, tmp_path):
        """Cellpose dim_order should strip C from OME-Zarr axes metadata."""
        zarr_path = tmp_path / "sample.zarr"
        zarr_path.mkdir()
        attrs = {
            "multiscales": [
                {
                    "axes": [
                        {"name": "t", "type": "time"},
                        {"name": "c", "type": "channel"},
                        {"name": "z", "type": "space"},
                        {"name": "y", "type": "space"},
                        {"name": "x", "type": "space"},
                    ],
                    "datasets": [{"path": "0"}],
                }
            ]
        }
        (zarr_path / ".zattrs").write_text(json.dumps(attrs), encoding="utf-8")

        image = np.random.rand(5, 2, 7, 16, 16)
        dim_order = resolve_cellpose_dim_order(
            str(zarr_path), image, channel_param="1", dimension_order_hint="Auto"
        )
        assert dim_order == "TZYX"

    def test_resolve_cellpose_dim_order_rejects_all_channels(self, tmp_path):
        """Cellpose should reject multichannel input when all channels are requested."""
        image = np.random.randint(
            0, 255, size=(47, 25, 2, 32, 32), dtype=np.uint8
        )
        path = tmp_path / "cellpose_all_channels.tif"
        tifffile.imwrite(
            path,
            image,
            imagej=True,
            metadata={"axes": "TZCYX"},
        )

        with pytest.raises(ValueError, match="specific channel selection"):
            resolve_cellpose_dim_order(
                str(path), image, channel_param="all", dimension_order_hint="Auto"
            )

    def test_resolve_cellpose_dim_order_tiff_qyx_falls_back_to_zyx(self, tmp_path):
        """Unknown TIFF axes (QYX) should fall back to shape-based ZYX for 3D stacks."""
        image = np.random.randint(0, 255, size=(57, 32, 32), dtype=np.uint8)
        path = tmp_path / "cellpose_qyx.tif"
        tifffile.imwrite(path, image)

        dim_order = resolve_cellpose_dim_order(
            str(path), image, channel_param="all", dimension_order_hint="QYX"
        )
        assert dim_order == "ZYX"

    def test_resolve_cellpose_dim_order_explicit_hint_takes_precedence(self, tmp_path):
        """User-provided dimension_order hint should override ambiguous metadata."""
        image = np.random.randint(0, 255, size=(57, 32, 32), dtype=np.uint8)
        path = tmp_path / "cellpose_explicit_hint.tif"
        tifffile.imwrite(path, image)

        dim_order = resolve_cellpose_dim_order(
            str(path), image, channel_param="all", dimension_order_hint="ZYX"
        )
        assert dim_order == "ZYX"

    def test_no_channel_dimension_3d(self):
        """Test 3D image without channel dimension (ZYX)"""
        image = np.random.rand(50, 100, 100)
        num_channels, channel_axis = detect_channels_in_image(image)
        # Should not detect channels (50 is too large for channel count)
        assert num_channels == 1
        assert channel_axis is None

    def test_detect_rgb_image(self):
        """Test detection in RGB image (3 channels)"""
        image = np.random.rand(3, 512, 512)
        num_channels, channel_axis = detect_channels_in_image(image)
        assert num_channels == 3
        assert channel_axis == 0

    def test_detect_four_channel(self):
        """Test detection in 4-channel image (RGBIR)"""
        image = np.random.rand(4, 256, 256)
        num_channels, channel_axis = detect_channels_in_image(image)
        assert num_channels == 4
        assert channel_axis == 0

    def test_detect_multi_layer_data(self):
        """Test detection with multi-layer napari data"""
        # Simulate napari-ome-zarr layer data format
        image_data = np.random.rand(3, 100, 100)
        layer_data = [
            (image_data, {}, "image"),
            (np.random.rand(100, 100), {}, "labels"),
        ]
        num_channels, channel_axis = detect_channels_in_image(layer_data)
        # Should extract first image layer and detect channels
        assert num_channels == 3
        assert channel_axis == 0


class TestChannelExtraction:
    """Test channel extraction in processing"""

    def test_extract_single_channel(self):
        """Test extracting a single channel from CYX image"""
        image = np.random.rand(3, 100, 100)
        # Extract channel 1
        channel_1 = np.take(image, 1, axis=0)
        assert channel_1.shape == (100, 100)

    def test_extract_all_channels(self):
        """Test extracting all channels separately"""
        image = np.random.rand(4, 100, 100)
        channels = []
        for i in range(4):
            channel = np.take(image, i, axis=0)
            channels.append(channel)
            assert channel.shape == (100, 100)
        assert len(channels) == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
