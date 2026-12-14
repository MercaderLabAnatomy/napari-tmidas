
# napari-tmidas

[![License BSD-3](https://img.shields.io/pypi/l/napari-tmidas.svg?color=green)](https://github.com/MercaderLabAnatomy/napari-tmidas/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/napari-tmidas.svg?color=green)](https://pypi.org/project/napari-tmidas)
[![Supported Python](https://img.shields.io/pypi/pyversions/napari-tmidas.svg?color=blue)](https://pypi.org/project/napari-tmidas)
[![Downloads](https://static.pepy.tech/badge/napari-tmidas)](https://pepy.tech/project/napari-tmidas)
[![GitHub stars](https://badgen.net/github/stars/MercaderLabAnatomy/napari-tmidas)](https://github.com/MercaderLabAnatomy/napari-tmidas/stargazers)
[![DOI](https://zenodo.org/badge/943353883.svg)](https://doi.org/10.5281/zenodo.17988815)
[![tests](https://github.com/MercaderLabAnatomy/napari-tmidas/actions/workflows/test_and_deploy.yml/badge.svg?branch=main)](https://github.com/MercaderLabAnatomy/napari-tmidas/actions/workflows/test_and_deploy.yml)
[![codecov](https://codecov.io/gh/MercaderLabAnatomy/napari-tmidas/branch/main/graph/badge.svg)](https://codecov.io/gh/MercaderLabAnatomy/napari-tmidas)


**Analyse a whole folder of microscopy images the same way, without writing code.**

napari-tmidas is a free, open-source plugin for the [napari](https://napari.org) image viewer. Set up an analysis on one image, check the result, then run it on every file in a folder: Z-stacks, time-lapse movies, well-plate screens or whole-slide scans, straight from Leica (.lif), Nikon (.nd2), Zeiss (.czi), Hamamatsu (.ndpi) and Acquifer files.

**What you can do**
- **Convert** microscope files to open formats (OME-TIFF, OME-Zarr), keeping pixel size, Z spacing and frame interval. Each converted file is checked against the original.
- **Improve images**: remove noise (CAREamics), or predict nuclear and membrane stains from phase contrast or DIC (VisCy).
- **Find objects**: outline cells and nuclei (Cellpose, Convpaint) and detect spots such as puncta or transcripts (Spotiflow).
- **Follow cells over time** (Trackastra, HOCT, Ultrack), then check tracks, divisions and lineages.
- **Fix mistakes by hand**: click to delete, merge, split or relabel objects, or let SAM2 complete a cell that was only partly found.
- **Measure** size, shape, intensity and colocalization per object, saved as CSV tables.

**Why it is practical**
- **No programming.** The AI tools install themselves the first time you use them, each in its own environment so they don't interfere with each other.
- **See before you commit.** A results table shows each original next to its result, so you can tune parameters on a few images before running the whole folder.
- **Large files.** Images bigger than your computer's memory are processed piece by piece (every function except the AI tools).
- **Reproducible.** Each run records the function, its settings and software versions in your data folder, ready for a methods section and rerunnable later.
- **Local.** Everything runs on your own computer; your images are not uploaded.

![napari-tmidas-interactive-table-example](https://github.com/user-attachments/assets/1330cc6c-18de-46f4-a7ef-e1d7ffc3970e)


## ✨ Key Features

🤖 **AI Methods Built-In**
- Virtual staining (VisCy) • Denoising (CAREamics) • Spot detection (Spotiflow) • Segmentation (Cellpose, Convpaint) • Tracking (Trackastra, HOCT, Ultrack)
- Auto-install in isolated environments, kept separate from napari and from each other • GPU acceleration

🔄 **Microscopy File Conversion**
- Convert LIF, ND2, CZI (including ZEN camera-streaming files), NDPI, Acquifer → TIFF or OME-Zarr
- Preserve spatial metadata automatically

⚡ **Batch Processing**
- Process entire folders with one click • 40+ processing functions • Progress tracking & quality control
- One **Dimension Order** setting, shared by every function — set it once per batch, not per function

🔍 **Interactive Workflow**
- Side-by-side table view of original and processed images • Click to instantly compare results • Quickly iterate parameter values • Real-time visual feedback

📊 **Complete Analysis Pipeline**
- Segmentation → Tracking → Quantification → Colocalization

## 🚀 Quick Start (macOS / Linux)


Supports Python 3.11–3.13; commands below use Python 3.12. We recommend installing with [uv](https://docs.astral.sh/uv/), which downloads Python for you — no conda needed.
#### 1. Install uv (one-time; Windows: see Installation below)
```sh
curl -LsSf https://astral.sh/uv/install.sh | sh 
```
#### 2. Create an environment with napari and the plugin
```sh
uv venv --python 3.12 ~/napari-tmidas-env
source ~/napari-tmidas-env/bin/activate 
uv pip install "napari[all]" napari-tmidas
```
#### 3. Launch napari in the activated environment
```sh
source ~/napari-tmidas-env/bin/activate 
napari
```

Then find napari-tmidas in the **Plugins** menu. [Watch video tutorials →](https://www.youtube.com/@macromeer/videos)

> **💡 Tip**: AI methods (SAM2, Cellpose, Spotiflow, etc.) auto-install into isolated environments on first use - no manual setup required! They are built with [uv](https://docs.astral.sh/uv/), which also downloads a different Python where a method needs one. If you install packages through a mirror configured in `pip.conf` (uv does not read it), set `NAPARI_TMIDAS_NO_UV=1` to build them with pip instead.

> **⚠️ Before a batch run**: set **Dimension Order** (top of the batch widget) to match your data — `TZYX` for a 3D time series, `ZYX` for a Z-stack, `TYX` for a 2D movie. Most microscopy TIFFs carry no usable axis metadata, so on `Auto` a function that builds 3D objects cannot tell Z from T: it will either stop with an error or label the same object once per Z slice. The widget reads each file's rank up front, shows it next to the dropdown, and warns before the run starts.

## 📖 Documentation

### AI-Powered Methods

| Method | Description | Documentation |
|--------|-------------|---------------|
| 🎨 **VisCy** | Virtual staining from phase/DIC | [Guide](docs/viscy_virtual_staining.md) |
| 🔧 **CAREamics** | Noise2Void/CARE denoising | [Guide](docs/careamics_denoising.md) |
| 🎯 **Spotiflow** | Spot/puncta detection | [Guide](docs/spotiflow_detection.md) |
| 🔬 **Cellpose** | Cell/nucleus segmentation | [Guide](docs/cellpose_segmentation.md) |
| 🎨 **Convpaint** | Custom semantic/instance segmentation | [Guide](docs/convpaint_prediction.md) |
| 📈 **Trackastra** | Transformer-based cell tracking | [Guide](docs/trackastra_tracking.md) |
| 🧬 **HOCT** | Transformer-based cell tracking (Higher-Order Cell Tracking Transformer) | [Guide](docs/hoct_tracking.md) |
| 🔗 **Ultrack** | Cell tracking based on segmentation ensemble | [Guide](docs/ultrack_tracking.md) |

### Core Workflows

- **[File Conversion](docs/file_conversion.md)** - Multi-format microscopy file conversion (LIF, ND2, CZI, NDPI, Acquifer)
- **[Batch Processing](docs/all_processing_functions.md)** - All 40+ processing functions in one place
- **[Function Reference](docs/processing_functions_reference.md)** - Every processing function's parameters, defaults and source code, generated from the code. In Python: `napari_tmidas.describe("<function name>")`
- **[Frame Removal](docs/frame_removal.md)** - Interactive human-in-the-loop frame removal from time series
- **[Label-Based Cropping](docs/label_based_cropping.md)** - Interactive ROI extraction with label expansion
- **[Quality Control](docs/grid_view_overlay.md)** - Visual QC with grid overlay
- **[Tracking QC](docs/track_statistics.md)** - Tracks layer for tracking results and per-file track statistics
- **[Quantification](docs/regionprops_analysis.md)** - Extract measurements from labels
- **[Workflow Log](docs/workflow_log.md)** - Every batch run is recorded in `tmidas_workflow.jsonl` in your data folder: function, parameters, files, outputs and versions

### Advanced Features

- [Batch Crop Anything](docs/crop_anything.md) - Interactive object cropping with SAM2
- [Batch Label Inspection](docs/batch_label_inspection.md) - Manual label verification and editing, with one-click delete/relabel across all timepoints, click-to-split for merged objects, and click-to-merge-neighbors for over-segmented ones
- [Multichannel Processing](docs/multichannel_processing.md) - Channel selection and per-channel processing

## 💻 Installation

### Recommended: uv

**1. Install uv** (one-time). Close and reopen your terminal afterwards so `uv` is on your `PATH`.

#### macOS / Linux
```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```
#### Windows (PowerShell)
```sh
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**2. Create an environment and install napari with the plugin.** uv downloads Python 3.12 if you don't have it. On Windows (PowerShell), write `$HOME\napari-tmidas-env` wherever these commands say `~/napari-tmidas-env`.

```sh
uv venv --python 3.12 ~/napari-tmidas-env
source ~/napari-tmidas-env/bin/activate      # Windows: $HOME\napari-tmidas-env\Scripts\activate
uv pip install "napari[all]" napari-tmidas
```

| Your Needs | Command (in the activated environment) |
|----------|---------|
| **Standard installation** | `uv pip install napari-tmidas` |
| **Want the latest dev features** | `uv pip install "napari-tmidas @ git+https://github.com/MercaderLabAnatomy/napari-tmidas.git"` |

**3. Start napari** whenever you want to use it: activate the environment, then run `napari`.

```sh
source ~/napari-tmidas-env/bin/activate      # Windows: $HOME\napari-tmidas-env\Scripts\activate
napari
```

### Updating napari-tmidas

Activate the environment, then upgrade the package:

```sh
source ~/napari-tmidas-env/bin/activate      # Windows: $HOME\napari-tmidas-env\Scripts\activate

# Installed from PyPI (standard installation)
uv pip install --upgrade napari-tmidas

# Installed from GitHub (dev version): fetches the newest commit
uv pip install --upgrade "napari-tmidas @ git+https://github.com/MercaderLabAnatomy/napari-tmidas.git"

# Check which version you have
uv pip show napari-tmidas
```

`--upgrade` also brings napari-tmidas's dependencies (which can include napari) up to their newest compatible versions. To upgrade only napari-tmidas and leave everything else as it is, use `uv pip install --upgrade-package napari-tmidas napari-tmidas` instead. The AI methods' own environments in `~/.napari-tmidas/envs` are separate and are left as they are. If one misbehaves after an update, delete its folder (e.g. `~/.napari-tmidas/envs/cellpose`) and it is rebuilt the next time you use that method. To update uv itself, run `uv self update`.

**Upgrading from v0.5.x or earlier:** v0.6 moved to PyQt6, but upgrading does not remove PyQt5, and napari's Qt layer (qtpy) uses PyQt5 whenever it is installed. Remove it once so napari runs on PyQt6:

```sh
uv pip uninstall pyqt5 pyqt5-qt5 pyqt5-sip
```

<details>
<summary><b>Alternative: conda / mamba</b></summary>

```sh
mamba create -y -n napari-tmidas -c conda-forge python=3.12
mamba activate napari-tmidas
python -m pip install "napari[all]" napari-tmidas
```

Update with `python -m pip install --upgrade napari-tmidas` inside the activated environment. conda is not needed by the AI methods: their environments are built with uv either way.
</details>

## 🖼️ Screenshots

<details>
<summary><b>File Conversion Widget</b></summary>

<img src="https://github.com/user-attachments/assets/e377ca71-2f30-447d-825e-d2feebf7061b" alt="File Conversion" width="600">

Convert proprietary formats to open standards with metadata preservation.
</details>

<details>
<summary><b>Batch Processing Interface</b></summary>

<img src="https://github.com/user-attachments/assets/cfe84828-c1cc-4196-9a53-5dfb82d5bfce" alt="Batch Processing" width="600">

Select files → Choose processing function → Run on entire dataset.
</details>

<details>
<summary><b>Label Inspection</b></summary>

<img src="https://github.com/user-attachments/assets/0bf8c6ae-4212-449d-8183-e91b23ba740e" alt="Label Inspection" width="600">

Inspect and manually correct segmentation results.
</details>

<details>
<summary><b>SAM2 Crop Anything</b></summary>

<img src="https://github.com/user-attachments/assets/6d72c2a2-1064-4a27-b398-a9b86fcbc443" alt="Crop Anything" width="600">

Interactive object selection and cropping with SAM2.
</details>

## 📋 TODO

### Memory-Efficient Streaming

Done for every function except four AI methods. Batch processing no longer materializes whole stacks: the worker keeps large inputs lazy and streams results back to disk block by block (256 MB budget). Of the 48 registered functions, 36 take a lazy input — most by mapping their existing body over blocks with the `@chunked` decorator — and 9 own their I/O outright via `skip_load`. Measured end to end on a real `(31, 2, 57, 2720, 2720)` uint16 acquisition — 52 GB dense — Gamma Correction peaks at **3.15 GB RSS** in 8.8 min, byte-identical to the dense path. Convpaint prediction, Cellpose segmentation and Trackastra tracking all write per-timepoint.

Functions with a whole-stack dependency take it in one reduction pass and then map per block: per-slice areas (`Mirror Labels`, `Keep Slice Range by Area`), the min and max (`Convert to 8-bit`), the maximum label (`Subdivide Labels into 3 Layers`), or an exact percentile from a histogram, matching `np.percentile` bit for bit on 8- and 16-bit integers (`Percentile Threshold`). Functions that read a second file (`Intersect Label Images`, `Label-Based Cropping`, both Regionprops functions) open it lazily where its format allows. `Merge Timepoints` writes its series one timepoint at a time. Large TIFFs are opened page-wise, RGB stacks included.

The mechanism is documented in [`_chunked.py`](src/napari_tmidas/processing_functions/_chunked.py), and the behaviour is pinned by `TestZarrOutputStreaming`, `TestSplitChannelsStreaming`, `TestLazyTiffLoading`, `TestCLAHEDaskMemory`, `TestRollingBallPerPlane` and the worker-level classes in [`test_chunked.py`](src/napari_tmidas/_tests/test_chunked.py), which fail if a function goes dense again.

What is left:

- **Four AI methods still run dense.** CAREamics denoising, Spotiflow spot detection and Ultrack tracking have no streaming path. VisCy virtual staining accepts `_source_filepath` but does not use it, and stacks every timepoint in memory before returning. CAREamics and VisCy have not been audited for real, which needs their dedicated virtualenvs installed.
- **Cases that still read densely, by design.** `Percentile Threshold` on floats and 32-bit integers (no exact bounded-memory percentile exists for them); `Intersect Label Images` when the pair's shape differs and it must be aligned by object centres; a non-leading channel axis (`ZCYX`) in the label zoom functions, since blocks are cut from the front. Folder functions (`Merge Timepoints`, `Grid View`, Regionprops' intensity image below the lazy-TIFF threshold) still read each input *file* whole, one at a time.

### Other Known Issues

- `Resize Zarr by YX Scale (OME-Zarr native)` writes **zarr v3** stores: attributes live in `zarr.json` (multiscales nested under an `ome` key), not in a v2 `.zattrs`. Anything downstream that reads `.zattrs` directly will find no file there — use [`ome_output_utils._read_root_attrs()`](src/napari_tmidas/processing_functions/ome_output_utils.py), which handles both layouts.
- **Python 3.14 is not supported yet.** [pylibCZIrw](https://github.com/ZEISS/pylibczirw), used for CZI conversion, has no Python 3.14 wheel (6.1.0 ships wheels up to 3.13), and building it from source fails on 3.14. Once a wheel is published, add 3.14 to the CI matrix and the `pyproject.toml` classifiers.

## 🤝 Contributing

Contributions are welcome! Development uses [uv](https://docs.astral.sh/uv/); dependency versions are pinned in `uv.lock`, which CI installs exactly. Please ensure tests pass before submitting PRs:

```sh
git clone https://github.com/MercaderLabAnatomy/napari-tmidas.git
cd napari-tmidas
uv sync                          # creates .venv with the package and dev tools
uv run pytest -m "not slow"      # run the test suite
```

After changing dependencies in `pyproject.toml`, run `uv lock` and commit the updated `uv.lock`. `tox` still works for testing against a fresh resolve.

## 📄 License

BSD-3 License - see [LICENSE](LICENSE) for details.

## 🐛 Issues

Found a bug or have a feature request? [Open an issue](https://github.com/MercaderLabAnatomy/napari-tmidas/issues)

## 🙏 Acknowledgments

Built with [napari](https://github.com/napari/napari) and powered by:

**AI/ML Methods:**
- [Cellpose](https://github.com/MouseLand/cellpose) • [Convpaint](https://github.com/guiwitz/napari-convpaint) • [VisCy](https://github.com/mehta-lab/VisCy) • [CAREamics](https://github.com/CAREamics/careamics) • [Spotiflow](https://github.com/weigertlab/spotiflow) • [Trackastra](https://github.com/weigertlab/trackastra) • [HOCT](https://github.com/royerlab/hoct) • [Ultrack](https://github.com/royerlab/ultrack) • [SAM2](https://github.com/facebookresearch/segment-anything-2)

**Core Scientific Stack:**
- [NumPy](https://numpy.org/) • [scikit-image](https://scikit-image.org/) • [PyTorch](https://pytorch.org/)

**File Format Support:**
- [OME-Zarr](https://github.com/ome/ome-zarr-py) • [tifffile](https://github.com/cgohlke/tifffile) • [nd2](https://github.com/tlambert03/nd2) • [pylibCZIrw](https://github.com/ZEISS/pylibczirw) • [readlif](https://github.com/nimne/readlif)
- ZEN camera-streaming CZIs, which libCZI cannot decode yet ([ZEISS/libczi#187](https://github.com/ZEISS/libczi/issues/187)), are read by a fallback reader written against the CZI (ZISRAW) file format specification from ZEISS and [libCZI](https://github.com/ZEISS/libczi).
