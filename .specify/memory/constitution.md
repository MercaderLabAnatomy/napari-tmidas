# napari-tmidas Constitution

## Core Principles

### I. Correct Results First

- A function MUST NOT silently return a wrong result. When the input is ambiguous in a way that
  changes the result, it MUST stop with an error or warn the user.
- Functions that depend on axis meaning MUST use the shared **Dimension Order** setting. They MUST
  NOT add their own per-function axis setting.
- File conversion MUST preserve pixel size, Z spacing and frame interval where the source provides
  them, and each converted file MUST be checked against the original.

Rationale: a silent wrong answer in the data path is a wrong scientific result.

### II. Usable Without Code

- Every user-facing feature MUST be usable from the napari interface without programming.
- Batch processing functions MUST be registered in the batch processing registry, with a
  description for the function and for every parameter.
- Users MUST be able to compare a result with its original and tune parameters on a few images
  before running a whole folder.

Rationale: the plugin exists so that researchers can analyse whole folders the same way without
writing code.

### III. Bounded Memory

- New processing functions other than AI methods MUST handle images larger than memory, by
  accepting lazy input (for example with `@chunked`) or by managing their own block-wise I/O.
- Streaming MUST give the same result as the in-memory path. `@chunked` MUST NOT be used on a
  function that couples the axes it is chunked along.
- A function that has to read densely MUST have that exception and its reason documented.
- Streaming behaviour MUST be covered by a test that fails if the function goes dense again.

Rationale: real acquisitions reach tens of gigabytes. AI methods SHOULD stream too; those that
do not yet are listed in the README's TODO section.

### IV. Isolated, Local AI Methods

- AI methods with heavy dependencies MUST run in their own dedicated environment, created
  automatically on first use. Those dependencies MUST NOT be added to the core package.
- napari and the other methods MUST keep working when an AI method is missing or broken.
- Processing MUST run on the user's own computer. User images MUST NOT be uploaded.

Rationale: the AI tools have conflicting requirements, and users' data is theirs.

### V. Reproducible and Traceable Runs

- Every batch run MUST be recorded in the workflow log with its function, parameters, input files,
  outputs and software versions.
- Logged runs MUST remain rerunnable. A change that alters the results or parameters of an existing
  function MUST be stated in the pull request.
- Results MUST be saved in open formats: TIFF or OME-Zarr for images, CSV for tables.

Rationale: users need to describe their analysis in a methods section and repeat it later.

### VI. Tested Behaviour

- Every behaviour change MUST come with tests, and every bug fix with a test that fails without it.
- The data path (processing functions, reader, writer) carries the strictest coverage requirement:
  its coverage MUST NOT regress beyond the Codecov threshold.
- Logic in Qt widgets SHOULD be moved out of the widget and tested directly, rather than by driving
  signals and slots.
- Tests too heavy for CI MUST be marked `slow`. Tests that need an optional backend MUST skip when
  it is not installed.

Rationale: tests on the data path are cheap and protect scientific results. Tests of GUI wiring
cost more than they catch.

## Technical Constraints

- **Python**: 3.11, 3.12 and 3.13 are supported and tested (3.11.5 or newer). Older versions are
  not supported, and code MUST NOT carry workarounds for them. Tool settings such as Ruff's
  `target-version` MUST match the oldest supported version. Python 3.14 is out of scope until
  `pylibCZIrw` publishes a wheel for it.
- **Platforms**: Linux and macOS are supported and tested in CI. Windows is not supported; new work
  does not need to account for it.
- **GUI**: PyQt6, accessed through `qtpy`. New code MUST NOT depend on PyQt5.
- **Dependencies**: managed with uv. A dependency change in `pyproject.toml` MUST include the
  updated `uv.lock`. Version pins and limits MUST have a comment giving the reason.
- **OME-Zarr**: code that reads attributes MUST handle both zarr v2 (`.zattrs`) and v3
  (`zarr.json`) layouts.
- **Style**: code MUST pass the Ruff rules in `pyproject.toml`. A `noqa` comment MUST name the rule
  and give the reason, for example on a deliberate blind `except`.
- **License**: BSD-3-Clause.

## Development Workflow and Quality Gates

1. Changes reach `main` through a pull request from a branch.
2. Before opening a pull request, `uv run pytest -m "not slow"` MUST pass locally.
3. The CI matrix (Linux and macOS, Python 3.11 to 3.13) MUST pass. CI installs with
   `uv sync --locked`, so an outdated `uv.lock` fails the build.
4. Codecov targets: project coverage and data-path coverage may drop by at most 1%; changed lines
   need 70% coverage, with a 5% tolerance. Backend and GUI coverage is reported but does not block.
5. `ruff check --no-fix` MUST pass on the whole repository, locally and as a CI job. Only the files
   the Specify CLI manages in `.specify/` are exempt. The project sets `fix = true`, so plain
   `ruff check` rewrites files.
6. User-visible changes MUST update the matching guide in `docs/`. After changing a function's
   registration, regenerate the reference with `python -m napari_tmidas.function_reference`; the
   generated page MUST NOT be edited by hand.
7. Releases are made by pushing a `v*` tag. The version comes from the tag through
   `setuptools_scm`, and publishing to PyPI requires the test matrix to pass.

## Governance

- This constitution guides specifications, plans, tasks and reviews made with Spec Kit. Where it
  conflicts with the project's configuration files, the conflict MUST be resolved by correcting
  one of them, not ignored.
- **Amendments** are made by pull request, stating what changes and why, and need a maintainer's
  approval. If existing code no longer complies, the pull request MUST say how that is handled.
- **Versioning** follows semantic versioning: MAJOR for removing or redefining a principle, MINOR
  for adding a principle or section or materially expanding one, PATCH for clarifications.
- **Compliance** is checked in each implementation plan and in pull request review. A deviation
  MUST be justified in the plan or pull request, including the simpler option that was rejected.
- Existing code that predates a rule is not a violation by itself, but changes to that code MUST
  NOT move it further from compliance.

**Version**: 1.0.0 | **Ratified**: 2026-12-25 | **Last Amended**: 2026-12-25
