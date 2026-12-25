# napari_tmidas/function_reference.py
"""
Inspect the batch processing functions from Python, and generate their
reference page.

Everything here is read from the function registry, the same source the
batch processing widget builds its parameter fields from, so it always
matches the installed version::

    from napari_tmidas import describe, list_processing_functions

    list_processing_functions()
    print(describe("Merge Small Labels to Neighbors"))

Regenerate ``docs/processing_functions_reference.md`` after changing a
function's registration::

    python -m napari_tmidas.function_reference
"""

from __future__ import annotations

import contextlib
import difflib
import inspect
import io
import os
import re
import sys
import textwrap
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_PACKAGE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PACKAGE_DIR.parent.parent
DEFAULT_REFERENCE_PATH = (
    _REPO_ROOT / "docs" / "processing_functions_reference.md"
)


@dataclass(frozen=True)
class ParameterInfo:
    """One parameter of a processing function, as shown in the batch widget."""

    name: str
    type: str
    default: Any
    description: str = ""
    minimum: float | None = None
    maximum: float | None = None
    options: tuple[Any, ...] | None = None

    @property
    def allowed(self) -> str:
        """The allowed values as text, or '' when any value of the type is."""
        if self.options:
            return ", ".join(repr(o) for o in self.options)
        if self.minimum is not None and self.maximum is not None:
            return f"{self.minimum} to {self.maximum}"
        if self.minimum is not None:
            return f">= {self.minimum}"
        if self.maximum is not None:
            return f"<= {self.maximum}"
        return ""


@dataclass(frozen=True)
class ProcessingFunctionInfo:
    """A batch processing function: what it does and what it takes."""

    name: str
    description: str
    suffix: str
    parameters: tuple[ParameterInfo, ...]
    uses_dimension_order: bool
    function_name: str
    module: str
    source_file: Path
    source_line: int | None
    func: Callable = field(repr=False, compare=False)
    how_it_works: str = ""

    def __str__(self) -> str:
        lines = [self.name, "=" * len(self.name), self.description, ""]
        lines.append(f"Output suffix: {self.suffix}")
        where = str(self.source_file)
        if self.source_line:
            where += f":{self.source_line}"
        lines.append(f"Source:        {where} ({self.function_name})")
        lines.append("")
        if self.parameters:
            lines.append("Parameters:")
            for p in self.parameters:
                head = f"  {p.name} ({p.type}, default {p.default!r})"
                if p.allowed:
                    head += f", allowed: {p.allowed}"
                lines.append(head)
                if p.description:
                    lines.append(f"      {p.description}")
        else:
            lines.append("Parameters: none")
        if self.uses_dimension_order:
            lines.append(
                "  Dimension order is also set in the batch widget: "
                + ", ".join(_dimension_order_options())
            )
        if self.how_it_works:
            lines += ["", "How it works:"]
            lines += [
                f"  {line}" if line else ""
                for line in self.how_it_works.splitlines()
            ]
        return "\n".join(lines)


def _dimension_order_options() -> list[str]:
    from napari_tmidas._file_selector import DIMENSION_ORDER_OPTIONS

    return list(DIMENSION_ORDER_OPTIONS)


def _load_registry() -> dict:
    """Import every processing function module, and return the registry.

    Discovery prints a line per module; that is noise here, so it is
    captured, and only import failures are passed on, as warnings.
    """
    from napari_tmidas._registry import BatchProcessingRegistry
    from napari_tmidas.processing_functions import (
        discover_and_load_processing_functions,
    )

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        discover_and_load_processing_functions()
    for line in captured.getvalue().splitlines():
        if line.startswith("Failed to import"):
            warnings.warn(line, RuntimeWarning, stacklevel=3)

    with BatchProcessingRegistry._lock:
        return dict(BatchProcessingRegistry._processing_functions)


_UNDERLINE = re.compile(r"^\s*-{3,}\s*$")


def _notes_section(doc: str | None) -> str:
    """The body of a numpy-style docstring's ``Notes`` section, or ''.

    The section starts at a ``Notes`` line underlined with dashes, and runs
    to the next underlined section header or the end of the docstring. Its
    line breaks and indentation are kept, so Markdown lists in it survive.
    """
    lines = (doc or "").splitlines()

    def is_header(i: int) -> bool:
        return (
            i + 1 < len(lines)
            and lines[i].strip() != ""
            and _UNDERLINE.match(lines[i + 1]) is not None
        )

    start = next(
        (
            i + 2
            for i in range(len(lines))
            if lines[i].strip() == "Notes" and is_header(i)
        ),
        None,
    )
    if start is None:
        return ""
    end = next(
        (i for i in range(start, len(lines)) if is_header(i)), len(lines)
    )
    return textwrap.dedent("\n".join(lines[start:end])).strip()


def _type_name(t: Any) -> str:
    return t.__name__ if isinstance(t, type) else str(t)


def _info(name: str, entry: dict) -> ProcessingFunctionInfo:
    from napari_tmidas._file_selector import function_uses_dimension_order

    func = entry["func"]
    target = inspect.unwrap(func)
    try:
        source_file = Path(inspect.getsourcefile(target)).resolve()
        source_line = inspect.getsourcelines(target)[1]
    except (TypeError, OSError):
        source_file, source_line = Path(target.__module__), None

    parameters = []
    for pname, meta in entry.get("parameters", {}).items():
        options = meta.get("options", meta.get("choices"))
        parameters.append(
            ParameterInfo(
                name=pname,
                type=_type_name(meta.get("type", "")),
                default=meta.get("default"),
                description=meta.get("description", ""),
                minimum=meta.get("min"),
                maximum=meta.get("max"),
                options=tuple(options) if options else None,
            )
        )

    return ProcessingFunctionInfo(
        name=name,
        description=entry.get("description", ""),
        suffix=entry.get("suffix", ""),
        parameters=tuple(parameters),
        uses_dimension_order=function_uses_dimension_order(func),
        function_name=target.__name__,
        module=target.__module__,
        source_file=source_file,
        source_line=source_line,
        func=func,
        how_it_works=_notes_section(inspect.getdoc(target)),
    )


def list_processing_functions() -> list[str]:
    """Names of all batch processing functions, sorted alphabetically.

    These are the names shown in the batch processing widget, and the names
    :func:`describe` accepts.
    """
    return sorted(_load_registry(), key=str.casefold)


def describe(name: str) -> ProcessingFunctionInfo:
    """What a processing function does, its parameters and its source.

    ``print()`` the result for a readable summary; its attributes hold the
    same information as data (``parameters``, ``source_file``, ``func``, ...).

    Raises ``KeyError`` for an unknown name, suggesting close matches.
    """
    registry = _load_registry()
    if name not in registry:
        by_lower = {n.casefold(): n for n in registry}
        if name.casefold() in by_lower:
            name = by_lower[name.casefold()]
        else:
            close = difflib.get_close_matches(name, list(registry), n=3)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            raise KeyError(
                f"No processing function named {name!r}.{hint} "
                "list_processing_functions() lists them all."
            )
    return _info(name, registry[name])


# ----------------------------------------------------------------------------
# Reference page
# ----------------------------------------------------------------------------


def _anchor(heading: str) -> str:
    """GitHub's anchor for a heading: lowercase, punctuation dropped."""
    slug = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return slug.replace(" ", "-")


def _cell(text: Any) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _code(value: Any) -> str:
    text = repr(value) if isinstance(value, str) else str(value)
    return f"`{_cell(text)}`"


def render_markdown(page_path: Path = DEFAULT_REFERENCE_PATH) -> str:
    """The reference page for all processing functions, as Markdown.

    Source links are relative to ``page_path``. They point to files, not
    lines, so editing a module doesn't make the page stale.
    """
    infos = [_info(n, e) for n, e in _load_registry().items()]
    infos.sort(key=lambda i: i.name.casefold())
    page_dir = Path(page_path).resolve().parent

    out = [
        "# Processing Function Reference",
        "",
        "<!-- Generated from the function registry by",
        "     `python -m napari_tmidas.function_reference`. Don't edit by hand:",
        "     change the function's registration in the code and regenerate. -->",
        "",
        (
            "Every batch processing function with its parameters, defaults "
            "and source code, generated from the code itself. For what the "
            "functions are for and how to combine them, see [All processing "
            "functions](all_processing_functions.md) and the guides linked "
            "there."
        ),
        "",
        "The same information is available in Python:",
        "",
        "```python",
        "from napari_tmidas import describe, list_processing_functions",
        "",
        "list_processing_functions()  # names of all functions",
        'print(describe("Merge Small Labels to Neighbors"))',
        "```",
        "",
        f"## Functions ({len(infos)})",
        "",
    ]
    out += [f"- [{i.name}](#{_anchor(i.name)})" for i in infos]

    dim_options = ", ".join(f"`{o}`" for o in _dimension_order_options())
    for i in infos:
        try:
            rel = Path(os.path.relpath(i.source_file, page_dir)).as_posix()
            source = f"[`{i.source_file.name}`]({rel}), `{i.function_name}()`"
        except ValueError:  # different drive on Windows
            source = f"`{i.module}.{i.function_name}()`"

        out += ["", "---", "", f"### {i.name}", ""]
        if i.description:
            out += [" ".join(i.description.split()), ""]
        out += [
            f"**Output suffix:** `{i.suffix}`  ",
            f"**Source:** {source}",
            "",
        ]

        if i.parameters:
            out += [
                "| Parameter | Type | Default | Allowed values | Description |",
                "|---|---|---|---|---|",
            ]
            for p in i.parameters:
                allowed = _cell(p.allowed) if p.allowed else ""
                out.append(
                    f"| `{p.name}` | {_cell(p.type)} | {_code(p.default)} "
                    f"| {allowed} | {_cell(p.description)} |"
                )
        else:
            out.append("No parameters.")

        if i.uses_dimension_order:
            out += [
                "",
                (
                    "The batch widget also asks for the **dimension order** "
                    f"({dim_options}); it is preset from the file's axes "
                    "metadata when there is any."
                ),
            ]

        if i.how_it_works:
            out += ["", "#### How it works", "", i.how_it_works]

    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write the reference page (default ``docs/``), or ``--check`` it."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m napari_tmidas.function_reference",
        description="Generate the processing function reference page.",
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_REFERENCE_PATH,
        help="where to write the page (default: %(default)s)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit with status 1 if the page is out of date, without writing",
    )
    args = parser.parse_args(argv)

    page = render_markdown(args.path)
    current = (
        args.path.read_text(encoding="utf-8") if args.path.exists() else None
    )
    if args.check:
        if current != page:
            print(
                f"{args.path} is out of date; run python -m "
                "napari_tmidas.function_reference",
                file=sys.stderr,
            )
            return 1
        print(f"{args.path} is up to date")
        return 0
    if current == page:
        print(f"{args.path} is up to date")
    else:
        args.path.write_text(page, encoding="utf-8", newline="\n")
        print(f"Wrote {args.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
