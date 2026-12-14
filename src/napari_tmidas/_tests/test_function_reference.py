# src/napari_tmidas/_tests/test_function_reference.py
"""Tests for the processing function reference: Python API and docs page."""

import os
import re
from pathlib import Path

import pytest

from napari_tmidas.function_reference import (
    DEFAULT_REFERENCE_PATH,
    _anchor,
    _load_registry,
    describe,
    list_processing_functions,
    main,
    render_markdown,
)

DOCS = DEFAULT_REFERENCE_PATH.parent
OVERVIEW = DOCS / "all_processing_functions.md"
MERGE = "Merge Small Labels to Neighbors"


@pytest.fixture(scope="module", autouse=True)
def _complete_registry():
    """Other test modules clear the registry and restore whatever subset was
    loaded when they started; importing a module again doesn't re-register
    it. Reload every module, as test_registry does, so all functions are in.
    """
    import contextlib
    import io

    from napari_tmidas.processing_functions import (
        discover_and_load_processing_functions,
    )

    with contextlib.redirect_stdout(io.StringIO()):
        discover_and_load_processing_functions(reload=True)


needs_docs = pytest.mark.skipif(
    not DEFAULT_REFERENCE_PATH.exists(),
    reason="docs/ is only there in a source checkout",
)


class TestPythonApi:
    def test_package_exports(self):
        import napari_tmidas

        assert napari_tmidas.describe is describe
        assert (
            napari_tmidas.list_processing_functions
            is list_processing_functions
        )
        with pytest.raises(AttributeError):
            napari_tmidas.no_such_attribute  # noqa: B018

    def test_lists_every_registered_function_sorted(self):
        names = list_processing_functions()
        assert sorted(names) == sorted(_load_registry())
        assert names == sorted(names, key=str.casefold)
        assert MERGE in names

    def test_describe_reports_parameters_and_source(self):
        info = describe(MERGE)

        assert info.suffix == "_merged"
        assert "longest border" in info.description
        (p,) = info.parameters
        assert (p.name, p.type, p.default, p.minimum) == (
            "min_size",
            "int",
            100,
            1,
        )
        assert p.description
        assert info.uses_dimension_order
        assert info.source_file.name == "merge_small_labels.py"
        line = info.source_file.read_text().splitlines()[info.source_line - 1]
        assert line.startswith(("@", "def merge_small_labels"))
        assert info.func.__name__ == "merge_small_labels"

    def test_describe_lists_options(self):
        with_options = [
            describe(n)
            for n in list_processing_functions()
            if any(p.options for p in describe(n).parameters)
        ]
        assert with_options
        p = next(p for p in with_options[0].parameters if p.options)
        assert p.allowed == ", ".join(repr(o) for o in p.options)

    def test_describe_is_case_insensitive(self):
        assert describe(MERGE.lower()).name == MERGE

    def test_unknown_name_suggests_close_matches(self):
        with pytest.raises(
            KeyError, match="Did you mean:.*Merge Small Labels to Neighbors"
        ):
            describe("Merge Smal Labels")

    def test_printed_summary(self):
        text = str(describe(MERGE))
        assert text.startswith(MERGE)
        assert "min_size (int, default 100), allowed: 1 to 10000000" in text
        assert "merge_small_labels.py" in text
        assert "Dimension order" in text

    def test_every_parameter_has_a_description(self):
        """The widget shows these as help text, and the reference page
        lists them: a parameter without one is undocumented."""
        missing = [
            f"{info.name}: {p.name}"
            for info in map(describe, list_processing_functions())
            for p in info.parameters
            if not p.description.strip()
        ]
        assert not missing


@needs_docs
class TestReferencePage:
    def test_page_is_up_to_date(self):
        assert DEFAULT_REFERENCE_PATH.read_text(encoding="utf-8") == (
            render_markdown()
        ), "run: python -m napari_tmidas.function_reference"

    def test_check_mode(self, tmp_path, capsys):
        assert main(["--check"]) == 0
        stale = tmp_path / "reference.md"
        stale.write_text("old\n")
        assert main([str(stale), "--check"]) == 1
        assert stale.read_text() == "old\n"

    def test_writes_page(self, tmp_path):
        out = tmp_path / "reference.md"
        assert main([str(out)]) == 0
        assert f"### {MERGE}" in out.read_text(encoding="utf-8")

    def test_index_links_resolve_to_headings(self):
        page = render_markdown()
        anchors = {_anchor(h) for h in re.findall(r"^### (.+)$", page, re.M)}
        links = re.findall(r"^- \[.+\]\(#(.+)\)$", page, re.M)
        assert len(links) == len(anchors) == len(list_processing_functions())
        assert set(links) == anchors

    def test_source_links_resolve(self):
        page = render_markdown()
        targets = set(re.findall(r"\]\((\.\./src/[^)]+\.py)\)", page))
        assert targets
        for target in targets:
            assert (DOCS / target).is_file(), target

    @pytest.mark.parametrize(
        "heading, anchor",
        [
            (
                "Grid View: Intensity + Labels Overlay",
                "grid-view-intensity--labels-overlay",
            ),
            ("CAREamics Denoise (N2V/CARE)", "careamics-denoise-n2vcare"),
            ("Convert to 8-bit (uint8)", "convert-to-8-bit-uint8"),
        ],
    )
    def test_anchor_matches_github(self, heading, anchor):
        assert _anchor(heading) == anchor


@needs_docs
class TestOverviewPage:
    """docs/all_processing_functions.md is written by hand; these keep its
    function list and source links in step with the code."""

    def _rows(self):
        text = OVERVIEW.read_text(encoding="utf-8")
        return re.findall(r"^\| \*\*\[(.+?)\]\((.+?)\)\*\* \|", text, re.M)

    def test_lists_every_function_once(self):
        names = [name for name, _ in self._rows()]
        assert len(names) == len(set(names))
        assert set(names) == set(list_processing_functions())

    def test_links_point_to_the_implementing_file(self):
        for name, link in self._rows():
            expected = os.path.relpath(describe(name).source_file, DOCS)
            assert Path(link).as_posix() == Path(expected).as_posix(), name
