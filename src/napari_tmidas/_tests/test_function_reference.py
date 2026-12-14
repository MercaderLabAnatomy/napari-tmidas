# src/napari_tmidas/_tests/test_function_reference.py
"""Tests for the processing function reference: Python API and docs page."""

import os
import re
from pathlib import Path

import pytest

from napari_tmidas._registry import BatchProcessingRegistry
from napari_tmidas.function_reference import (
    DEFAULT_REFERENCE_PATH,
    _anchor,
    _load_registry,
    _notes_section,
    describe,
    list_processing_functions,
    main,
    render_markdown,
)

DOCS = DEFAULT_REFERENCE_PATH.parent
OVERVIEW = DOCS / "all_processing_functions.md"
MERGE = "Merge Small Labels to Neighbors"


@pytest.fixture(scope="module", autouse=True)
def _complete_registry(full_registry):
    """Other test modules clear the registry and restore whatever subset was
    loaded when they started. Fill it from the snapshot conftest took before
    any test ran, and put it back as it was afterwards.
    """
    registry = BatchProcessingRegistry._processing_functions
    saved = dict(registry)
    registry.update(full_registry)
    yield
    registry.clear()
    registry.update(saved)


def _documented(image, size: int = 3):
    """Fake processing function with a Notes section.

    Parameters
    ----------
    size : int
        Size.

    Notes
    -----
    Steps:

    1. First step.
       Its second line.
    2. Second step:

       - a nested point

    Returns
    -------
    np.ndarray
        The image.
    """
    return image


DOCUMENTED = "Documented Test Function"


@pytest.fixture
def documented_function():
    """_documented, registered for the duration of one test."""
    registry = BatchProcessingRegistry._processing_functions
    registry[DOCUMENTED] = {
        "func": _documented,
        "description": "A test function",
        "suffix": "_doc",
        "parameters": {
            "size": {"type": int, "default": 3, "description": "Size"}
        },
    }
    yield
    registry.pop(DOCUMENTED, None)


DOCUMENTED_NOTES = """Steps:

1. First step.
   Its second line.
2. Second step:

   - a nested point"""


class TestNotesSection:
    def test_without_notes(self):
        assert _notes_section(None) == ""
        assert _notes_section("Summary.\n\nNotes are mentioned here.") == ""
        assert _notes_section("Summary.\n\nNotes\nnot underlined") == ""

    def test_notes_at_the_end(self):
        doc = "Summary.\n\nNotes\n-----\nFirst line.\n\n- a point\n"
        assert _notes_section(doc) == "First line.\n\n- a point"

    def test_notes_followed_by_another_section(self):
        import inspect

        assert _notes_section(inspect.getdoc(_documented)) == (
            DOCUMENTED_NOTES
        )

    def test_indented_docstring(self):
        """A raw __doc__ is indented; the section is dedented."""
        doc = "Summary.\n\n    Notes\n    -----\n    One.\n      Two.\n"
        assert _notes_section(doc) == "One.\n  Two."

    def test_describe_exposes_it(self, documented_function):
        info = describe(DOCUMENTED)
        assert info.how_it_works == DOCUMENTED_NOTES
        text = str(info)
        assert "How it works:\n  Steps:\n\n  1. First step." in text
        assert text.endswith("     - a nested point")

    def test_rendered_under_its_own_heading(self, documented_function):
        page = render_markdown()
        section = page.split(f"### {DOCUMENTED}\n", 1)[1].split("\n---\n")[0]
        table = section.index("| `size` |")
        heading = section.index("#### How it works\n\n" + DOCUMENTED_NOTES)
        assert table < heading

    def test_function_without_notes_has_no_heading(self, monkeypatch):
        def undocumented(image):
            """Summary only."""
            return image

        name = "Undocumented Test Function"
        monkeypatch.setitem(
            BatchProcessingRegistry._processing_functions,
            name,
            {"func": undocumented, "suffix": "_u", "parameters": {}},
        )
        assert describe(name).how_it_works == ""
        assert "How it works" not in str(describe(name))
        page = render_markdown()
        section = page.split(f"### {name}\n", 1)[1].split("\n---\n")[0]
        assert "How it works" not in section

    # Categories of docs/all_processing_functions.md whose functions all
    # explain how they work. Once every category is here, this becomes a
    # check over all registered functions.
    DOCUMENTED_CATEGORIES = ("Label Image Operations",)

    @pytest.mark.skipif(
        not OVERVIEW.exists(), reason="docs/ is only there in a checkout"
    )
    def test_documented_categories_have_notes(self):
        text = OVERVIEW.read_text(encoding="utf-8")
        names = []
        for category in self.DOCUMENTED_CATEGORIES:
            section = text.split(f"## {category}\n", 1)[1].split("\n## ")[0]
            names += re.findall(r"^\| \*\*\[(.+?)\]", section, re.M)
        assert len(names) >= 13
        missing = [n for n in names if not describe(n).how_it_works]
        assert not missing

    def test_merge_small_labels_links_to_its_guide(self):
        notes = describe(MERGE).how_it_works
        assert "longest border" in notes
        assert notes.rstrip().endswith("docs/merge_small_labels.md")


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
