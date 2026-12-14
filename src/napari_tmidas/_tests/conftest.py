import contextlib
import io

import pytest


def _snapshot_full_registry():
    from napari_tmidas._registry import BatchProcessingRegistry
    from napari_tmidas.processing_functions import (
        discover_and_load_processing_functions,
    )

    with contextlib.redirect_stdout(io.StringIO()):
        discover_and_load_processing_functions()
    return dict(BatchProcessingRegistry._processing_functions)


# Taken when this conftest is imported, before any test runs. Many tests
# clear the registry and restore only what was loaded when they started, and
# importing a module again doesn't re-register its functions. Reloading the
# modules would, but it replaces their function objects under the feet of
# test modules that imported them already (split_tzyx_stack, for one, keeps
# state on the module's current function object).
_FULL_REGISTRY = _snapshot_full_registry()


@pytest.fixture(scope="session")
def full_registry():
    """Every registered processing function, as registered at import."""
    return dict(_FULL_REGISTRY)


@pytest.fixture(autouse=True)
def _pip_install_commands(monkeypatch):
    """Build dedicated-env installs as pip commands, whether or not uv is
    installed, so tests asserting on command arguments see one layout.
    Tests of the uv path remove the variable themselves."""
    monkeypatch.setenv("NAPARI_TMIDAS_NO_UV", "1")


@pytest.fixture(autouse=True)
def _no_workflow_log(monkeypatch):
    """Keep tmidas_workflow.jsonl/.md out of the folders other tests list.
    Workflow-log tests delete the variable themselves."""
    monkeypatch.setenv("NAPARI_TMIDAS_NO_WORKFLOW_LOG", "1")
    monkeypatch.delenv("NAPARI_TMIDAS_WORKFLOW_LOG", raising=False)
