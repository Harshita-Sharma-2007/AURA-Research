"""Basic package import tests for AURA-Research (Phase 1)."""

import importlib

import pytest

SUBPACKAGES = [
    "aura_research.data_processing",
    "aura_research.preprocessing",
    "aura_research.qc",
    "aura_research.features",
    "aura_research.models",
    "aura_research.explainability",
    "aura_research.agents",
]


def test_package_import():
    """Verify the top-level aura_research package can be imported."""
    import aura_research

    assert hasattr(aura_research, "__version__")
    assert isinstance(aura_research.__version__, str)
    assert aura_research.__version__ == "0.1.0"


@pytest.mark.parametrize("module_name", SUBPACKAGES)
def test_subpackage_import(module_name: str):
    """Verify each planned subpackage can be imported."""
    module = importlib.import_module(module_name)
    assert module.__name__ == module_name
