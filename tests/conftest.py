"""Shared fixtures: SystemSpec loading for unit and smoke tests."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from rag_constructor.specification import load_system_spec

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PATH = ROOT / "specs/system/examples/scientific-pdf.system.json"


@pytest.fixture
def example_spec() -> dict[str, Any]:
    """A fresh, mutable copy of the bundled scientific-pdf example spec."""
    return load_system_spec(EXAMPLE_PATH)


@pytest.fixture
def example_spec_factory() -> Callable[[], dict[str, Any]]:
    """Loader for tests that need several independent copies."""

    def load() -> dict[str, Any]:
        return load_system_spec(EXAMPLE_PATH)

    return load
