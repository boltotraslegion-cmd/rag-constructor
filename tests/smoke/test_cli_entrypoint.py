"""Smoke: the CLI entry point is importable and runnable as a module."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.smoke
def test_cli_help_runs_as_module() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "rag_constructor.cli", "--help"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert completed.returncode == 0
    assert "validate" in completed.stdout
    assert "query" in completed.stdout


@pytest.mark.smoke
def test_console_script_entry_point() -> None:
    from rag_constructor.cli import main

    assert callable(main)
