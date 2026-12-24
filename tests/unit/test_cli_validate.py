"""CLI `rag validate`: compiler diagnostics surfaced through exit codes (P0.7)."""

import json
from pathlib import Path

from rag_constructor.cli import main

EXAMPLE = Path("specs/system/examples/scientific-pdf.system.json")


def test_validate_valid_spec_exits_zero(capsys) -> None:
    assert main(["validate", str(EXAMPLE)]) == 0
    assert "valid" in capsys.readouterr().out.lower()


def test_validate_invalid_spec_exits_one_with_diagnostics(tmp_path, capsys) -> None:
    spec = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    del spec["components"]["embedder"]["version"]
    broken = tmp_path / "broken.system.json"
    broken.write_text(json.dumps(spec), encoding="utf-8")

    assert main(["validate", str(broken)]) == 1
    out = capsys.readouterr().out
    assert "SCHEMA_VIOLATION" in out
    assert "$.components.embedder" in out


def test_validate_missing_file_exits_two(capsys) -> None:
    assert main(["validate", "no/such/spec.json"]) == 2
    assert "SPEC_NOT_FOUND" in capsys.readouterr().out
