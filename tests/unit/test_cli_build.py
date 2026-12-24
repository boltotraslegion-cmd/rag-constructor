"""CLI `rag build`: materialize the autonomous build directory (P0.7)."""

import json
from pathlib import Path

from rag_constructor.cli import main

EXAMPLE = Path("specs/system/examples/scientific-pdf.system.json")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_build_writes_autonomous_build_directory(tmp_path) -> None:
    build_dir = tmp_path / "build"

    assert main(["build", str(EXAMPLE), "--output", str(build_dir)]) == 0

    manifest = read_json(build_dir / "build-manifest.json")
    resolved = read_json(build_dir / "resolved-system-spec.json")
    lock = read_json(build_dir / "plugins.lock.json")
    diagnostics = read_json(build_dir / "diagnostics.json")

    assert manifest["build_hash"]
    assert manifest["resolved_spec_ref"] == "resolved-system-spec.json"
    assert manifest["plugin_lock"] == lock
    assert "kimi-chat-generator@0.1.0" in lock
    assert resolved["spec_version"] == "0.1"
    assert diagnostics == []


def test_build_is_reproducible(tmp_path) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"

    assert main(["build", str(EXAMPLE), "--output", str(first)]) == 0
    assert main(["build", str(EXAMPLE), "--output", str(second)]) == 0

    assert (first / "build-manifest.json").read_bytes() == (
        second / "build-manifest.json"
    ).read_bytes()
    assert (first / "resolved-system-spec.json").read_bytes() == (
        second / "resolved-system-spec.json"
    ).read_bytes()


def test_build_refuses_invalid_spec_and_writes_nothing(tmp_path, capsys) -> None:
    spec = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    spec["pipelines"]["query"]["config"]["retriever"] = {"component": "missing"}
    broken = tmp_path / "broken.system.json"
    broken.write_text(json.dumps(spec), encoding="utf-8")
    build_dir = tmp_path / "build"

    assert main(["build", str(broken), "--output", str(build_dir)]) == 1
    assert "UNRESOLVED_COMPONENT_REF" in capsys.readouterr().out
    assert not build_dir.exists()


def test_build_missing_spec_exits_two(tmp_path, capsys) -> None:
    assert main(["build", "no/such.json", "--output", str(tmp_path / "b")]) == 2
    assert "SPEC_NOT_FOUND" in capsys.readouterr().out
