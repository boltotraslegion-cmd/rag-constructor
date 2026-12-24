"""CLI `rag index`: run the declared IndexBuilder of a build directory (P0.7)."""

import json
from pathlib import Path

from rag_constructor.cli import main


def write_spec(tmp_path: Path, spec: dict) -> Path:
    path = tmp_path / "offline.system.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def build_dir_of(tmp_path: Path, spec: dict) -> Path:
    build_dir = tmp_path / "build"
    assert main(["build", str(write_spec(tmp_path, spec)), "--output", str(build_dir)]) == 0
    return build_dir


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_index_materializes_index_manifest_and_run_record(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = build_dir_of(tmp_path, offline_spec)

    exit_code = main(
        ["index", str(build_dir)], overrides={"pdf_parser": fake_docling_parser}
    )

    assert exit_code == 0
    manifest = read_json(build_dir / "indexes" / "main" / "index-manifest.json")
    assert manifest["index_id"] == "main"
    assert manifest["artifact_kind"] == "dense-vector-index/v1"
    assert manifest["representation_refs"]
    assert manifest["embedding_fingerprint"]

    runs = list((build_dir / "runs").iterdir())
    assert len(runs) == 1
    run_manifest = read_json(runs[0] / "run-manifest.json")
    assert run_manifest["index_ids"] == ["main"]
    assert (runs[0] / "events.jsonl").is_file()


def test_index_requires_a_build_directory(tmp_path, capsys) -> None:
    assert main(["index", str(tmp_path / "missing")]) == 2
    assert "BUILD_DIR_INVALID" in capsys.readouterr().out


def test_index_unknown_index_name_is_a_failure(
    tmp_path, offline_spec, fake_docling_parser, capsys
) -> None:
    build_dir = build_dir_of(tmp_path, offline_spec)

    exit_code = main(
        ["index", str(build_dir), "--index", "other"],
        overrides={"pdf_parser": fake_docling_parser},
    )

    assert exit_code == 1
    assert "UNKNOWN_INDEX" in capsys.readouterr().out
