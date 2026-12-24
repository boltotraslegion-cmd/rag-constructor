"""CLI `rag inspect` and the P0.8 command surface (P0.7)."""

import re

from rag_constructor.cli import main

from tests.unit.test_cli_index import build_dir_of
from tests.unit.test_cli_search import index_build_dir


def test_inspect_summarizes_build(tmp_path, offline_spec, fake_docling_parser, capsys) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    capsys.readouterr()

    assert main(["inspect", str(build_dir)]) == 0
    out = capsys.readouterr().out
    manifest = (build_dir / "build-manifest.json").read_text(encoding="utf-8")
    build_id = re.search(r'"build_id": "([^"]+)"', manifest)
    assert build_id and build_id.group(1) in out
    assert "fake-embedder@0.1.0" in out
    assert "main: dense-vector-index/v1 (built)" in out
    assert "search" in out and "query" in out


def test_inspect_marks_unbuilt_indexes(tmp_path, offline_spec, capsys) -> None:
    build_dir = build_dir_of(tmp_path, offline_spec)
    capsys.readouterr()

    assert main(["inspect", str(build_dir)]) == 0
    assert "main: dense-vector-index/v1 (not built)" in capsys.readouterr().out


def test_inspect_requires_a_build_directory(tmp_path, capsys) -> None:
    assert main(["inspect", str(tmp_path / "missing")]) == 2
    assert "BUILD_DIR_INVALID" in capsys.readouterr().out


def test_eval_verify_release_report_p08_boundary(tmp_path, capsys) -> None:
    build_dir = str(tmp_path)

    assert (
        main(
            [
                "eval",
                "run",
                build_dir,
                "--dataset",
                "datasets/scientific_manual_25",
                "--suite",
                "scientific-manual-25-v1",
            ]
        )
        == 2
    )
    assert main(["verify", build_dir, "--suite", "scientific-contract-v1"]) == 2
    assert main(["release", build_dir, "--evidence", "evidence-set"]) == 2
    out = capsys.readouterr().out
    assert out.count("EVAL_NOT_AVAILABLE") == 3
    assert "P0.8" in out
