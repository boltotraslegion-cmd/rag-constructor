"""CLI `rag search`: run the search pipeline of an autonomous build (P0.7)."""

import json
from pathlib import Path

from rag_constructor.cli import main
from rag_constructor.domain.artifacts import Query
from rag_constructor.execution.errors import NoResults

from tests.unit.test_cli_index import build_dir_of, read_json


def index_build_dir(tmp_path, offline_spec, fake_docling_parser) -> Path:
    build_dir = build_dir_of(tmp_path, offline_spec)
    assert (
        main(["index", str(build_dir)], overrides={"pdf_parser": fake_docling_parser})
        == 0
    )
    return build_dir


class EmptyRetriever:
    def retrieve(self, query: Query, ctx):
        raise NoResults("Nothing indexed here.", component="fake-retriever")


def test_search_returns_grouped_results_json(
    tmp_path, offline_spec, fake_docling_parser, capsys
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    capsys.readouterr()

    exit_code = main(
        ["search", str(build_dir), "--question", "entropy"],
        overrides={"pdf_parser": fake_docling_parser},
    )

    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["pipeline"]["name"] == "search"
    assert result["results"], "expected at least one grouped document"
    first_chunk = result["results"][0]["chunks"][0]
    assert first_chunk["chunk_id"]
    assert first_chunk["page_range"] == [1, 2]
    assert "retrieval_score" in first_chunk["scores"]

    runs = sorted((build_dir / "runs").iterdir())
    assert len(runs) == 2
    search_runs = [
        run
        for run in runs
        if read_json(run / "run-manifest.json")["pipeline"]["name"] == "search"
    ]
    assert len(search_runs) == 1
    assert read_json(search_runs[0] / "result.json")["results"] == result["results"]


def test_search_on_unindexed_build_fails(
    tmp_path, offline_spec, fake_docling_parser, capsys
) -> None:
    build_dir = build_dir_of(tmp_path, offline_spec)
    capsys.readouterr()

    exit_code = main(
        ["search", str(build_dir), "--question", "entropy"],
        overrides={"pdf_parser": fake_docling_parser},
    )

    assert exit_code == 1
    assert "INDEX_NOT_BUILT" in capsys.readouterr().out


def test_search_no_results_is_a_correct_empty_outcome(
    tmp_path, offline_spec, fake_docling_parser, capsys
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    capsys.readouterr()

    exit_code = main(
        ["search", str(build_dir), "--question", "unrelated"],
        overrides={
            "pdf_parser": fake_docling_parser,
            "search_retriever": EmptyRetriever(),
        },
    )

    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["results"] == []
    assert result["diagnostics"][0]["code"] == "no_results"
    assert result["diagnostics"][0]["severity"] == "info"
