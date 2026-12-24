"""CLI `rag query`: run the query pipeline of an autonomous build (P0.7)."""

import json

from rag_constructor.cli import main

from tests.unit.test_cli_search import EmptyRetriever, index_build_dir


def test_query_returns_grounded_answer_json(
    tmp_path, offline_spec, fake_docling_parser, capsys
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    capsys.readouterr()

    exit_code = main(
        ["query", str(build_dir), "--question", "What happens to entropy?"],
        overrides={"pdf_parser": fake_docling_parser},
    )

    assert exit_code == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["pipeline"]["name"] == "query"
    assert answer["insufficiency"] == "none"
    assert answer["text"]
    known = set(answer["evidence_refs"])
    assert known, "expected evidence refs in the answer"
    assert all(citation["evidence_id"] in known for citation in answer["citations"])


def test_query_no_results_is_abstention_not_failure(
    tmp_path, offline_spec, fake_docling_parser, capsys
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    capsys.readouterr()

    exit_code = main(
        ["query", str(build_dir), "--question", "unrelated"],
        overrides={
            "pdf_parser": fake_docling_parser,
            "query_retriever": EmptyRetriever(),
        },
    )

    assert exit_code == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["insufficiency"] == "no_results"
    assert answer["text"] == ""
    assert answer["citations"] == []
