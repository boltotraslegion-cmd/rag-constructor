"""Evaluation dataset adapter: versioned datasets with gold anchors (P0.8).

Gold evidence anchors bind to document, page and quote/span — never to a
temporary chunk ID (architecture section 7, acceptance scenario 14).
"""

import json

import pytest

from rag_constructor.evaluation import DatasetError, load_dataset


def write_dataset(tmp_path, dataset, manifest=None) -> str:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "dataset.json").write_text(
        json.dumps(dataset, ensure_ascii=False), encoding="utf-8"
    )
    if manifest is not None:
        (dataset_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
        )
    return str(dataset_dir)


def valid_dataset() -> dict:
    return {
        "kind": "evaluation-dataset/v1",
        "dataset_id": "scientific-manual-25",
        "dataset_version": "1.0.0",
        "questions": [
            {
                "question_id": "q01",
                "text": "What happens to entropy in an isolated system?",
                "answerable": True,
                "gold_anchors": [
                    {"document_id": "paper.pdf", "page": 1, "quote": "Entropy"}
                ],
            },
            {
                "question_id": "q02",
                "text": "What is the airspeed velocity of an unladen swallow?",
                "answerable": False,
                "gold_anchors": [],
            },
        ],
    }


def test_loads_versioned_dataset_with_gold_anchors(tmp_path) -> None:
    path = write_dataset(tmp_path, valid_dataset())

    dataset = load_dataset(path)

    assert dataset.dataset_id == "scientific-manual-25"
    assert dataset.dataset_version == "1.0.0"
    assert dataset.content_hash
    assert [q.question_id for q in dataset.questions] == ["q01", "q02"]
    anchor = dataset.questions[0].gold_anchors[0]
    assert anchor.document_id == "paper.pdf"
    assert anchor.page == 1
    assert anchor.quote == "Entropy"
    assert dataset.questions[1].answerable is False


def test_rejects_gold_anchor_bound_to_chunk_id(tmp_path) -> None:
    dataset = valid_dataset()
    dataset["questions"][0]["gold_anchors"] = [
        {"document_id": "paper.pdf", "page": 1, "chunk_id": "chunk-123"}
    ]
    path = write_dataset(tmp_path, dataset)

    with pytest.raises(DatasetError) as error:
        load_dataset(path)

    assert error.value.code == "DATASET_ANCHOR_INVALID"
    assert "chunk" in error.value.message.lower()


def test_rejects_answerable_question_without_anchors(tmp_path) -> None:
    dataset = valid_dataset()
    dataset["questions"][0]["gold_anchors"] = []
    path = write_dataset(tmp_path, dataset)

    with pytest.raises(DatasetError) as error:
        load_dataset(path)

    assert error.value.code == "DATASET_ANCHOR_INVALID"


def test_rejects_unknown_dataset_kind(tmp_path) -> None:
    dataset = valid_dataset()
    dataset["kind"] = "questions/v1"
    path = write_dataset(tmp_path, dataset)

    with pytest.raises(DatasetError) as error:
        load_dataset(path)

    assert error.value.code == "DATASET_KIND_INVALID"


def test_missing_dataset_file_is_a_usage_error(tmp_path) -> None:
    with pytest.raises(DatasetError) as error:
        load_dataset(str(tmp_path / "nowhere"))

    assert error.value.code == "DATASET_NOT_FOUND"


def test_duplicate_question_ids_are_rejected(tmp_path) -> None:
    dataset = valid_dataset()
    dataset["questions"][1]["question_id"] = "q01"
    path = write_dataset(tmp_path, dataset)

    with pytest.raises(DatasetError) as error:
        load_dataset(path)

    assert error.value.code == "DATASET_QUESTION_INVALID"


def test_manifest_document_hashes_are_exposed(tmp_path) -> None:
    manifest = {
        "dataset_id": "scientific-manual-25",
        "dataset_version": "1.0.0",
        "source": "manual",
        "license": "internal",
        "documents": [
            {"document_id": "paper.pdf", "file": "paper.pdf", "sha256": "ab" * 32}
        ],
    }
    path = write_dataset(tmp_path, valid_dataset(), manifest)

    dataset = load_dataset(path)

    assert dataset.manifest["documents"][0]["sha256"] == "ab" * 32
    assert dataset.manifest["dataset_version"] == "1.0.0"


def test_manifest_version_mismatch_is_rejected(tmp_path) -> None:
    manifest = {
        "dataset_id": "scientific-manual-25",
        "dataset_version": "9.9.9",
        "source": "manual",
        "license": "internal",
        "documents": [],
    }
    path = write_dataset(tmp_path, valid_dataset(), manifest)

    with pytest.raises(DatasetError) as error:
        load_dataset(path)

    assert error.value.code == "DATASET_VERSION_MISMATCH"


def test_shipped_manual_25_dataset_is_a_valid_versioned_dataset() -> None:
    """Acceptance scenario 14: the manual set loads as a versioned dataset."""
    from pathlib import Path

    dataset = load_dataset(
        Path(__file__).resolve().parent.parent.parent
        / "datasets"
        / "scientific_manual_25"
    )

    assert dataset.dataset_id == "scientific-manual-25"
    assert len(dataset.questions) == 25
    answerable = [q for q in dataset.questions if q.answerable]
    assert all(q.gold_anchors for q in answerable)
    multi_anchor = [q for q in answerable if len(q.gold_anchors) > 1]
    assert multi_anchor, "recall@k needs multi-evidence questions"
    assert dataset.manifest["dataset_version"] == dataset.dataset_version
