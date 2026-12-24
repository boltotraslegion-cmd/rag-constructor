"""DatasetAdapter: load versioned evaluation datasets from disk.

A dataset directory holds `dataset.json` (questions and gold anchors) and
an optional `manifest.json` (version, sources, document hashes). Gold
anchors bind to document, page and quote/span; anchors bound to chunk IDs
are rejected because chunk IDs are build-local and unstable (architecture
section 7).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag_constructor.domain.artifacts.evaluation import (
    EVALUATION_DATASET_KIND,
    EvaluationDataset,
    DatasetQuestion,
    GoldAnchor,
)

DATASET_FILE = "dataset.json"
MANIFEST_FILE = "manifest.json"


class DatasetError(Exception):
    """The dataset directory is missing, malformed or inconsistent."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def load_dataset(path: str | Path) -> EvaluationDataset:
    dataset_dir = Path(path)
    dataset_path = dataset_dir / DATASET_FILE
    if not dataset_path.is_file():
        raise DatasetError(
            code="DATASET_NOT_FOUND",
            message=f"'{dataset_dir}' has no {DATASET_FILE}.",
        )
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    if data.get("kind") != EVALUATION_DATASET_KIND:
        raise DatasetError(
            code="DATASET_KIND_INVALID",
            message=(
                f"Dataset kind must be '{EVALUATION_DATASET_KIND}', "
                f"got '{data.get('kind')}'."
            ),
        )
    dataset_id = _required_str(data, "dataset_id")
    dataset_version = _required_str(data, "dataset_version")
    questions = tuple(_question(item) for item in data.get("questions", []))
    if not questions:
        raise DatasetError(
            code="DATASET_QUESTION_INVALID",
            message="Dataset must contain at least one question.",
        )
    seen: set[str] = set()
    for question in questions:
        if question.question_id in seen:
            raise DatasetError(
                code="DATASET_QUESTION_INVALID",
                message=f"Duplicate question_id '{question.question_id}'.",
            )
        seen.add(question.question_id)

    manifest = _load_manifest(dataset_dir, dataset_id, dataset_version)
    return EvaluationDataset(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        questions=questions,
        manifest=manifest,
    )


def _required_str(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise DatasetError(
            code="DATASET_QUESTION_INVALID",
            message=f"Dataset requires a non-empty '{key}'.",
        )
    return value


def _question(item: dict[str, Any]) -> DatasetQuestion:
    question_id = item.get("question_id")
    text = item.get("text")
    if not question_id or not text:
        raise DatasetError(
            code="DATASET_QUESTION_INVALID",
            message="Each question requires 'question_id' and 'text'.",
        )
    answerable = bool(item.get("answerable", True))
    anchors = tuple(_anchor(question_id, a) for a in item.get("gold_anchors", []))
    if answerable and not anchors:
        raise DatasetError(
            code="DATASET_ANCHOR_INVALID",
            message=(
                f"Answerable question '{question_id}' has no gold anchors; "
                "mark it answerable=false for abstention cases."
            ),
        )
    return DatasetQuestion(
        question_id=question_id,
        text=text,
        answerable=answerable,
        gold_anchors=anchors,
    )


def _anchor(question_id: str, item: dict[str, Any]) -> GoldAnchor:
    if "chunk_id" in item:
        raise DatasetError(
            code="DATASET_ANCHOR_INVALID",
            message=(
                f"Gold anchor of question '{question_id}' binds to a chunk_id; "
                "anchors must bind to document, page and quote/span instead."
            ),
        )
    document_id = item.get("document_id")
    page = item.get("page")
    if not document_id or not isinstance(page, int) or page < 1:
        raise DatasetError(
            code="DATASET_ANCHOR_INVALID",
            message=(
                f"Gold anchor of question '{question_id}' requires "
                "'document_id' and a positive integer 'page'."
            ),
        )
    return GoldAnchor(
        document_id=document_id,
        page=page,
        quote=item.get("quote"),
        span=item.get("span"),
    )


def _load_manifest(
    dataset_dir: Path, dataset_id: str, dataset_version: str
) -> dict[str, Any]:
    manifest_path = dataset_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_version") != dataset_version or (
        manifest.get("dataset_id") != dataset_id
    ):
        raise DatasetError(
            code="DATASET_VERSION_MISMATCH",
            message=(
                f"{MANIFEST_FILE} refers to "
                f"{manifest.get('dataset_id')}@{manifest.get('dataset_version')}, "
                f"but {DATASET_FILE} declares {dataset_id}@{dataset_version}."
            ),
        )
    return manifest
