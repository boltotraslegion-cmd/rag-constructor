"""FakeGenerator: deterministic offline Generator (P0.6)."""

from rag_constructor.adapters.fakes import FakeGenerator
from rag_constructor.domain.artifacts import built_context
from rag_constructor.execution import ExecutionContext


def make_ctx() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def make_context(evidence_ids):
    return built_context(
        text="context text",
        evidence_ids=list(evidence_ids),
        selection_policy={
            "citation_style": "evidence-ids",
            "citations": [
                {"n": i + 1, "evidence_id": evidence_id}
                for i, evidence_id in enumerate(evidence_ids)
            ],
        },
    )


def test_generates_answer_citing_every_context_evidence() -> None:
    context = make_context(["ev-1", "ev-2"])

    result = FakeGenerator().generate(context, make_ctx())

    assert result.model["plugin"] == "fake-generator"
    assert result.citations == [{"evidence_id": "ev-1"}, {"evidence_id": "ev-2"}]
    assert "[1]" in result.text and "[2]" in result.text


def test_generation_is_deterministic() -> None:
    context = make_context(["ev-1"])

    first = FakeGenerator().generate(context, make_ctx())
    second = FakeGenerator().generate(context, make_ctx())

    assert first.to_dict() == second.to_dict()
