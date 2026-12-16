from rag_constructor.diagnostics import Diagnostic, DiagnosticStatus, Severity


def test_diagnostic_defaults_are_open_and_serializable() -> None:
    diagnostic = Diagnostic(
        code="UNRESOLVED_COMPONENT_REF",
        severity=Severity.ERROR,
        spec_path="$.pipelines.query.config.retriever",
        message="Component 'missing' is not declared.",
    )

    payload = diagnostic.to_dict()

    assert payload == {
        "code": "UNRESOLVED_COMPONENT_REF",
        "severity": "error",
        "spec_path": "$.pipelines.query.config.retriever",
        "message": "Component 'missing' is not declared.",
        "reason": "",
        "suggestions": [],
        "status": "open",
    }


def test_diagnostic_supports_suggestions_and_resolution_status() -> None:
    diagnostic = Diagnostic(
        code="UNKNOWN_PLUGIN",
        severity=Severity.WARNING,
        message="Plugin 'acme' is not registered.",
        reason="Registry has no descriptor for this name.",
        suggestions=("Register a plugin descriptor.",),
        status=DiagnosticStatus.RESOLVED_BY_EVIDENCE,
    )

    assert diagnostic.to_dict()["suggestions"] == ["Register a plugin descriptor."]
    assert diagnostic.to_dict()["status"] == "resolved_by_evidence"
