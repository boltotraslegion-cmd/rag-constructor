import json
from pathlib import Path

from rag_constructor.compiler import compile_system_spec

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_PATH = ROOT / "specs/system/examples/scientific-pdf.system.json"


def load_example() -> dict:
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


def secrets(result):
    return [d for d in result.diagnostics if d.code == "SECRET_IN_SPEC"]


def test_env_var_reference_is_allowed() -> None:
    result = compile_system_spec(load_example())

    assert secrets(result) == []


def test_inline_api_key_is_a_fatal_error_and_value_is_not_leaked() -> None:
    spec = load_example()
    spec["components"]["kimi_generator"]["config"] = {
        "model": "kimi-k2.6",
        "api_key": "sk-super-secret-value",
    }

    result = compile_system_spec(spec)

    found = secrets(result)
    assert len(found) == 1
    assert found[0].severity == "error"
    assert found[0].spec_path == "$.components.kimi_generator.config.api_key"
    assert result.ok is False
    rendered = json.dumps([d.to_dict() for d in result.diagnostics])
    assert "sk-super-secret-value" not in rendered


def test_secret_like_keys_are_caught_at_any_depth() -> None:
    spec = load_example()
    spec["components"]["vector_backend"]["config"]["auth"] = {"password": "hunter2"}

    result = compile_system_spec(spec)

    found = secrets(result)
    assert len(found) == 1
    assert found[0].spec_path == "$.components.vector_backend.config.auth.password"
