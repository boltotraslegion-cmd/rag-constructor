import json

from rag_constructor.compiler import compile_system_spec


def secrets(result):
    return [d for d in result.diagnostics if d.code == "SECRET_IN_SPEC"]


def test_env_var_reference_is_allowed(example_spec) -> None:
    result = compile_system_spec(example_spec)

    assert secrets(result) == []


def test_inline_api_key_is_a_fatal_error_and_value_is_not_leaked(example_spec) -> None:
    example_spec["components"]["kimi_generator"]["config"] = {
        "model": "kimi-k2.6",
        "api_key": "sk-super-secret-value",
    }

    result = compile_system_spec(example_spec)

    found = secrets(result)
    assert len(found) == 1
    assert found[0].severity == "error"
    assert found[0].spec_path == "$.components.kimi_generator.config.api_key"
    assert result.ok is False
    rendered = json.dumps([d.to_dict() for d in result.diagnostics])
    assert "sk-super-secret-value" not in rendered


def test_secret_like_keys_are_caught_at_any_depth(example_spec) -> None:
    example_spec["components"]["vector_backend"]["config"]["auth"] = {"password": "hunter2"}

    result = compile_system_spec(example_spec)

    found = secrets(result)
    assert len(found) == 1
    assert found[0].spec_path == "$.components.vector_backend.config.auth.password"
