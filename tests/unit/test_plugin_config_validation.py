import json
from pathlib import Path

from rag_constructor.compiler import compile_system_spec
from rag_constructor.plugins import PluginDescriptor, PluginRegistry, default_registry

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_PATH = ROOT / "specs/system/examples/scientific-pdf.system.json"


def load_example() -> dict:
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


def registry_with_schema() -> PluginRegistry:
    registry = default_registry()
    registry.register(
        PluginDescriptor(
            name="typed-generator",
            version="1.0.0",
            contract="generator",
            config_schema={
                "type": "object",
                "required": ["model"],
                "properties": {"model": {"type": "string"}},
                "additionalProperties": False,
            },
        )
    )
    return registry


def test_config_matching_plugin_schema_passes() -> None:
    spec = load_example()
    spec["components"]["kimi_generator"] = {
        "plugin": "typed-generator",
        "version": "1.0.0",
        "config": {"model": "kimi-k2.6"},
    }

    result = compile_system_spec(spec, registry=registry_with_schema())

    violations = [d for d in result.diagnostics if d.code == "PLUGIN_CONFIG_VIOLATION"]
    assert violations == []


def test_config_violating_plugin_schema_is_an_error_with_path() -> None:
    spec = load_example()
    spec["components"]["kimi_generator"] = {
        "plugin": "typed-generator",
        "version": "1.0.0",
        "config": {"model": 42},
    }

    result = compile_system_spec(spec, registry=registry_with_schema())

    violations = [d for d in result.diagnostics if d.code == "PLUGIN_CONFIG_VIOLATION"]
    assert len(violations) == 1
    assert violations[0].severity == "error"
    assert violations[0].spec_path == "$.components.kimi_generator.config.model"
    assert result.ok is False


def test_unknown_plugin_config_is_not_schema_checked() -> None:
    spec = load_example()
    spec["components"]["kimi_generator"] = {
        "plugin": "unregistered-generator",
        "version": "1.0.0",
        "config": {"anything": "goes"},
    }

    result = compile_system_spec(spec)

    violations = [d for d in result.diagnostics if d.code == "PLUGIN_CONFIG_VIOLATION"]
    assert violations == []
    assert result.ok is True
