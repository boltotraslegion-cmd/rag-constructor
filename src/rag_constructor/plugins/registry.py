"""In-memory registry of plugin descriptors."""

from __future__ import annotations

from rag_constructor.plugins.builtins import BUILTIN_DESCRIPTORS
from rag_constructor.plugins.descriptor import PluginDescriptor


class PluginRegistry:
    def __init__(self) -> None:
        self._descriptors: dict[tuple[str, str], PluginDescriptor] = {}

    def register(self, descriptor: PluginDescriptor) -> None:
        key = (descriptor.name, descriptor.version)
        if key in self._descriptors:
            msg = f"Plugin '{descriptor.name}' version '{descriptor.version}' is already registered."
            raise ValueError(msg)
        self._descriptors[key] = descriptor

    def find(self, name: str, version: str) -> PluginDescriptor | None:
        return self._descriptors.get((name, version))

    def knows_name(self, name: str) -> bool:
        return any(plugin_name == name for plugin_name, _ in self._descriptors)

    def descriptors(self) -> tuple[PluginDescriptor, ...]:
        return tuple(self._descriptors.values())


def default_registry() -> PluginRegistry:
    registry = PluginRegistry()
    for descriptor in BUILTIN_DESCRIPTORS:
        registry.register(descriptor)
    return registry
