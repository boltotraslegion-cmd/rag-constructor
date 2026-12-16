"""Plugin descriptors and registry."""

from rag_constructor.plugins.descriptor import PluginDescriptor
from rag_constructor.plugins.registry import PluginRegistry, default_registry

__all__ = ["PluginDescriptor", "PluginRegistry", "default_registry"]
