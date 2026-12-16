"""Capability bindings of the standard pipeline config (spec v0.1).

Which pipeline config keys hold the {"index": ...} envelope and the
consuming component envelope for capability checks. The wiring knowledge
lives here as data; generalizing it to plugin-defined pipeline families is
a separate ADR.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineBinding:
    index_key: str
    consumer_key: str


PIPELINE_BINDINGS: tuple[PipelineBinding, ...] = (
    PipelineBinding(index_key="index", consumer_key="retriever"),
)
