"""Assembly layer: materialize autonomous builds and runs (P0.7).

The assembly layer turns a resolved SystemSpec into the on-disk build
layout of architecture section 8. Query-time commands read only this
layout; they never re-run the compiler.
"""

from rag_constructor.assembly.build import BuildOutcome, build_system
from rag_constructor.assembly.factory import ComponentFactory
from rag_constructor.assembly.index_run import IndexRunOutcome, index_build
from rag_constructor.assembly.pipeline_run import PipelineRunOutcome, run_pipeline
from rag_constructor.assembly.runs import BuildDirError, LoadedBuild, load_build

__all__ = [
    "BuildDirError",
    "BuildOutcome",
    "ComponentFactory",
    "IndexRunOutcome",
    "LoadedBuild",
    "PipelineRunOutcome",
    "build_system",
    "index_build",
    "load_build",
    "run_pipeline",
]
