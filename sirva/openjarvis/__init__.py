"""OpenJarvis integration package for SIRVA.

Integrates key primitives from Stanford's OpenJarvis framework
(https://github.com/open-jarvis/OpenJarvis, Apache-2.0 License):
  - Local-First Inference Bridge (OpenJarvis Server / Ollama / SDK)
  - SQLite FTS5 Local Knowledge Index & Cited Retrieval
  - OpenJarvis TOML Skill Loader & Multi-Step Executor
  - Intelligence-Per-Watt SQLite Trace & Efficiency Store
  - Built-in DeepResearchAgent (Local FTS5 + Live OpenAlex/arXiv) & MorningDigestAgent
"""

from sirva.openjarvis.agents import DeepResearchAgent, MorningDigestAgent, search_academic_papers
from sirva.openjarvis.engine import LocalEngineStatus, LocalGenerationResult, OpenJarvisEngineBridge
from sirva.openjarvis.knowledge import KnowledgeHit, LocalKnowledgeStore
from sirva.openjarvis.skills import OpenJarvisSkillManager, SkillManifest, SkillStep
from sirva.openjarvis.traces import OpenJarvisTraceStore

__all__ = [
    "DeepResearchAgent",
    "KnowledgeHit",
    "LocalEngineStatus",
    "LocalGenerationResult",
    "LocalKnowledgeStore",
    "MorningDigestAgent",
    "OpenJarvisEngineBridge",
    "OpenJarvisSkillManager",
    "OpenJarvisTraceStore",
    "SkillManifest",
    "SkillStep",
    "search_academic_papers",
]
