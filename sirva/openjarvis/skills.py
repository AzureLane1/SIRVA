"""OpenJarvis TOML Skill Loader & Multi-Step Pipeline Executor for SIRVA.

Adapted from Stanford OpenJarvis ``skills/loader.py`` & ``skills/executor.py`` (Apache-2.0).
Discovers and executes OpenJarvis-format ``[skill]`` / ``[[skill.steps]]`` TOML files from:
  1. Bundled ``sirva/openjarvis/skills_data/*.toml``
  2. User skills ``~/.sirva/skills/*.toml``
  3. Native OpenJarvis CLI skills ``~/.openjarvis/skills/*.toml`` (seamless interoperability!)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import sys
import tomllib
from typing import Any

from sirva.config import APP_DATA_DIR
from sirva.openjarvis.agents import DeepResearchAgent, MorningDigestAgent, search_academic_papers
from sirva.openjarvis.knowledge import LocalKnowledgeStore

logger = logging.getLogger(__name__)


@dataclass
class SkillStep:
    tool_name: str
    arguments_template: str = "{}"
    output_key: str = "output"


@dataclass
class SkillManifest:
    name: str
    description: str
    version: str = "0.1.0"
    author: str = "openjarvis"
    tags: list[str] = field(default_factory=list)
    steps: list[SkillStep] = field(default_factory=list)
    source_path: str = ""


class OpenJarvisSkillManager:
    """Loads OpenJarvis TOML skill manifests and runs multi-step tool pipelines inside SIRVA."""

    def __init__(self, extra_dirs: list[Path] | None = None) -> None:
        self._extra_dirs = list(extra_dirs or [])

    def _skill_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            dirs.append(Path(meipass) / "sirva" / "openjarvis" / "skills_data")
        dirs.append(Path(__file__).resolve().parent / "skills_data")
        dirs.append(APP_DATA_DIR / "skills")
        dirs.append(Path.home() / ".openjarvis" / "skills")
        dirs.extend(self._extra_dirs)
        return dirs

    def list_skills(self) -> list[SkillManifest]:
        """Load all unique OpenJarvis TOML skills (user skills override bundled ones by name)."""
        by_name: dict[str, SkillManifest] = {}
        for d in self._skill_dirs():
            if not d.is_dir():
                continue
            for path in sorted(d.glob("*.toml")):
                manifest = self._load_toml(path)
                if manifest is not None:
                    by_name[manifest.name.lower()] = manifest
        return sorted(by_name.values(), key=lambda s: s.name.lower())

    @staticmethod
    def _load_toml(path: Path) -> SkillManifest | None:
        try:
            with path.open("rb") as fh:
                data = tomllib.load(fh)
            sk = data.get("skill")
            if not isinstance(sk, dict):
                return None
            name = str(sk.get("name") or path.stem).strip()
            steps: list[SkillStep] = []
            for st in sk.get("steps") or []:
                if isinstance(st, dict) and st.get("tool_name"):
                    steps.append(
                        SkillStep(
                            tool_name=str(st["tool_name"]),
                            arguments_template=str(st.get("arguments_template") or "{}"),
                            output_key=str(st.get("output_key") or "output"),
                        )
                    )
            return SkillManifest(
                name=name,
                description=str(sk.get("description") or "").strip(),
                version=str(sk.get("version") or "0.1.0"),
                author=str(sk.get("author") or "openjarvis"),
                tags=[str(t) for t in (sk.get("tags") or [])],
                steps=steps,
                source_path=str(path),
            )
        except Exception as exc:
            logger.debug("Skipping malformed skill TOML %s: %s", path, exc)
            return None

    def find_skill(self, name: str) -> SkillManifest | None:
        needle = (name or "").strip().lower().replace("_", "-").replace(" ", "-")
        if not needle:
            return None
        skills = self.list_skills()
        for s in skills:
            if s.name.lower() == needle:
                return s
        for s in skills:
            if needle in s.name.lower() or needle in s.description.lower():
                return s
        return None

    def execute_skill(
        self,
        skill_name: str,
        *,
        query: str = "",
        toolset: Any | None = None,
        knowledge: LocalKnowledgeStore | None = None,
    ) -> dict[str, Any]:
        """Run an OpenJarvis TOML skill pipeline step-by-step and return its final output."""
        skill = self.find_skill(skill_name)
        if skill is None:
            avail = ", ".join(s.name for s in self.list_skills())
            return {
                "ok": False,
                "error": f"Skill '{skill_name}' not found. Available OpenJarvis skills: {avail}",
            }

        kstore = knowledge or LocalKnowledgeStore()
        # Fast direct execution for specialized built-in OpenJarvis agents
        if skill.name == "topic-research" and query.strip():
            return DeepResearchAgent(kstore).run(query.strip())
        if skill.name == "daily-digest" and toolset is not None:
            return MorningDigestAgent(toolset).run()

        ctx_vars: dict[str, str] = {"query": query.strip(), "topic": query.strip()}
        last_output = ""
        step_log: list[str] = []

        for step in skill.steps:
            rendered = step.arguments_template
            for k, v in ctx_vars.items():
                rendered = rendered.replace("{" + k + "}", str(v).replace('"', "'"))
            try:
                args = json.loads(rendered) if rendered.strip() else {}
            except json.JSONDecodeError:
                args = {"query": query.strip()}

            tname = step.tool_name
            out_text = ""
            if tname == "knowledge_search":
                hits = kstore.search(str(args.get("query") or query), top_k=int(args.get("top_k", 4)))
                out_text = "\n".join(f"- {h.source}: {h.content[:220]}" for h in hits) or "No matching local chunks."
            elif tname == "knowledge_store":
                n = kstore.store_text(str(args.get("content") or last_output), source=str(args.get("source") or f"skill:{skill.name}"))
                out_text = f"Stored {n} chunk(s) in local OpenJarvis knowledge base."
            elif tname == "academic_search":
                papers = search_academic_papers(str(args.get("query") or query), limit=int(args.get("limit", 5)))
                out_text = "\n".join(f"- {p['title']} ({p['year']}) — {p['url']}" for p in papers) or "No papers retrieved."
            elif tname == "morning_digest" and toolset is not None:
                res = MorningDigestAgent(toolset).run()
                out_text = str(res.get("message") or "")
            elif tname == "create_sticky_note" and toolset is not None:
                res = toolset.create_sticky_note(
                    title=str(args.get("title") or skill.name.title()),
                    content=str(args.get("content") or last_output or query),
                )
                out_text = str(res.get("message") or "Created sticky note.")
            elif tname == "think":
                out_text = str(args.get("thought") or last_output or query)
            elif toolset is not None and hasattr(toolset, tname):
                res = getattr(toolset, tname)(**args)
                out_text = str(res.get("message") or res)
            else:
                out_text = f"Completed step {tname}."

            ctx_vars[step.output_key] = out_text
            if tname != "knowledge_store" or not last_output:
                last_output = out_text
            step_log.append(tname)

        return {
            "ok": True,
            "skill": skill.name,
            "steps_run": step_log,
            "badge": f"🧩 OpenJarvis Skill: {skill.name}",
            "message": last_output or f"Completed OpenJarvis skill '{skill.name}'.",
        }
