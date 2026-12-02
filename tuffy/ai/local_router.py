"""Zero-API-key Local Instant Mode router so Tuffy works out-of-the-box like Bixby/Siri.

Handles everyday desktop commands immediately without needing a Gemini API key or
cloud backend: brightness, volume, opening ALL Windows/Store apps, winget updates,
sticky notes, laptop file search, timers, live typing into Word/PPT/Excel/OneNote,
window switching, web search, battery, time/date, screenshots, and creator info.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from tuffy.tools.registry import TuffyToolset


@dataclass
class LocalRouteResult:
    """Result returned by LocalIntentRouter."""

    handled: bool
    text: str
    badges: list[str] = field(default_factory=list)
    executed_tools: list[dict[str, Any]] = field(default_factory=list)


class LocalIntentRouter:
    """Fast local NLU & command dispatcher for zero-key Bixby/Siri-style operation."""

    def __init__(self, toolset: TuffyToolset) -> None:
        self.tools = toolset

    def _run(self, fn_name: str, **kwargs: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        fn = getattr(self.tools, fn_name)
        res = fn(**kwargs)
        return res, [{"name": fn_name, "args": kwargs, "result": res}]

    def handle(self, user_text: str) -> LocalRouteResult:
        raw = user_text.strip()
        lower = raw.lower()
        cleaned = re.sub(r"^(?:please|can you|could you|hey tuffy|tuffy|taffy)\s*,?\s*", "", lower).strip()

        # 1. Creator & identity
        if re.search(r"\b(who created you|who made you|who built you|your creator|who is your creator|who designed you)\b", cleaned):
            return LocalRouteResult(
                handled=True,
                text="I was created by Vivencio Michael Araneta!",
            )

        if re.search(r"^(hi|hello|hey|good morning|good afternoon|good evening|what'?s up)\b", cleaned) and len(cleaned.split()) <= 4:
            return LocalRouteResult(
                handled=True,
                text="Hey there! What can I do for you today?",
            )

        if re.search(r"\b(thank you|thanks|thx)\b", cleaned) and len(cleaned.split()) <= 5:
            return LocalRouteResult(
                handled=True,
                text="You're welcome! Just call out 'Tuffy' anytime.",
            )

        if re.search(r"\b(what can you do|who are you|help me)\b", cleaned) and len(cleaned.split()) <= 6:
            return LocalRouteResult(
                handled=True,
                text=(
                    "I'm Tuffy, created by Vivencio Michael Araneta! Right out of the box I can open or update any app, "
                    "adjust brightness and volume, place sticky notes, search your laptop files, set timers, type into "
                    "Word, PowerPoint, Excel, or OneNote, and search the web. Add a Gemini API key or Cloud Backend in "
                    "Settings to also unlock AI screen review and essay writing!"
                ),
            )

        # 2. Brightness control
        if "brightness" in cleaned or re.search(r"\b(dim|brighten)\s+(the\s+)?(screen|display|laptop)\b", cleaned):
            if re.search(r"\b(what|check|current|get)\b", cleaned):
                res, log = self._run("get_screen_brightness")
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

            # Relative adjustment: "increase brightness by 20" / "turn brightness down 15"
            rel_up = re.search(r"\b(increase|raise|up|brighter|higher)\b.*?(\d{1,3})\s*%?", cleaned)
            rel_dn = re.search(r"\b(decrease|lower|down|dimmer|reduce)\b.*?(\d{1,3})\s*%?", cleaned)
            if rel_up and "to " not in cleaned:
                res, log = self._run("adjust_screen_brightness", delta=int(rel_up.group(2)))
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)
            if rel_dn and "to " not in cleaned:
                res, log = self._run("adjust_screen_brightness", delta=-int(rel_dn.group(2)))
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)
            if re.search(r"\b(brighter|turn it up|brightness up)\b", cleaned) and not re.search(r"\d", cleaned):
                res, log = self._run("adjust_screen_brightness", delta=15)
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)
            if re.search(r"\b(dimmer|turn it down|brightness down)\b", cleaned) and not re.search(r"\d", cleaned):
                res, log = self._run("adjust_screen_brightness", delta=-15)
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

            res, log = self._run("set_screen_brightness", level=cleaned)
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        # 3. Volume & mute
        if re.search(r"\bunmute\b", cleaned):
            res, log = self._run("mute_system_audio", muted=False)
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)
        if re.search(r"\bmute\b", cleaned):
            res, log = self._run("mute_system_audio", muted=True)
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)
        if "volume" in cleaned:
            m_vol = re.search(r"(\d{1,3})\s*%?", cleaned)
            if m_vol:
                res, log = self._run("set_system_volume", level=int(m_vol.group(1)))
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)
            if "high" in cleaned or "max" in cleaned:
                res, log = self._run("set_system_volume", level=85)
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)
            if "low" in cleaned:
                res, log = self._run("set_system_volume", level=20)
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        # 4. Sticky Notes (create, list, delete)
        if "sticky note" in cleaned or "sticky notes" in cleaned or re.search(r"\bplace\s+a?\s*note\b", cleaned):
            if re.search(r"\b(list|show|what are|read)\b", cleaned) and not re.search(r"\b(place|create|add|new|make)\b", cleaned):
                res, log = self._run("list_sticky_notes")
                notes = res.get("notes") or []
                if not notes:
                    return LocalRouteResult(True, "You don't have any sticky notes on your desktop yet.", list(self.tools.ctx.badges), log)
                summary = "\n".join(f"• {n['title']}: {n['content']}" for n in notes[:6])
                return LocalRouteResult(True, f"Here are your sticky notes:\n{summary}", list(self.tools.ctx.badges), log)

            m_del = re.search(r"\b(?:delete|remove|close)\s+(?:the\s+)?sticky\s+notes?\s+(.+)$", cleaned)
            if m_del:
                res, log = self._run("delete_sticky_note", identifier=m_del.group(1).strip())
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

            if re.search(r"\b(place|create|add|new|make|put)\b", cleaned):
                due = "Tomorrow" if "tomorrow" in cleaned else ("Today" if "today" in cleaned else "")
                title = "To-Do for Tomorrow" if due == "Tomorrow" else "Sticky Note"
                # Extract content after colon or after 'saying/that/put/for tomorrow'
                body = ""
                if ":" in raw:
                    body = raw.split(":", 1)[1].strip()
                else:
                    m_body = re.search(r"(?:saying|that says|with|put|for tomorrow|for today)\s+(.+)$", raw, re.I)
                    body = m_body.group(1).strip() if m_body else "To-do items"
                items = [x.strip() for x in re.split(r",|\band\b", body) if x.strip()]
                formatted = "\n".join(f"- [ ] {it}" for it in items) if len(items) > 1 else f"- [ ] {body}"
                res, log = self._run("create_sticky_note", title=title, content=formatted, due_label=due, color="yellow")
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        # 5. Timers
        if "timer" in cleaned:
            if re.search(r"\b(cancel|stop|clear)\b", cleaned):
                res, log = self._run("cancel_all_timers")
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)
            m_min = re.search(r"(\d+(?:\.\d+)?)\s*(minute|min|minutes|mins|second|sec|seconds|secs|hour|hours|hr)", cleaned)
            if m_min:
                val = float(m_min.group(1))
                unit = m_min.group(2)
                minutes = val * 60.0 if unit.startswith("h") else (val / 60.0 if unit.startswith("s") else val)
                m_lbl = re.search(r"\bfor\s+([a-z0-9 ]+)$", cleaned)
                label = m_lbl.group(1).strip().title() if m_lbl else "Timer"
                res, log = self._run("set_timer", minutes=minutes, label=label)
                return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        # 6. Check / Update Windows apps (winget)
        if re.search(r"\b(check|list|any)\b.*\b(app\s+)?updates?\b", cleaned):
            res, log = self._run("check_app_updates")
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)
        m_upd = re.match(r"^(?:update|upgrade)\s+(.+)$", cleaned)
        if m_upd:
            target = m_upd.group(1).strip()
            res, log = self._run("update_application", app_name=target)
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        # 7. Live Typing into Word, PowerPoint, Excel, OneNote, or active app
        m_type = re.match(r"^(?:type|write)\s+(.+?)(?:\s+(?:in|into|on)\s+(word|powerpoint|ppt|excel|onenote|[a-z0-9 ]+))?$", raw, re.I)
        if m_type and not re.search(r"\b(essay|paragraph|article|story|report|summary|about)\b", cleaned):
            text_to_type = m_type.group(1).strip().strip("\"'")
            target = (m_type.group(2) or "").strip()
            t_low = target.lower()
            if t_low == "word":
                res, log = self._run("write_in_word", content=text_to_type)
            elif t_low == "onenote":
                res, log = self._run("write_in_onenote", content=text_to_type)
            elif t_low == "excel":
                res, log = self._run("write_in_excel", cell="A1", value=text_to_type)
            else:
                res, log = self._run("type_text_into_app", text=text_to_type, target_app=target)
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        # 8. Web search
        m_web = re.match(r"^search\s+(?:(google|youtube|wikipedia|scholar|github)\s+(?:for\s+)?)?(.+)$", cleaned)
        if m_web and "file" not in cleaned and "folder" not in cleaned:
            site = m_web.group(1) or "google"
            q = m_web.group(2).strip()
            res, log = self._run("search_web", query=q, site=site)
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        # 9. Search laptop files
        m_find = re.match(r"^(?:find|search\s+files?\s+for|locate)\s+(.+)$", cleaned)
        if m_find:
            q = re.sub(r"\b(my|file|files|on my laptop|on laptop)\b", "", m_find.group(1)).strip()
            res, log = self._run("search_laptop_files", query=q)
            results = res.get("results") or []
            if not results:
                return LocalRouteResult(True, f"I couldn't find any files matching '{q}'.", list(self.tools.ctx.badges), log)
            top = "\n".join(f"• {r['name']} ({r['path']})" for r in results[:5])
            return LocalRouteResult(
                True,
                f"I found {len(results)} file(s):\n{top}\nDo you want me to open the first one?",
                list(self.tools.ctx.badges),
                log,
            )

        # 10. Switch / focus window
        m_focus = re.match(r"^(?:switch to|focus|go to)\s+(.+)$", cleaned)
        if m_focus:
            res, log = self._run("focus_window", title_query=m_focus.group(1).strip())
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        # 11. Open website or ANY installed app
        m_open = re.match(r"^(?:open|launch|start|run)\s+(.+)$", cleaned)
        if m_open:
            target = m_open.group(1).strip()
            if re.search(r"\.(com|org|net|edu|io|gov|ai)\b", target) or target.startswith(("http://", "https://")):
                res, log = self._run("open_website", url=target)
            elif target in ("desktop", "documents", "downloads", "pictures", "music", "videos"):
                res, log = self._run("open_laptop_file", path=target)
            else:
                res, log = self._run("open_application", app_name=target)
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        # 12. Time, Date, Battery, Screenshot
        if re.search(r"\b(what time|current time|time is it|what'?s the date|today'?s date|what day is)\b", cleaned):
            res, log = self._run("get_current_time_and_date")
            return LocalRouteResult(True, res.get("message") or "", list(self.tools.ctx.badges), log)

        if re.search(r"\b(battery|charge|charging)\b", cleaned):
            res, log = self._run("get_laptop_battery")
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        if re.search(r"\b(take a screenshot|save screenshot|screenshot)\b", cleaned):
            res, log = self._run("save_desktop_screenshot")
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        # 13. Explicit "remember that X is Y"
        m_rem = re.match(r"^remember\s+(?:that\s+)?(.+?)\s+is\s+(.+)$", cleaned)
        if m_rem:
            res, log = self._run("remember_preference", key=m_rem.group(1).strip(), value=m_rem.group(2).strip())
            return LocalRouteResult(True, res.get("message") or res.get("error", ""), list(self.tools.ctx.badges), log)

        # Not a local deterministic command -> needs Gemini AI (API key or Hosted Tuffy Cloud Backend)
        return LocalRouteResult(
            handled=False,
            text=(
                "I'm currently in Local Instant Mode (zero API key needed for apps, brightness, volume, "
                "sticky notes, timers, file search, updates, and direct typing). To unlock full AI screen "
                "review, essay writing, and complex multi-step reasoning, add a free Gemini API key or a "
                "Tuffy Cloud Backend URL in ⚙ Settings!"
            ),
        )
