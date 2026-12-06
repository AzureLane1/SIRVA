"""Zero-API-key Local Instant Mode router so Sirva works out-of-the-box like Siri & Bixby.

Handles everyday desktop & Siri commands immediately without needing a Gemini API key or
cloud backend: live in-overlay News, Weather, Knowledge Lookup, Dictionary, Calculator,
Currency/Unit Converter, World Clock, Media Playback, Alarms, Coin/Dice/Jokes, brightness,
volume, opening/updating ALL Windows/Store apps, sticky notes, laptop file search, timers,
live typing into Word/PPT/Excel/OneNote, window switching, battery, time/date, and screenshots.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from sirva.tools.registry import SirvaToolset


@dataclass
class LocalRouteResult:
    """Result returned by LocalIntentRouter."""

    handled: bool
    text: str
    badges: list[str] = field(default_factory=list)
    executed_tools: list[dict[str, Any]] = field(default_factory=list)
    rich_card: dict[str, Any] | None = None


class LocalIntentRouter:
    """Fast local NLU & command dispatcher for zero-key Siri/Bixby-style operation."""

    _last_found_files: list[dict[str, Any]] = []

    def __init__(self, toolset: SirvaToolset) -> None:
        self.tools = toolset

    def _run(self, fn_name: str, **kwargs: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        fn = getattr(self.tools, fn_name)
        res = fn(**kwargs)
        return res, [{"name": fn_name, "args": kwargs, "result": res}]

    def _ok(self, res: dict[str, Any], log: list[dict[str, Any]], fallback_text: str = "") -> LocalRouteResult:
        return LocalRouteResult(
            handled=True,
            text=res.get("message") or res.get("error") or fallback_text,
            badges=list(self.tools.ctx.badges),
            executed_tools=log,
            rich_card=self.tools.ctx.rich_card,
        )

    def _try_trained_intent(self, phrase: str, min_conf: float = 0.52) -> LocalRouteResult | None:
        """Dispatch natural user phrasing using Sirva's pre-trained + self-trained online classifier."""
        if not phrase:
            return None
        if self.tools.ctx.memory is not None:
            label, _score = self.tools.ctx.memory.predict_intent(phrase, min_confidence=min_conf)
        else:
            from sirva.memory.presets import OnlineIntentClassifier

            label, _score = OnlineIntentClassifier().predict(phrase, min_confidence=min_conf)

        if not label:
            return None

        if label.startswith("preset_off:"):
            preset_name = label.split(":", 1)[1]
            res, log = self._run("stop_preset_mode", preset_name=preset_name)
            return self._ok(res, log)

        if label.startswith("preset:"):
            from sirva.memory.presets import is_mode_deactivation_phrase

            preset_name = label.split(":", 1)[1]
            if is_mode_deactivation_phrase(phrase):
                res, log = self._run("stop_preset_mode", preset_name=preset_name)
            else:
                res, log = self._run("run_preset_mode", preset_name=preset_name)
            return self._ok(res, log)

        dispatch_map: dict[str, tuple[str, dict[str, Any]]] = {
            "check_battery_health": ("check_battery_health", {}),
            "get_system_status": ("get_system_status", {}),
            "get_network_info": ("get_network_info", {}),
            "list_top_processes": ("list_top_processes", {}),
            "dim_screen": ("adjust_screen_brightness", {"delta": -20}),
            "brighten_screen": ("adjust_screen_brightness", {"delta": 20}),
            "lock_screen": ("lock_screen", {}),
            "sleep_computer": ("sleep_computer", {}),
            "show_desktop": ("show_desktop", {}),
            "media_pause": ("control_media", {"action": "pause"}),
            "media_play": ("control_media", {"action": "play"}),
            "media_next": ("control_media", {"action": "next"}),
            "media_prev": ("control_media", {"action": "previous"}),
            "get_news": ("get_news", {"topic": ""}),
            "get_weather": ("get_weather", {"city": ""}),
            "coin_flip": ("flip_coin_or_roll_dice", {"mode": "coin"}),
            "roll_dice": ("flip_coin_or_roll_dice", {"mode": "dice", "sides": 6}),
            "tell_joke": ("tell_joke", {}),
            "get_time": ("get_current_time_and_date", {}),
            "get_battery": ("get_laptop_battery", {}),
            "save_screenshot": ("save_desktop_screenshot", {}),
        }
        target = dispatch_map.get(label)
        if target is None:
            return None
        fn_name, kwargs = target
        res, log = self._run(fn_name, **kwargs)
        return self._ok(res, log)

    def handle(self, user_text: str, *, fast_path: bool = False) -> LocalRouteResult:
        """Route deterministic desktop & Siri commands locally.

        * ``fast_path=True``: Ultra-fast (<30ms) shortcut used even when Gemini AI is online
          for crisp, single-intent commands (brightness, volume, open app, media, timers,
          alarms, news, weather, define, math, conversions, world clock, battery, time).
        * ``fast_path=False``: Full Local / Offline mode including sticky notes, file search,
          app updates, direct typing, knowledge lookup, and multi-step 'and'/'then' chaining.
        """
        raw = user_text.strip()
        if not raw:
            return LocalRouteResult(handled=False, text="")

        from sirva.voice.accent import normalize_accented_transcript

        raw = normalize_accented_transcript(raw, include_wake=False).normalized

        # Offline multi-step support: e.g. "set brightness to 40% and pause music"
        if not fast_path and "sticky note" not in raw.lower() and re.search(r"\b(?:and\s+then|then|and)\b", raw, re.I):
            parts = [p.strip() for p in re.split(r"\b(?:and\s+then|then|and)\b", raw, flags=re.I) if p.strip()]
            if 2 <= len(parts) <= 4:
                step_results: list[LocalRouteResult] = []
                all_logs: list[dict[str, Any]] = []
                for part in parts:
                    sub = self._handle_single(part, fast_path=False)
                    if sub.handled:
                        step_results.append(sub)
                        all_logs.extend(sub.executed_tools)
                if len(step_results) >= 2:
                    combined_text = " ".join(r.text for r in step_results if r.text)
                    return LocalRouteResult(
                        handled=True,
                        text=combined_text,
                        badges=list(self.tools.ctx.badges),
                        executed_tools=all_logs,
                        rich_card=self.tools.ctx.rich_card,
                    )

        return self._handle_single(raw, fast_path=fast_path)

    def _handle_single(self, raw: str, *, fast_path: bool = False) -> LocalRouteResult:
        lower = raw.lower()
        cleaned = re.sub(r"^(?:please|can you|could you|hey sirva|sirva|serva|silva|sirba)\s*,?\s*", "", lower).strip()
        cleaned_no_q = cleaned.rstrip("?!. ")

        # In fast_path mode (when Gemini AI is online), NEVER hijack multi-step commands (including
        # comma-separated commands like "Open Word, write me a 4 paragraph essay..., humanize it") or
        # creative writing / analysis prompts — let Gemini execute all steps intelligently!
        if fast_path:
            if re.search(r"\b(?:and\s+then|then|also)\b", cleaned_no_q):
                return LocalRouteResult(handled=False, text="")
            _action_verbs = (
                r"(?:open|close|quit|set|turn|dim|brighten|mute|unmute|pause|play|resume|stop|skip|"
                r"check|create|place|add|make|search|find|lock|sleep|take|save|show|tell|define|"
                r"convert|calculate|write|type|draft|compose|humanize|rewrite|rephrase|summarize|"
                r"explain|edit|snap|sync|run|start|launch|update)"
            )
            if (
                re.search(rf"\band\s+{_action_verbs}\b", cleaned_no_q)
                and not re.search(r"\b(random number|pick a number|between \d+ and \d+)\b", cleaned_no_q)
            ):
                return LocalRouteResult(handled=False, text="")
            # Comma / semicolon chained actions: "Open Word, write me a 4 paragraph essay..., humanize it"
            if re.search(rf"[;,]\s*(?:and\s+)?(?:please\s+)?{_action_verbs}\b", cleaned_no_q):
                return LocalRouteResult(handled=False, text="")
            # Unpunctuated chained open + action: "open word write me an essay about AI"
            if re.match(
                r"^(?:open|launch|start)\s+[a-z0-9 ]{1,24}\s+(?:write|type|draft|compose|create|add|make|search|find|read|summarize|humanize|rewrite)\b",
                cleaned_no_q,
            ):
                return LocalRouteResult(handled=False, text="")
            # AI writing, editing, humanizing, and analytical prompts always belong to Gemini
            if (
                re.search(
                    r"\b(essay|paragraphs?|articles?|poems?|stories|story|cover\s+letter|humanize|rewrite|rephrase|paraphrase|"
                    r"summarize|brainstorm|compare|analyze|explain\s+how|explain\s+why|"
                    r"write\s+(?:me\s+)?(?:a|an|the|\d+)|draft\s+(?:a|an|me)|compose\s+(?:a|an|me)|"
                    r"add\s+(?:a\s+)?slide|make\s+(?:a\s+)?slide|create\s+(?:a\s+)?(?:table|presentation|slides?|essay|report))\b",
                    cleaned_no_q,
                )
                and not re.search(r"\b(google\s+scholar|journal|journals|research\s+papers?|academic\s+papers?)\b", cleaned_no_q)
            ):
                return LocalRouteResult(handled=False, text="")

        # 1. Creator & identity
        if re.search(r"\b(who created you|who made you|who built you|your creator|who is your creator|who designed you)\b", cleaned):
            return LocalRouteResult(
                handled=True,
                text="I was created by Vivencio Michael Araneta!",
            )

        m_greet = re.match(r"^(good morning|good afternoon|good evening|good night|hi|hello|hey|what'?s up|how are you)\b", cleaned_no_q)
        if m_greet and len(cleaned_no_q.split()) <= 5:
            g = m_greet.group(1)
            if g in ("good morning", "good afternoon", "good evening"):
                from datetime import datetime

                now = datetime.now()
                t_str = now.strftime("%I:%M %p").lstrip("0")
                day_str = now.strftime("%A, %B %d")
                parts_msg = [f"{g.title()}! It's {t_str} on {day_str}."]
                try:
                    bat = self.tools.get_laptop_battery()
                    if bat.get("ok") and "percent" in bat:
                        plug = "Charging" if bat.get("plugged_in") else "On battery"
                        parts_msg.append(f"Battery is at {bat['percent']}% ({plug}).")
                except Exception:
                    pass
                try:
                    notes = self.tools.ctx.sticky_store.list_notes()
                    if notes:
                        parts_msg.append(f"You have {len(notes)} sticky note(s) — top reminder: {notes[0].title}.")
                except Exception:
                    pass
                parts_msg.append("How's your day starting off — want to catch up on weather, news, or jump into something?")
                return LocalRouteResult(handled=True, text=" ".join(parts_msg))
            # When online (fast_path=True), let Gemini respond naturally with full ongoing conversation
            # context instead of hijacking casual chat with flat canned strings!
            if not fast_path:
                if g == "good night":
                    return LocalRouteResult(
                        handled=True,
                        text="Good night! Hope you get some solid rest — want me to turn on Night Mode or set an alarm for tomorrow?",
                    )
                if g == "how are you":
                    return LocalRouteResult(
                        handled=True,
                        text="I'm doing great and running smoothly right here! How are you holding up today?",
                    )
                return LocalRouteResult(
                    handled=True,
                    text="Hey there! Good to hear from you — what's on your mind?",
                )

        if not fast_path and re.search(r"\b(thank you|thanks|thx)\b", cleaned) and len(cleaned.split()) <= 5:
            return LocalRouteResult(
                handled=True,
                text="Anytime! Glad I could help — let me know if anything else comes up.",
            )

        if not fast_path and re.search(r"\b(what can you do|who are you|help me)\b", cleaned) and len(cleaned.split()) <= 6:
            return LocalRouteResult(
                handled=True,
                text=(
                    "I'm Sirva, created by Vivencio Michael Araneta! I can chat and brainstorm with you, "
                    "check live news, weather, math, and conversions, control your apps, files, brightness, "
                    "volume, media, timers, sticky notes, and Office docs — even offline!"
                ),
            )

        # 1a. Live Online / Offline status check ("are you online or offline", "are you connected")
        if re.search(r"\b(are\s+you\s+online|are\s+you\s+offline|online\s+or\s+offline|offline\s+or\s+online|internet\s+status|connection\s+status)\b", cleaned):
            from sirva.voice.offline_stt import is_internet_available

            online = is_internet_available(force_check=True)
            if online:
                return LocalRouteResult(
                    handled=True,
                    text="I'm **online** right now — connected to Gemini 4 Hydrogen Cloud AI, with offline Vosk voice & local controls ready as backup!",
                    badges=["🟢 Online • Gemini 4"],
                )
            return LocalRouteResult(
                handled=True,
                text="I'm currently **offline**, running in 100% Local Instant Mode — apps, brightness, volume, files, Smart Modes, sticky notes, timers, math, and offline knowledge still work!",
                badges=["📴 Offline Mode"],
            )

        # 1a-i. OpenJarvis Local-First Engine, Deep Research, Daily Digest, TOML Skills & FTS5 Knowledge!
        if re.search(r"\b(open\s*jarvis\s+status|check\s+open\s*jarvis|local\s+ai\s+status|ollama\s+status)\b", cleaned_no_q):
            res, log = self._run("get_openjarvis_status")
            return self._ok(res, log)

        if re.search(r"\b(morning\s+digest|daily\s+digest|daily\s+briefing|morning\s+briefing)\b", cleaned_no_q):
            res, log = self._run("run_morning_digest")
            return self._ok(res, log)

        m_dr = re.match(r"^(?:run\s+)?(?:deep\s+research|research\s+deeply|open\s*jarvis\s+research)\s+(?:on\s+|about\s+)?(.+)$", cleaned_no_q)
        if m_dr:
            res, log = self._run("deep_research_topic", topic=m_dr.group(1).strip())
            return self._ok(res, log)

        if re.search(r"\b(list|show)\s+(?:my\s+|all\s+)?(?:open\s*jarvis\s+)?skills\b", cleaned_no_q):
            res, log = self._run("list_openjarvis_skills")
            return self._ok(res, log)

        m_sk = re.match(r"^(?:run|use|execute)\s+(?:the\s+)?(?:open\s*jarvis\s+)?skill\s+([a-z0-9_-]+)(?:\s+(?:on|for|about|with)?\s*(.+))?$", cleaned_no_q)
        if m_sk:
            res, log = self._run("run_openjarvis_skill", skill_name=m_sk.group(1).strip(), query=(m_sk.group(2) or "").strip())
            return self._ok(res, log)

        m_idx = re.match(r"^index\s+(?:my\s+|the\s+|folder\s+)?(.+)$", cleaned_no_q)
        if m_idx and not re.search(r"\b(price|stock|market)\b", cleaned_no_q):
            res, log = self._run("index_local_knowledge", path=m_idx.group(1).strip())
            return self._ok(res, log)

        m_ks = re.match(r"^(?:search|query)\s+(?:my\s+)?(?:local\s+)?(?:knowledge|indexed\s+docs?|knowledge\s+base)\s+(?:for\s+)?(.+)$", cleaned_no_q)
        if m_ks:
            res, log = self._run("search_local_knowledge", query=m_ks.group(1).strip())
            return self._ok(res, log)

        # 1a-ii. J.A.R.V.I.S. Holographic HUD Mode & Full Diagnostics (<20ms!)
        if re.search(r"\b(jarvis|stark\s+hud|arc\s+reactor|holographic\s+hud|open\s+hud|show\s+hud|close\s+hud|hide\s+hud|hud\s+mode)\b", cleaned):
            from sirva.memory.presets import is_mode_deactivation_phrase

            enable_hud = not is_mode_deactivation_phrase(cleaned) and not re.search(r"\b(hide)\b", cleaned)
            res, log = self._run("toggle_jarvis_hud", enabled=enable_hud)
            return self._ok(res, log)

        if re.search(r"\b(run\s+(?:full\s+)?diagnostics?|system\s+diagnostics?|full\s+diagnostic|jarvis\s+scan)\b", cleaned):
            res, log = self._run("run_jarvis_diagnostics")
            return self._ok(res, log)

        # 1b. Windows Auto-Startup toggle
        if re.search(r"\b(auto[\s-]?start|start\s+with\s+windows|run\s+on\s+startup|start\s+on\s+boot)\b", cleaned):
            disable = bool(re.search(r"\b(disable|turn\s+off|stop|don'?t|do\s+not|remove)\b", cleaned))
            res, log = self._run("set_auto_startup", enabled=not disable)
            return self._ok(res, log)

        # 2. Siri Fun Utilities: Coin Flip, Dice Roll, Random Number, Jokes
        if re.search(r"\b(flip a coin|toss a coin|heads or tails)\b", cleaned):
            res, log = self._run("flip_coin_or_roll_dice", mode="coin")
            return self._ok(res, log)

        m_dice = re.search(r"\broll\s+(?:a\s+)?(?:d(\d+)|(\d+)[\s-]sided\s+di(?:ce|e)|di(?:ce|e))\b", cleaned)
        if m_dice:
            sides = int(m_dice.group(1) or m_dice.group(2) or 6)
            res, log = self._run("flip_coin_or_roll_dice", mode="dice", sides=sides)
            return self._ok(res, log)

        m_rand = re.search(r"\b(?:random number|pick a number)(?:.*?\b(?:to|and|between\s+\d+\s+and)\s+(\d+))?", cleaned)
        if m_rand:
            hi = int(m_rand.group(1) or 100)
            res, log = self._run("flip_coin_or_roll_dice", mode="random", max_num=hi)
            return self._ok(res, log)

        if re.search(r"\b(tell me a joke|tell a joke|say a joke|make me laugh)\b", cleaned):
            res, log = self._run("tell_joke")
            return self._ok(res, log)

        # 3. Media Playback Controls (Play / Pause / Next / Previous / Stop)
        if re.search(r"\b(pause|resume|play)\s+(the\s+)?(music|song|track|video|media|spotify|audio)\b", cleaned) or cleaned_no_q in ("pause", "resume", "play music", "pause music", "stop music", "next song", "skip song", "next track", "previous song", "previous track"):
            if "next" in cleaned or "skip" in cleaned:
                act = "next"
            elif "prev" in cleaned or "back" in cleaned:
                act = "previous"
            elif "stop" in cleaned:
                act = "stop"
            else:
                act = "play"
            res, log = self._run("control_media", action=act)
            return self._ok(res, log)
        if re.search(r"\b(next|skip|previous|prev)\s+(the\s+)?(song|track|music|video)\b", cleaned):
            act = "next" if ("next" in cleaned or "skip" in cleaned) else "previous"
            res, log = self._run("control_media", action=act)
            return self._ok(res, log)

        # 4. Clock Alarms (e.g., "set an alarm for 7:30 AM", "wake me up at 6 PM")
        m_alarm = re.search(r"\b(?:set\s+(?:an?\s+)?alarm|wake\s+me\s+up)\s+(?:for|at)\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b", cleaned)
        if m_alarm:
            time_str = m_alarm.group(1).strip()
            m_lbl = re.search(r"\b(?:called|named|labeled)\s+([a-z0-9 ]+)$", cleaned_no_q)
            label = m_lbl.group(1).strip().title() if m_lbl else "Alarm"
            res, log = self._run("set_alarm", time_str=time_str, label=label)
            return self._ok(res, log)

        # 5. Native Siri Live News Card (NO browser tab!)
        if (
            re.search(r"\b(news|headlines)\b", cleaned)
            and not re.search(r"\b(open|browser|chrome|edge|website|fake\s+news|explain|what\s+is\s+fake)\b", cleaned)
            and len(cleaned_no_q.split()) <= 10
        ):
            topic = re.sub(
                r"\b(show me|give me|get|fetch|read|check|tell me|what'?s|what is|are|the|latest|today'?s|top|breaking|current|news|headlines|about|on|for|in|today)\b",
                " ",
                cleaned_no_q,
            )
            topic = re.sub(r"\s+", " ", topic).strip()
            res, log = self._run("get_news", topic=topic)
            return self._ok(res, log)

        # 6. Native Siri Live Weather & 3-Day Forecast Card (NO browser tab!)
        if (
            re.search(r"\b(weather|forecast|temperature|is it raining|will it rain)\b", cleaned)
            and not re.search(r"\b(affect|affects|effect|explain|how\s+does|why\s+does|microgreens|plants?|grow)\b", cleaned)
            and len(cleaned_no_q.split()) <= 10
        ):
            m_city = re.search(r"\b(?:in|for|at)\s+([a-zA-Z][a-zA-Z\s\-]{1,40})$", cleaned_no_q)
            city = m_city.group(1).strip() if m_city else ""
            city = re.sub(r"\b(today|tomorrow|right now|now|outside)\b", "", city).strip()
            res, log = self._run("get_weather", city=city)
            return self._ok(res, log)

        # 7. Native Siri Dictionary Card
        m_def = (
            re.match(r"^(?:define|definition\s+of|meaning\s+of)\s+([a-zA-Z\-]+)$", cleaned_no_q)
            or re.match(r"^what\s+does\s+([a-zA-Z\-]+)\s+mean$", cleaned_no_q)
        )
        if m_def:
            res, log = self._run("define_word", word=m_def.group(1).strip())
            return self._ok(res, log)

        # 8. Native Siri Currency & Unit Converter Card
        m_conv = re.search(
            r"(?:convert\s+|how\s+(?:much|many)\s+(?:is|are)\s+)?(\d+(?:\.\d+)?)\s*([a-zA-Z°$€£¥₱]+)\s+(?:to|in|into)\s+([a-zA-Z°$€£¥₱]+)\b",
            cleaned_no_q,
        )
        if m_conv and "brightness" not in cleaned and "volume" not in cleaned and "timer" not in cleaned:
            amount = float(m_conv.group(1))
            from_u = m_conv.group(2)
            to_u = m_conv.group(3)
            res, log = self._run("convert_currency_or_units", amount=amount, from_unit=from_u, to_unit=to_u)
            if res.get("ok"):
                return self._ok(res, log)

        # 9. Native Siri Calculator Card (math & percentages)
        m_math = re.match(
            r"^(?:calculate|compute|solve|what'?s|what\s+is)\s+([\d\s\+\-\*\/\%\(\)\.\^×÷a-z]+)$",
            cleaned_no_q,
        )
        math_candidate = m_math.group(1).strip() if m_math else (cleaned_no_q if re.match(r"^[\d\.\(\)\s]+[\+\-\*\/\^×÷%][\d\.\(\)\s\+\-\*\/\^×÷%a-z]+$", cleaned_no_q) else "")
        if math_candidate and re.search(r"\d", math_candidate) and re.search(r"(\+|\-|\*|\/|\^|×|÷|%|percent\s+of|\btimes\b|\bplus\b|\bminus\b|\bdivided\s+by\b|\bsqrt\b)", math_candidate):
            res, log = self._run("calculate_math", expression=math_candidate)
            if res.get("ok"):
                return self._ok(res, log)

        # 10. Native Siri World Clock Card (must run BEFORE local time check!)
        m_wclock = re.search(r"\b(?:what(?:'s| is)?\s+the\s+time|what\s+time\s+is\s+it|current\s+time|time)\s+in\s+([a-zA-Z][a-zA-Z\s\/\-]{1,40})$", cleaned_no_q)
        if m_wclock:
            res, log = self._run("get_world_clock", city=m_wclock.group(1).strip())
            return self._ok(res, log)

        # 11. Brightness control
        if "brightness" in cleaned or re.search(r"\b(dim|brighten)\s+(the\s+)?(screen|display|laptop)\b", cleaned):
            if re.search(r"\b(what|check|current|get)\b", cleaned):
                res, log = self._run("get_screen_brightness")
                return self._ok(res, log)

            rel_up = re.search(r"\b(increase|raise|up|brighter|higher)\b.*?(\d{1,3})\s*%?", cleaned)
            rel_dn = re.search(r"\b(decrease|lower|down|dimmer|reduce)\b.*?(\d{1,3})\s*%?", cleaned)
            if rel_up and "to " not in cleaned:
                res, log = self._run("adjust_screen_brightness", delta=int(rel_up.group(2)))
                return self._ok(res, log)
            if rel_dn and "to " not in cleaned:
                res, log = self._run("adjust_screen_brightness", delta=-int(rel_dn.group(2)))
                return self._ok(res, log)
            if re.search(r"\b(brighter|turn it up|brightness up)\b", cleaned) and not re.search(r"\d", cleaned):
                res, log = self._run("adjust_screen_brightness", delta=15)
                return self._ok(res, log)
            if re.search(r"\b(dimmer|turn it down|brightness down)\b", cleaned) and not re.search(r"\d", cleaned):
                res, log = self._run("adjust_screen_brightness", delta=-15)
                return self._ok(res, log)

            res, log = self._run("set_screen_brightness", level=cleaned)
            return self._ok(res, log)

        # 12. Volume & mute
        if re.search(r"\bunmute\b", cleaned) and len(cleaned_no_q.split()) <= 6:
            res, log = self._run("mute_system_audio", muted=False)
            return self._ok(res, log)
        if re.search(r"\bmute\b", cleaned) and len(cleaned_no_q.split()) <= 6:
            res, log = self._run("mute_system_audio", muted=True)
            return self._ok(res, log)
        if "volume" in cleaned:
            m_vol = re.search(r"(\d{1,3})\s*%?", cleaned)
            if m_vol:
                res, log = self._run("set_system_volume", level=int(m_vol.group(1)))
                return self._ok(res, log)
            if "high" in cleaned or "max" in cleaned:
                res, log = self._run("set_system_volume", level=85)
                return self._ok(res, log)
            if "low" in cleaned:
                res, log = self._run("set_system_volume", level=20)
                return self._ok(res, log)

        # 13. Timers (works in both fast_path & offline!)
        if "timer" in cleaned:
            if re.search(r"\b(cancel|stop|clear)\b", cleaned):
                res, log = self._run("cancel_all_timers")
                return self._ok(res, log)
            m_min = re.search(r"(\d+(?:\.\d+)?)\s*(minute|min|minutes|mins|second|sec|seconds|secs|hour|hours|hr)", cleaned)
            if m_min:
                val = float(m_min.group(1))
                unit = m_min.group(2)
                minutes = val * 60.0 if unit.startswith("h") else (val / 60.0 if unit.startswith("s") else val)
                m_lbl = re.search(r"\bfor\s+([a-z0-9 ]+)$", cleaned_no_q)
                label = m_lbl.group(1).strip().title() if m_lbl else "Timer"
                res, log = self._run("set_timer", minutes=minutes, label=label)
                return self._ok(res, log)

        # 14. Switch / focus window (never hijack "focus mode" / "focus preset" or multi-clause sentences!)
        m_focus = re.match(r"^(?:switch to|focus|go to)\s+(.+)$", cleaned_no_q)
        if m_focus and not re.match(r"^focus\s+(?:mode|preset)\b", cleaned_no_q):
            ftarget = m_focus.group(1).strip()
            if "," not in ftarget and ";" not in ftarget and len(ftarget.split()) <= 5:
                res, log = self._run("focus_window", title_query=ftarget)
                return self._ok(res, log)

        # 14b. Windows CMD Diagnostics (Battery Health, IP/Wi-Fi, Top Processes, Direct CMD) & Power Controls
        if re.search(r"\b(battery\s+health|battery\s+report|battery\s+wear|battery\s+cycle|battery\s+capacity|powercfg|healthy\s+is\s+my\s+battery)\b", cleaned):
            res, log = self._run("check_battery_health")
            return self._ok(res, log)

        if re.search(r"\b(my\s+ip|ip\s+address|ipconfig|wifi\s+signal|wifi\s+info|wifi\s+status|network\s+info|network\s+status)\b", cleaned):
            res, log = self._run("get_network_info")
            return self._ok(res, log)

        if re.search(r"\b(running\s+processes|top\s+processes|tasklist|eating\s+my\s+ram|using\s+my\s+ram|using\s+my\s+cpu|slowing\s+down\s+my\s+laptop)\b", cleaned):
            res, log = self._run("list_top_processes")
            return self._ok(res, log)

        m_cmd = re.match(r"^(?:run\s+cmd|cmd|run\s+command|command\s+prompt|terminal)\s+(.+)$", raw.strip(), re.I)
        if m_cmd:
            cmd_str = m_cmd.group(1).strip()
            res, log = self._run("run_cmd_command", command=cmd_str)
            return self._ok(res, log)

        if re.match(r"^(?:ping\s+\S+|systeminfo|netstat\b.*|nslookup\s+\S+|whoami|hostname|getmac|tracert\s+\S+|wmic\b.*)$", cleaned_no_q):
            res, log = self._run("run_cmd_command", command=cleaned_no_q)
            return self._ok(res, log)

        # 14c. Built-In Trainable Smart Mode Presets — supports BOTH turning ON and turning OFF!
        from sirva.memory.presets import DEFAULT_SMART_PRESETS, is_mode_deactivation_phrase

        # Generic mode exit ("normal mode", "default mode", "turn off mode", "exit mode", "off mode")
        if re.search(
            r"\b(?:back\s+to\s+normal(?:\s+mode)?|normal\s+mode|default\s+mode|(?:turn\s+off|switch\s+off|stop|exit|end|disable|deactivate|cancel|off)\s+(?:the\s+|this\s+|current\s+)?(?:mode|preset))\b",
            cleaned_no_q,
        ):
            res, log = self._run("stop_preset_mode", preset_name="")
            return self._ok(res, log)

        for preset_key in DEFAULT_SMART_PRESETS:
            if preset_key in cleaned_no_q:
                if is_mode_deactivation_phrase(cleaned_no_q):
                    res, log = self._run("stop_preset_mode", preset_name=preset_key)
                elif re.search(r"\btoggle\b", cleaned_no_q):
                    from sirva.tools.registry import get_active_preset

                    if get_active_preset() == preset_key:
                        res, log = self._run("stop_preset_mode", preset_name=preset_key)
                    else:
                        res, log = self._run("run_preset_mode", preset_name=preset_key)
                else:
                    res, log = self._run("run_preset_mode", preset_name=preset_key)
                return self._ok(res, log)

        # Natural short deactivation phrases ("stop studying", "done studying", "turn off study", "exit focus")
        m_short_off = re.match(
            r"^(?:off|turn\s+off|switch\s+off|stop|exit|end|disable|deactivate|cancel|done(?:\s+with)?)\s+(?:the\s+)?(study|studying|focus|focusing|deep\s+work|night\s+preset|presentation|presenting)$",
            cleaned_no_q,
        )
        if m_short_off:
            tok = m_short_off.group(1)
            short_map = {
                "study": "study mode",
                "studying": "study mode",
                "focus": "focus mode",
                "focusing": "focus mode",
                "deep work": "focus mode",
                "night preset": "night mode",
                "presentation": "presentation mode",
                "presenting": "presentation mode",
            }
            res, log = self._run("stop_preset_mode", preset_name=short_map.get(tok, ""))
            return self._ok(res, log)

        # 14d. System Monitor Card & Quick Windows Power Controls (100% offline, <25ms!)
        if re.search(r"\b(system status|system info|pc status|laptop status|check cpu|cpu usage|ram usage|memory usage|disk space|storage space|how much storage|how much space)\b", cleaned):
            res, log = self._run("get_system_status")
            return self._ok(res, log)
        if re.search(r"\b(lock my screen|lock screen|lock my laptop|lock laptop|lock pc|lock computer)\b", cleaned):
            res, log = self._run("lock_screen")
            return self._ok(res, log)
        if re.search(r"\b(put (?:my )?(?:laptop|pc|computer) to sleep|sleep mode|go to sleep)\b", cleaned):
            res, log = self._run("sleep_computer")
            return self._ok(res, log)
        if re.search(r"\b(show desktop|minimize all windows|clear desktop|hide all windows)\b", cleaned):
            res, log = self._run("show_desktop")
            return self._ok(res, log)

        # 14e. Google Drive / Cloud Sync & Smart Window Snapping & Clipboard Inspection
        if (
            re.search(r"\b(google\s+drive|cloud\s+sync|sync\s+(?:my\s+)?(?:data|memory|sirva|drive)|backup\s+(?:to\s+)?(?:google\s+)?drive)\b", cleaned)
            and not re.match(r"^(?:open|launch|go\s+to)\s+google\s+drive\b", cleaned_no_q)
        ):
            res, log = self._run("sync_google_drive")
            return self._ok(res, log)

        m_snap = re.search(r"\b(?:snap|tile|move)\s+(?:this\s+|the\s+)?window\s+(?:to\s+(?:the\s+)?)?(left|right)\b", cleaned)
        if m_snap:
            res, log = self._run("snap_active_window", direction=m_snap.group(1))
            return self._ok(res, log)
        if re.search(r"\b(maximize\s+(?:this\s+|the\s+)?window|full\s*screen\s+window)\b", cleaned):
            res, log = self._run("snap_active_window", direction="maximize")
            return self._ok(res, log)
        if re.search(r"\b(minimize\s+(?:this\s+|the\s+)?window)\b", cleaned):
            res, log = self._run("snap_active_window", direction="minimize")
            return self._ok(res, log)

        if re.search(r"\b(what\s+did\s+i\s+copy|show\s+(?:my\s+)?clipboard|read\s+(?:my\s+)?clipboard|what'?s\s+(?:in|on)\s+(?:my\s+)?clipboard)\b", cleaned):
            res, log = self._run("get_clipboard")
            return self._ok(res, log)

        # 15. Smart Open: Numbered follow-up -> Explicit File/Folder -> Installed App -> Automatic File Fallback!
        # Follow-up from a previous local Files Card ("open the first one", "open number 2", "open 2")
        m_pick = re.match(
            r"^(?:yes,?\s*)?(?:open\s+)?(?:the\s+)?(?:(first|1st|1|second|2nd|2|third|3rd|3|fourth|4th|4|fifth|5th|5)(?:\s+one|\s+file)?|number\s+(\d))$",
            cleaned_no_q,
        )
        if m_pick and LocalIntentRouter._last_found_files:
            ord_map = {"first": 0, "1st": 0, "1": 0, "second": 1, "2nd": 1, "2": 1, "third": 2, "3rd": 2, "3": 2, "fourth": 3, "4th": 3, "4": 3, "fifth": 4, "5th": 4, "5": 4}
            tok = m_pick.group(1) or m_pick.group(2)
            idx = ord_map.get(tok, int(tok) - 1 if tok and tok.isdigit() else 0)
            if 0 <= idx < len(LocalIntentRouter._last_found_files):
                chosen = LocalIntentRouter._last_found_files[idx]
                res, log = self._run("open_laptop_file", path=chosen["path"])
                return self._ok(res, log)

        m_open = re.match(r"^(?:open|launch|start|run)\s+(.+)$", cleaned_no_q)
        if m_open:
            target = m_open.group(1).strip()
            ambiguous_pronouns = {"it", "that", "this", "them", "the first one", "first one", "second one", "the file", "that file"}
            # Never hijack multi-clause / comma-chained instructions as a literal app name!
            is_multi_clause = ("," in target) or (";" in target)
            if not is_multi_clause and not (fast_path and target in ambiguous_pronouns):
                # 15a. Explicit website URL or popular web service shortcut ("open youtube", "open gmail")
                _popular_sites = {
                    "youtube": "https://www.youtube.com",
                    "yt": "https://www.youtube.com",
                    "youtube music": "https://music.youtube.com",
                    "google": "https://www.google.com",
                    "gmail": "https://mail.google.com",
                    "google mail": "https://mail.google.com",
                    "google drive": "https://drive.google.com",
                    "google docs": "https://docs.google.com",
                    "google sheets": "https://sheets.google.com",
                    "google slides": "https://slides.google.com",
                    "google maps": "https://maps.google.com",
                    "google calendar": "https://calendar.google.com",
                    "google translate": "https://translate.google.com",
                    "github": "https://github.com",
                    "facebook": "https://www.facebook.com",
                    "fb": "https://www.facebook.com",
                    "messenger": "https://www.messenger.com",
                    "instagram": "https://www.instagram.com",
                    "ig": "https://www.instagram.com",
                    "twitter": "https://x.com",
                    "x": "https://x.com",
                    "reddit": "https://www.reddit.com",
                    "tiktok": "https://www.tiktok.com",
                    "netflix": "https://www.netflix.com",
                    "chatgpt": "https://chatgpt.com",
                    "chat gpt": "https://chatgpt.com",
                    "gemini": "https://gemini.google.com",
                    "wikipedia": "https://www.wikipedia.org",
                    "amazon": "https://www.amazon.com",
                    "linkedin": "https://www.linkedin.com",
                    "twitch": "https://www.twitch.tv",
                    "pinterest": "https://www.pinterest.com",
                }
                if target in _popular_sites:
                    res, log = self._run("open_website", url=_popular_sites[target])
                    return self._ok(res, log)
                if re.search(r"\.(com|org|net|edu|io|gov|ai)\b", target) or target.startswith(("http://", "https://")):
                    res, log = self._run("open_website", url=target)
                    return self._ok(res, log)

                # 15b. Common folder shortcut
                if target in ("desktop", "documents", "downloads", "pictures", "music", "videos", "onedrive"):
                    res, log = self._run("open_laptop_file", path=target)
                    return self._ok(res, log)

                # 15c. Explicit file/folder open: "open a file green vision", "open my green vision pdf", "open folder green vision"
                explicit_file_pat = re.search(
                    r"\b(file|files|document|doc|pdf|ppt|pptx|powerpoint|presentation|slide|slides|excel|spreadsheet|sheet|folder|directory|video|photo|image)\b",
                    target,
                )
                # Don't treat "open powerpoint" or "open excel" or "open word" alone as a file search!
                bare_apps = {"powerpoint", "ppt", "word", "excel", "files", "file explorer", "photos", "videos", "music", "documents"}
                if explicit_file_pat and target not in bare_apps and len(target.split()) <= 8:
                    ext_map = {
                        "pdf": "pdf", "ppt": "pptx", "pptx": "pptx", "powerpoint": "pptx",
                        "presentation": "pptx", "slides": "pptx", "slide": "pptx",
                        "docx": "docx", "word": "docx", "excel": "xlsx", "spreadsheet": "xlsx",
                    }
                    ext = ""
                    for k, v in ext_map.items():
                        if re.search(rf"\b{k}\b", target):
                            ext = v
                            break
                    file_q = re.sub(
                        r"\b(a|an|the|my|file|files|document|doc|folder|directory|named|called|about|with|something|pdf|pptx|ppt|docx|xlsx|video|photo|image|presentation|slides?)\b",
                        " ",
                        target,
                    )
                    file_q = re.sub(r"\s+", " ", file_q).strip()
                    if file_q or ext:
                        res, log = self._run("find_and_open_file", query=file_q, extension=ext)
                        if res.get("results"):
                            LocalIntentRouter._last_found_files = list(res["results"])
                        return self._ok(res, log)

                # 15d. Check fast in-memory Windows app match first; if NOT an app, automatically search files!
                if len(target.split()) <= 5 or not fast_path:
                    from sirva.tools import apps as app_tools

                    if app_tools.resolve_app_match(target) is not None:
                        res, log = self._run("open_application", app_name=target)
                        return self._ok(res, log)

                    # Not an installed app -> immediately search laptop files/folders (e.g. "open Green Vision"!)
                    file_res, file_log = self._run("find_and_open_file", query=target)
                    if file_res.get("ok"):
                        if file_res.get("results"):
                            LocalIntentRouter._last_found_files = list(file_res["results"])
                        return self._ok(file_res, file_log)

                    # In online fast_path mode, yield to Gemini instead of dead-ending with an error!
                    if fast_path:
                        return LocalRouteResult(handled=False, text="")

                    # Offline fallback: report clearly that neither app nor file was found
                    res, log = self._run("open_application", app_name=target)
                    return self._ok(res, log)

        # 15e. Instant <35ms Close/Quit App ("close roblox", "quit spotify", "close chrome")
        m_close = re.match(r"^(?:close|quit|kill|exit|terminate)\s+(?:the\s+)?(.+)$", cleaned_no_q)
        if m_close and "sticky note" not in cleaned_no_q and "mode" not in cleaned_no_q and "preset" not in cleaned_no_q:
            target_app = m_close.group(1).strip()
            if (
                target_app
                and "," not in target_app
                and ";" not in target_app
                and len(target_app.split()) <= 4
                and target_app not in ("it", "this", "that", "window", "tab", "sirva", "yourself")
            ):
                res, log = self._run("close_application", app_name=target_app)
                return self._ok(res, log)

        # 16. Local Time, Date, Battery, Screenshot
        if re.search(r"\b(what time|current time|time is it|what'?s the date|today'?s date|what day is)\b", cleaned):
            res, log = self._run("get_current_time_and_date")
            return self._ok(res, log)

        if (
            re.search(r"\b(battery|charge|charging)\b", cleaned)
            and len(cleaned_no_q.split()) <= 8
            and not re.search(r"\b(explain|how\s+does|how\s+do|what\s+is\s+a|electric|car|ev|lithium)\b", cleaned)
        ):
            res, log = self._run("get_laptop_battery")
            return self._ok(res, log)

        if re.search(r"\b(take a screenshot|save screenshot|screenshot)\b", cleaned):
            res, log = self._run("save_desktop_screenshot")
            return self._ok(res, log)

        # 16a. Instant (<25ms) explicit web searches & Google Scholar / journal searches (works online & offline!)
        m_web = re.match(r"^search\s+(google|youtube|wikipedia|scholar|github)\s+(?:for\s+)?(.+)$", cleaned_no_q)
        if m_web and "file" not in cleaned and "folder" not in cleaned:
            site = m_web.group(1)
            q = m_web.group(2).strip()
            res, log = self._run("search_web", query=q, site=site)
            return self._ok(res, log)

        if re.search(r"\b(google\s+scholar|journal|journals|research\s+papers?|academic\s+papers?)\b", cleaned_no_q) and re.search(
            r"\b(look\s+for|find|search|show|get|open|check)\b", cleaned_no_q
        ):
            q = re.sub(
                r"\b(can\s+we|could\s+we|can\s+you|please|let'?s|i\s+want\s+to|look\s+for|find|search(?:\s+for|\s+about)?|show\s+me|get\s+me|some|any|related\s+to|about|on\s+the\s+cast|on|for|in|that\s+has|that\s+have|with|as\s+well|google\s+scholar|or\s+any\s+journal\s+platform|journal\s+platforms?|journals?|research\s+papers?|academic\s+papers?|articles?|studies|or)\b",
                " ",
                cleaned_no_q,
            )
            q = re.sub(r"\s+", " ", q).strip(" ,.-?")
            if q:
                res, log = self._run("search_web", query=q, site="scholar")
                return self._ok(res, log)

        # 16b. Pre-Trained + Continuously Self-Trained Online Intent Classifier!
        #      Understands natural everyday phrasings (e.g. "my eyes hurt from brightness",
        #      "why is my laptop lagging") AND learns every new phrasing the user uses!
        if (not fast_path) or (len(cleaned_no_q.split()) <= 8 and "," not in cleaned_no_q):
            ml_res = self._try_trained_intent(cleaned_no_q, min_conf=0.68 if fast_path else 0.52)
            if ml_res is not None:
                return ml_res

        # In fast_path mode (Gemini AI online), stop here so richer tasks (sticky notes with AI formatting,
        # file search + follow-ups, essays, deep Q&A, routines) get full Gemini intelligence!
        if fast_path:
            return LocalRouteResult(handled=False, text="")

        # 17. Sticky Notes (create, list, delete) — full Offline / Zero-Key mode
        if "sticky note" in cleaned or "sticky notes" in cleaned or re.search(r"\bplace\s+a?\s*note\b", cleaned):
            if re.search(r"\b(list|show|what are|read)\b", cleaned) and not re.search(r"\b(place|create|add|new|make)\b", cleaned):
                res, log = self._run("list_sticky_notes")
                notes = res.get("notes") or []
                if not notes:
                    return LocalRouteResult(True, "You don't have any sticky notes on your desktop yet.", list(self.tools.ctx.badges), log)
                summary = "\n".join(f"• {n['title']}: {n['content']}" for n in notes[:6])
                return LocalRouteResult(True, f"Here are your sticky notes:\n{summary}", list(self.tools.ctx.badges), log)

            m_del = re.search(r"\b(?:delete|remove|close)\s+(?:the\s+)?sticky\s+notes?\s+(.+)$", cleaned_no_q)
            if m_del:
                res, log = self._run("delete_sticky_note", identifier=m_del.group(1).strip())
                return self._ok(res, log)

            if re.search(r"\b(place|create|add|new|make|put)\b", cleaned):
                due = "Tomorrow" if "tomorrow" in cleaned else ("Today" if "today" in cleaned else "")
                title = "To-Do for Tomorrow" if due == "Tomorrow" else "Sticky Note"
                body = ""
                if ":" in raw:
                    body = raw.split(":", 1)[1].strip()
                else:
                    m_body = re.search(r"(?:saying|that says|with|put|for tomorrow|for today)\s+(.+)$", raw, re.I)
                    body = m_body.group(1).strip() if m_body else "To-do items"
                items = [x.strip() for x in re.split(r",|\band\b", body) if x.strip()]
                formatted = "\n".join(f"- [ ] {it}" for it in items) if len(items) > 1 else f"- [ ] {body}"
                res, log = self._run("create_sticky_note", title=title, content=formatted, due_label=due, color="yellow")
                return self._ok(res, log)

        # 18. Check / Update Windows apps (winget)
        if re.search(r"\b(check|list|any)\b.*\b(app\s+)?updates?\b", cleaned):
            res, log = self._run("check_app_updates")
            return self._ok(res, log)
        m_upd = re.match(r"^(?:update|upgrade)\s+(.+)$", cleaned_no_q)
        if m_upd:
            target = m_upd.group(1).strip()
            res, log = self._run("update_application", app_name=target)
            return self._ok(res, log)

        # 19. Live Typing into Word, PowerPoint, Excel, OneNote, or active app
        m_type = re.match(r"^(?:type|write)\s+(.+?)(?:\s+(?:in|into|on)\s+(word|powerpoint|ppt|excel|onenote|[a-z0-9 ]+))?$", raw, re.I)
        if m_type and not re.search(
            r"\b(essay|paragraphs?|articles?|story|stories|report|summary|about|bio|resume|letter|email|poem|speech|script|a4|margins?|narrow|landscape|portrait|font|spacing|format)\b",
            cleaned,
        ):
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
            return self._ok(res, log)

        # 21. Search laptop files
        m_find = re.match(r"^(?:find|search\s+files?\s+for|locate)\s+(.+)$", cleaned_no_q)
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

        # 22. Explicit "remember that X is Y"
        m_rem = re.match(r"^remember\s+(?:that\s+)?(.+?)\s+is\s+(.+)$", cleaned_no_q)
        if m_rem:
            res, log = self._run("remember_preference", key=m_rem.group(1).strip(), value=m_rem.group(2).strip())
            return self._ok(res, log)

        # 23. Native Siri Knowledge Lookup (NO browser tab!) — online Wikipedia + 0ms Offline AI Knowledge fallback!
        m_know = re.match(
            r"^(?:who\s+is|who\s+was|what\s+is|what\s+are|what\s+was|tell\s+me\s+about|look\s+up|search\s+for|search|explain)\s+(?:a\s+|an\s+|the\s+)?(.+)$",
            cleaned_no_q,
        )
        if m_know:
            topic = m_know.group(1).strip()
            if topic:
                res, log = self._run("web_lookup", query=topic)
                if res.get("ok"):
                    return self._ok(res, log)
                from sirva.ai.knowledge_datasets import lookup_offline_knowledge

                offline_ans = lookup_offline_knowledge(topic)
                if offline_ans:
                    return LocalRouteResult(
                        handled=True,
                        text=offline_ans,
                        badges=["🧠 Offline Knowledge"],
                    )

        # Not a local deterministic command -> needs Gemini AI (online)
        return LocalRouteResult(
            handled=False,
            text=(
                "I'm currently in Offline / Local Instant Mode — I can still open any app, control brightness, "
                "volume & music playback, set timers & alarms, solve math & unit conversions, check world clocks, "
                "place sticky notes, search/read your laptop files, and type into Word, Excel, PowerPoint, or OneNote! "
                "Reconnect to the internet anytime for Gemini AI essays, screen review, and live web news/weather."
            ),
        )
