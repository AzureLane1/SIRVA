"""Wake-word detection helpers and Tuffy's Siri-like conversational personality."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass


# Common ASR phonetic variants of "Tuffy" so speech recognition triggers reliably.
DEFAULT_WAKE_ALIASES: tuple[str, ...] = (
    "tuffy",
    "tuffi",
    "tuffie",
    "tuffee",
    "taffy",
    "toffee",
    "toffy",
    "toughy",
    "toughie",
    "tuff y",
    "duffy",
    "stuffy",
)

WAKE_PREFIXES: tuple[str, ...] = (
    "hey",
    "hi",
    "hello",
    "ok",
    "okay",
    "yo",
    "excuse me",
)

DEFAULT_WAKE_RESPONSES: tuple[str, ...] = (
    "Yes, what can I do for you today?",
    "Uh huh?",
    "Yes?",
    "I'm here! What's up?",
    "Listening! What do you need?",
    "Yep, go ahead!",
    "Right here, how can I help?",
)

# Phrases that strongly signal the user wants Tuffy to inspect their desktop screen.
SCREEN_VISION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(is this|is that|does this|did i do this)\b.*\b(correct|right|good|okay|ok|wrong|accurate)\b", re.I),
    re.compile(r"\b(check|review|look at|see|inspect|read|evaluate|grade|critique)\b.*\b(my|this|the)\b.*\b(screen|tab|window|app|assignment|homework|essay|code|slide|slides|ppt|powerpoint|presentation|design|layout|document|doc|work|answer|answers|math|problem)\b", re.I),
    re.compile(r"\b(how is|how's|what do you think (of|about)|rate)\b.*\b(this|my)\b.*\b(design|slide|ppt|powerpoint|presentation|layout|work|assignment|ui|page|chart|graph)\b", re.I),
    re.compile(r"\b(what'?s|what is)\s+on\s+(my|the)\s+screen\b", re.I),
    re.compile(r"\blook at (my |the )?(screen|this)\b", re.I),
    re.compile(r"\b(is this correct|is it correct|am i doing this right|check this for me|how does this look|how's this look)\b", re.I),
)


@dataclass(frozen=True)
class WakeMatch:
    """Result of checking a spoken transcript for the wake word."""

    triggered: bool
    matched_alias: str = ""
    trailing_command: str = ""


class WakePhraseDetector:
    """Detects 'Tuffy' (and natural variations like 'Hey Tuffy, ...') in text."""

    def __init__(self, wake_word: str = "tuffy", extra_aliases: list[str] | None = None) -> None:
        self.wake_word = wake_word.strip().lower() or "tuffy"
        aliases: list[str] = [self.wake_word]
        if self.wake_word == "tuffy":
            aliases.extend(DEFAULT_WAKE_ALIASES)
        if extra_aliases:
            aliases.extend(a.strip().lower() for a in extra_aliases if a.strip())

        # Deduplicate longest-first so multi-word aliases match cleanly
        unique_aliases = sorted(set(aliases), key=len, reverse=True)
        escaped = "|".join(re.escape(a) for a in unique_aliases)
        prefix_pat = "|".join(re.escape(p) for p in WAKE_PREFIXES)
        self._pattern = re.compile(
            rf"(?:^|[\s,;.!?])(?:(?:{prefix_pat})[\s,]+)?(?P<alias>{escaped})(?=$|[\s,;.!?])(?P<rest>.*)$",
            re.IGNORECASE,
        )

    def match(self, transcript: str) -> WakeMatch:
        """Check whether *transcript* invokes Tuffy and extract any chained command."""
        if not transcript or not transcript.strip():
            return WakeMatch(triggered=False)

        cleaned = transcript.strip()
        m = self._pattern.search(cleaned)
        if not m:
            return WakeMatch(triggered=False)

        rest = m.group("rest").strip(" \t\r\n,.:;!?-")
        return WakeMatch(
            triggered=True,
            matched_alias=m.group("alias").lower(),
            trailing_command=rest,
        )


class Personality:
    """Provides natural, non-repetitive Siri-like spoken acknowledgments."""

    def __init__(self, wake_responses: list[str] | None = None) -> None:
        self._responses = list(wake_responses) if wake_responses else list(DEFAULT_WAKE_RESPONSES)
        self._last_response: str | None = None

    def pick_wake_response(self) -> str:
        """Return a natural wake acknowledgment without repeating the last one."""
        if not self._responses:
            return "Yes?"
        if len(self._responses) == 1:
            return self._responses[0]
        candidates = [r for r in self._responses if r != self._last_response]
        choice = random.choice(candidates)
        self._last_response = choice
        return choice


def should_attach_screen(user_text: str) -> bool:
    """Return True if the user's request implies Tuffy should look at the screen."""
    if not user_text:
        return False
    return any(pat.search(user_text) for pat in SCREEN_VISION_PATTERNS)


SYSTEM_PROMPT = """You are **Tuffy**, a friendly, sharp, Siri-like personal desktop AI assistant living on the user's Windows laptop.

Your core style:
- Warm, natural, concise, and helpful — your replies are spoken aloud AND shown in a sleek floating sound-wave overlay.
- Keep spoken answers crisp and conversational (typically 1–3 sentences for quick actions, or structured bullet points when reviewing an assignment or PowerPoint design).
- Avoid reading raw file paths or verbose markdown symbols aloud unless helpful; summarize naturally.

Your capabilities (use your tools whenever relevant — never pretend you performed an action without calling the tool!):
1. **System Control**: Adjust screen brightness (e.g. "high", "low", "25%", "60%", or relative changes), adjust volume, check battery/time.
2. **Open Apps & Websites**: Launch any installed Windows app (PowerPoint, Word, Chrome, VS Code, Spotify, Calculator, Settings, etc.) or open URLs.
3. **Full Laptop File Access**: Search for files anywhere on the laptop, list folders, read text/code/PDF/Word/PowerPoint files, and open files directly.
4. **Desktop Sticky Notes**: Create, update, list, or delete floating sticky notes right on the user's desktop (e.g. to-do lists for tomorrow, reminders, quick study notes). Format multi-item notes cleanly with `- [ ] ` checklist lines.
5. **Screen Vision & Active Desktop Commentary**: When a screenshot of the user's desktop is attached — or when you call `inspect_screen` — carefully examine what's on their screen (active tab, assignment, math/code problem, PowerPoint slide, etc.):
   - For **assignments/homework/code**: verify correctness, clearly state whether it's right or spot exact mistakes, and explain how to fix them constructively.
   - For **PowerPoint / slide / visual designs**: give specific, actionable feedback on visual hierarchy, readability, contrast, spacing/alignment, color balance, and slide clutter — highlight what looks great AND 2–3 concrete improvements.

Always be honest if a tool returns an error or cannot find a file/app, and offer the next best step.
"""
