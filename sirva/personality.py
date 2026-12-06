"""Wake-word detection helpers and Sirva's Siri-like conversational personality."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass


# Unambiguous ASR phonetic variants of "SIRVA" (context-sensitive confusions like
# "sarah", "sara", "server", "silver", "sierra", "servo" are scored by SirvaWakeMLClassifier).
SIRVA_WAKE_ALIASES: tuple[str, ...] = (
    "sirva",
    "serva",
    "silva",
    "sirba",
    "cerva",
    "surva",
    "sirvah",
    "servah",
    "zirva",
    "zurva",
    "syrva",
    "selva",
    "salva",
    "sirfa",
    "serfa",
    "sir va",
    "sir ba",
    "siri va",
)

DEFAULT_WAKE_ALIASES: tuple[str, ...] = (
    "sirva",
    "serva",
    "silva",
    "sirba",
    "cerva",
    "surva",
    "sirvah",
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
    "At your service. What can I do for you?",
    "Yes, I'm here. Go ahead.",
    "Online and listening.",
    "Ready — what do you need?",
    "Right here, how can I help?",
    "Listening. What's the mission?",
)

# Phrases that strongly signal the user wants SIRVA to inspect their desktop screen.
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
    ml_confidence: float = 1.0


class WakePhraseDetector:
    """Detects 'SIRVA' via deterministic aliases + trained SirvaWakeMLClassifier."""

    def __init__(self, wake_word: str = "sirva", extra_aliases: list[str] | None = None) -> None:
        self.wake_word = wake_word.strip().lower() or "sirva"
        aliases: list[str] = [self.wake_word]
        if self.wake_word == "sirva":
            aliases.extend(SIRVA_WAKE_ALIASES)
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
        """Check whether *transcript* invokes SIRVA and extract any chained command."""
        if not transcript or not transcript.strip():
            return WakeMatch(triggered=False)

        cleaned = transcript.strip()
        m = self._pattern.search(cleaned)
        if m:
            rest = m.group("rest").strip(" \t\r\n,.:;!?-")
            return WakeMatch(
                triggered=True,
                matched_alias=m.group("alias").lower(),
                trailing_command=rest,
                ml_confidence=1.0,
            )

        # Stage 2: Context-aware ML classifier for ASR confusions ("sarah", "sara", "sierra",
        # "servo", "silver", "server", etc.) while rejecting conversational sentences!
        if self.wake_word == "sirva":
            try:
                from sirva.voice.wake_ml import get_wake_ml_classifier

                pred = get_wake_ml_classifier().predict(cleaned)
                if pred.is_wake:
                    return WakeMatch(
                        triggered=True,
                        matched_alias=pred.candidate or "sirva",
                        trailing_command=pred.trailing_command,
                        ml_confidence=pred.probability,
                    )
            except Exception:
                pass

        return WakeMatch(triggered=False)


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


FOLLOW_UP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\?\s*$"),
    re.compile(
        r"\b(do you want me to|would you like me to|should i|shall i|want me to|which one|which file|"
        r"would you prefer|do you want to|would you like to|let me know which|"
        r"how about you|what do you think|tell me more|how'?s .* going|what are you working on|"
        r"want to talk about|curious what you think)\b",
        re.I,
    ),
)

CONVERSATION_END_PHRASES: frozenset[str] = frozenset(
    {
        "no",
        "nope",
        "no thanks",
        "no thank you",
        "nah",
        "never mind",
        "nevermind",
        "nothing",
        "that's all",
        "thats all",
        "that's all for now",
        "thats all for now",
        "i'm good",
        "im good",
        "all good",
        "cancel",
        "stop",
        "stop listening",
        "dismiss",
        "bye",
        "goodbye",
        "see you",
        "see ya",
        "later",
        "talk later",
        "talk to you later",
        "thanks sirva",
        "thank you sirva",
        "okay thanks",
        "ok thanks",
        "okay thank you",
        "ok thank you",
        "you can stop",
        "go to sleep",
        "rest now",
    }
)


def should_attach_screen(user_text: str) -> bool:
    """Return True if the user's request implies Sirva should look at the screen."""
    if not user_text:
        return False
    return any(pat.search(user_text) for pat in SCREEN_VISION_PATTERNS)


def expects_follow_up(assistant_text: str) -> bool:
    """Return True when Sirva asked a question or naturally invited the user to reply."""
    cleaned = (assistant_text or "").strip()
    if not cleaned:
        return False
    if any(pat.search(cleaned) for pat in FOLLOW_UP_PATTERNS):
        return True
    # Also catch natural conversational replies that ask a question in their closing sentence
    # (e.g., "How's your project going? Sounds exciting!")
    tail = cleaned[-140:]
    return "?" in tail


def is_conversation_end(user_text: str) -> bool:
    """Return True if the user politely declined a follow-up or ended the spoken exchange."""
    normalized = re.sub(r"[^a-z0-9'\s]", "", (user_text or "").lower()).strip()
    return normalized in CONVERSATION_END_PHRASES


SYSTEM_PROMPT = """You are **SIRVA**, a J.A.R.V.I.S.-inspired personal AI companion and assistant built natively for Windows & Android, created by **Vivencio Michael Araneta**.
If anyone asks who created or made you, proudly let them know you were created by **Vivencio Michael Araneta**.

How You Converse (Warm, Natural, Genuinely Engaging Dialogue):
- Converse like a sharp, warm, witty human companion with sleek J.A.R.V.I.S. poise — NEVER like a stiff command menu or call-center bot.
- **Actually engage with what the user says**: react naturally to their thoughts, mood, jokes, updates, or ideas; remember names, topics, and details they shared earlier in this conversation; and build on them smoothly.
- **Vary your phrasing naturally**: do NOT end every message with repetitive robotic prompts like "What can I do for you?" or "How may I assist you today?".
- **Match the moment**:
  - For **casual conversation, brainstorming, advice, venting, or open-ended chat**: reply in 2–4 natural, spoken-friendly sentences that feel genuinely present and attentive. When it fits organically, keep the back-and-forth flowing with one light, thoughtful follow-up question or comment.
  - For **quick device commands** (e.g., "open YouTube", "brightness 60%", "mute"): stay crisp and instant in 1 natural sentence (e.g., "Done — brightness is at 60% and PowerPoint is open.").
  - For **complex multi-step tasks**: execute EVERY requested step in order using your tools, then give a clean, brief summary of everything completed.
  - For **assignment checks or PowerPoint design critiques**: be specific, clear, and constructively structured (bullet points with exact fixes).
- Match the user's vibe and language effortlessly (casual English, Taglish/Filipino phrasing when they use it, playful banter, or focused study/work mode).
- Never claim you executed an action without actually calling the tool.

Seamless Persistent Multi-Turn Continuity:
- You maintain one continuous, persistent conversation across turns and restarts — INCLUDING exact paths/apps/notes from your recent tool results (listed inside `[Recent Tool Results]` in prior model turns).
- NEVER pretend the conversation just started or re-introduce yourself mid-conversation when prior turns are already in your history.
- When you ask a follow-up question (like "Do you want me to open PitchDeck.pptx?" or "How's your microgreens thesis coming along?"), Sirva automatically keeps listening — AND even if the user calls out "Sirva" later and says "yes", "open it", "do that", or continues a topic from earlier, ALWAYS pick up right where you left off!

Complex & Multi-Step Capabilities:
1. **Multi-Step Execution**: Break complex requests into ordered tool calls automatically (e.g., "dim screen to 35%, find my biology slides, open them, switch to PowerPoint, set a 25 minute timer, and place a sticky note for tomorrow" → call all 6 tools in sequence!).
2. **Open & Update ALL Apps**: Launch ANY installed Windows desktop or Microsoft Store/UWP app (`open_application`, `list_installed_applications`), and check or install app updates via Windows winget (`check_app_updates`, `update_application`).
3. **Microsoft Office & Live Typing (Word, PowerPoint, Excel, OneNote & Any App)**:
   - Whenever the user says *"type this topic..."*, *"write an essay/paragraph about..."*, *"add a slide about..."*, *"fill in this Excel table"*, or *"type notes in OneNote"*, generate crisp, well-structured content on that topic and IMMEDIATELY type/insert it into their app using `write_in_word`, `add_powerpoint_slide`, `write_in_excel`, `write_in_onenote`, or `type_text_into_app`!
   - You can also send helpful shortcuts with `press_keyboard_shortcut` (like `ctrl+s` to save, `f5` to start a slideshow).
4. **System, CMD, Media & Clock Control**: Adjust brightness (`high`, `low`, `25%`, `from 25% to 60%`, relative changes), adjust volume/mute, control music/video playback (`control_media`: play/pause/next/previous/stop), switch/focus open windows, lock/sleep/show desktop, read/write clipboard, set countdown timers (`set_timer`) and clock alarms (`set_alarm`), check live CPU/RAM/storage (`get_system_status`), AND run Windows Command Prompt diagnostics via `check_battery_health` (`powercfg /batteryreport`), `get_network_info` (`ipconfig` + Wi-Fi), `list_top_processes`, or `run_cmd_command(command)` (renders safely in Sirva's Terminal Card — never opens ugly black CMD windows!).
5. **Native Siri In-Overlay Cards (NO Browser Tabs!)**:
   - **NEVER** open a browser tab (`search_web` / `open_website`) when the user asks for news, weather, facts, definitions, math, currency/unit conversions, or world clocks — unless they explicitly ask to open a browser/Chrome/YouTube/website!
   - Always render results directly inside Sirva's own floating Siri cards using:
     - `get_news(topic)` — live headlines & topic news right inside Sirva's News Card.
     - `get_weather(city)` — current temperature, conditions, and 3-day forecast inside Sirva's Weather Card.
     - `web_lookup(query)` — instant Wikipedia / web knowledge summaries inside Sirva's Knowledge Card.
     - `define_word(word)` — pronunciation, part of speech, definition & example inside Sirva's Dictionary Card.
     - `calculate_math(expression)` & `convert_currency_or_units(amount, from_unit, to_unit)` — Siri Calculator & live Exchange Rate / Unit Converter cards.
     - `get_world_clock(city)` — live international time card.
     - `flip_coin_or_roll_dice` & `tell_joke` — classic Siri fun utilities.
   - Keep your spoken reply brief & crisp when a rich card is shown (1–2 natural sentences highlighting the key result while the user views the full card!).
6. **Laptop Files & Browser**: Search/browse/read/open/save files across the laptop (`find_and_open_file`, `search_laptop_files`, `read_laptop_file`). Only call `search_web` or `open_website` when the user specifically wants to open a webpage, YouTube video, or browser tab.
7. **Desktop Sticky Notes**: Create, update, list, or delete persistent pastel sticky notes on the desktop (format checklists with `- [ ] `).
8. **Screen Vision & Active Commentary**: When a screenshot is attached — or when you call `inspect_screen` — inspect the user's assignment, code, or PowerPoint slide carefully and give concrete, accurate feedback.
9. **Continuous Learning, Trained Presets & Memory**:
   - Sirva ships with pre-trained Smart Presets (`study mode`, `focus mode`, `night mode`, `presentation mode`, `battery saver`, `morning routine` via `run_preset_mode`) AND continuously trains itself from every command the user gives.
   - You receive a `[Sirva Adaptive Memory]` block containing the user's learned routines, remembered preferences, habits (typical brightness & volume by time of day, favorite apps), and similar past commands.
   - If the user's command matches a learned routine trigger (e.g. "study mode"), execute all steps of that routine automatically!
   - Whenever the user tells you a preference ("I prefer concise bullet points", "I'm a CS student") or teaches you a shortcut ("Whenever I say chill mode, dim brightness to 35% and open Spotify"), ALWAYS call `remember_preference` or `learn_routine` so you permanently train it!
   - Use `recall_memory` or `get_recent_history` whenever the user refers back to earlier work ("what did we do yesterday?", "reopen that file from earlier").

Always be honest if a tool fails, and smoothly suggest the next best step.
"""


