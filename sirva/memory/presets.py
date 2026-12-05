"""Pre-trained smart mode presets and online self-training intent classifier for Sirva.

Gives Sirva rich built-in training data on Day 1 AND continuously learns from every
command the user speaks/types over time (stored persistently in SQLite).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


# ---------------------------------------------------------------------------
# 1. BUILT-IN TRAINABLE SMART MODE PRESETS (auto-seeded into AdaptiveMemory)
# ---------------------------------------------------------------------------
DEFAULT_SMART_PRESETS: dict[str, dict[str, Any]] = {
    "study mode": {
        "steps_description": "Set screen brightness to 55%, mute distractions, and start a 25-minute Study timer.",
        "actions": [
            ("set_screen_brightness", {"level": "55%"}),
            ("mute_system_audio", {"muted": True}),
            ("set_timer", {"minutes": 25.0, "label": "Study Session"}),
        ],
    },
    "focus mode": {
        "steps_description": "Set brightness to 60%, mute audio, minimize distracting windows, and start a 45-minute Focus timer.",
        "actions": [
            ("set_screen_brightness", {"level": "60%"}),
            ("mute_system_audio", {"muted": True}),
            ("set_timer", {"minutes": 45.0, "label": "Deep Focus"}),
        ],
    },
    "night mode": {
        "steps_description": "Dim screen brightness to 20% and lower system volume to 25% for late-night comfort.",
        "actions": [
            ("set_screen_brightness", {"level": "20%"}),
            ("set_system_volume", {"level": 25}),
        ],
    },
    "presentation mode": {
        "steps_description": "Boost brightness to 90%, set volume to 70%, and check laptop battery health.",
        "actions": [
            ("set_screen_brightness", {"level": "90%"}),
            ("set_system_volume", {"level": 70}),
            ("get_laptop_battery", {}),
        ],
    },
    "battery saver": {
        "steps_description": "Dim brightness to 25%, lower volume to 30%, and run a full Windows battery health report.",
        "actions": [
            ("set_screen_brightness", {"level": "25%"}),
            ("set_system_volume", {"level": 30}),
            ("check_battery_health", {}),
        ],
    },
    "morning routine": {
        "steps_description": "Set brightness to 75%, show today's weather forecast, and check top headlines.",
        "actions": [
            ("set_screen_brightness", {"level": "75%"}),
            ("get_weather", {"city": ""}),
            ("get_news", {"topic": ""}),
        ],
    },
}


# ---------------------------------------------------------------------------
# 2. PRE-TRAINED NATURAL-LANGUAGE INTENT DATASET (Day-1 intelligence + online updates)
# ---------------------------------------------------------------------------
PRETRAINED_INTENT_EXAMPLES: tuple[tuple[str, str], ...] = (
    # Battery health & diagnostics (CMD)
    ("check battery health", "check_battery_health"),
    ("how healthy is my battery", "check_battery_health"),
    ("run battery report", "check_battery_health"),
    ("battery wear level", "check_battery_health"),
    ("battery cycle count", "check_battery_health"),
    ("battery capacity report", "check_battery_health"),
    ("powercfg batteryreport", "check_battery_health"),
    ("is my laptop battery degraded", "check_battery_health"),
    # System status & diagnostics
    ("check system status", "get_system_status"),
    ("how is my laptop doing", "get_system_status"),
    ("check cpu and ram", "get_system_status"),
    ("how much disk space do i have", "get_system_status"),
    ("pc performance stats", "get_system_status"),
    ("check memory usage", "get_system_status"),
    ("computer health check", "get_system_status"),
    # Network & Wi-Fi info (CMD)
    ("check my ip address", "get_network_info"),
    ("what is my ip", "get_network_info"),
    ("check wifi signal", "get_network_info"),
    ("network info", "get_network_info"),
    ("am i connected to wifi", "get_network_info"),
    ("wifi status", "get_network_info"),
    ("run ipconfig", "get_network_info"),
    # Top processes (CMD / tasklist)
    ("what is eating my ram", "list_top_processes"),
    ("what apps are slowing down my laptop", "list_top_processes"),
    ("show running processes", "list_top_processes"),
    ("top memory processes", "list_top_processes"),
    ("why is my laptop lagging", "list_top_processes"),
    ("run tasklist", "list_top_processes"),
    # Smart Presets (ON)
    ("start study mode", "preset:study mode"),
    ("i need to study now", "preset:study mode"),
    ("activate study preset", "preset:study mode"),
    ("turn on focus mode", "preset:focus mode"),
    ("i need to focus", "preset:focus mode"),
    ("activate deep work mode", "preset:focus mode"),
    ("turn on night mode", "preset:night mode"),
    ("my screen is too bright at night", "preset:night mode"),
    ("eyes hurt dim screen", "preset:night mode"),
    ("start presentation mode", "preset:presentation mode"),
    ("ready to present my slides", "preset:presentation mode"),
    ("turn on battery saver", "preset:battery saver"),
    ("save my battery power", "preset:battery saver"),
    ("run morning routine", "preset:morning routine"),
    ("good morning setup", "preset:morning routine"),
    # Smart Presets (OFF / Deactivate)
    ("off study mode", "preset_off:study mode"),
    ("turn off study mode", "preset_off:study mode"),
    ("stop study mode", "preset_off:study mode"),
    ("exit study mode", "preset_off:study mode"),
    ("disable study mode", "preset_off:study mode"),
    ("study mode off", "preset_off:study mode"),
    ("done studying", "preset_off:study mode"),
    ("off focus mode", "preset_off:focus mode"),
    ("turn off focus mode", "preset_off:focus mode"),
    ("stop focus mode", "preset_off:focus mode"),
    ("exit focus mode", "preset_off:focus mode"),
    ("off night mode", "preset_off:night mode"),
    ("turn off night mode", "preset_off:night mode"),
    ("disable night mode", "preset_off:night mode"),
    ("off presentation mode", "preset_off:presentation mode"),
    ("turn off presentation mode", "preset_off:presentation mode"),
    ("off battery saver", "preset_off:battery saver"),
    ("turn off battery saver", "preset_off:battery saver"),
    ("disable battery saver", "preset_off:battery saver"),
    ("back to normal mode", "preset_off:"),
    ("turn off mode", "preset_off:"),
    # Brightness comfort phrases
    ("screen is too bright", "dim_screen"),
    ("make it darker", "dim_screen"),
    ("my eyes hurt from the brightness", "dim_screen"),
    ("screen is too dark", "brighten_screen"),
    ("i cant see the screen clearly", "brighten_screen"),
    ("make display brighter", "brighten_screen"),
    # Quick Windows power & desktop
    ("lock my laptop", "lock_screen"),
    ("lock the screen", "lock_screen"),
    ("secure my pc", "lock_screen"),
    ("put my laptop to sleep", "sleep_computer"),
    ("suspend computer", "sleep_computer"),
    ("hide all windows", "show_desktop"),
    ("minimize everything", "show_desktop"),
    ("go to desktop", "show_desktop"),
    # Media playback
    ("pause the song", "media_pause"),
    ("stop playing music", "media_pause"),
    ("resume my playlist", "media_play"),
    ("skip to next track", "media_next"),
    ("play previous song", "media_prev"),
    # Siri utilities
    ("show me latest headlines", "get_news"),
    ("whats happening in the world", "get_news"),
    ("whats the weather outside", "get_weather"),
    ("is it going to rain", "get_weather"),
    ("flip a coin for me", "coin_flip"),
    ("roll a six sided dice", "roll_dice"),
    ("tell me something funny", "tell_joke"),
    ("what time is it right now", "get_time"),
    ("how much battery is left", "get_battery"),
    ("capture a screenshot", "save_screenshot"),
    # Multi-accent & Fluent Speech Commands / SLURP / MASSIVE inspired phrasing expansion
    ("check my laptop battery condition", "check_battery_health"),
    ("is my battery still good", "check_battery_health"),
    ("kamusta battery health", "check_battery_health"),
    ("tell me cpu ram and storage", "get_system_status"),
    ("check pc resources", "get_system_status"),
    ("how fast is my computer running", "get_system_status"),
    ("what wifi am i on", "get_network_info"),
    ("check internet ip details", "get_network_info"),
    ("which program uses the most memory", "list_top_processes"),
    ("show heaviest apps", "list_top_processes"),
    ("lower display brightness a bit", "dim_screen"),
    ("too glaring dim it please", "dim_screen"),
    ("boost screen brightness", "brighten_screen"),
    ("increase screen light", "brighten_screen"),
    ("time to study activate preset", "preset:study mode"),
    ("lets study now", "preset:study mode"),
    ("finished studying turn it off", "preset_off:study mode"),
    ("enter deep focus session", "preset:focus mode"),
    ("done focusing exit focus", "preset_off:focus mode"),
    ("its bedtime dim everything", "preset:night mode"),
    ("morning brightness normal please", "preset_off:night mode"),
    ("extend battery life now", "preset:battery saver"),
    ("normal power mode please", "preset_off:battery saver"),
    ("pause my music right now", "media_pause"),
    ("continue playing song", "media_play"),
    ("next tune please", "media_next"),
    ("go back a song", "media_prev"),
    ("give me todays top news stories", "get_news"),
    ("how is the weather looking today", "get_weather"),
    ("toss me a coin", "coin_flip"),
    ("roll the dice", "roll_dice"),
    ("cheer me up with a joke", "tell_joke"),
    ("anong oras na", "get_time"),
    ("screenshot my desktop", "save_screenshot"),
)


MODE_OFF_RE = re.compile(
    r"\b(?:off|turn\s+off|switch\s+off|shut\s+off|stop|end|exit|quit|close|disable|deactivate|cancel|leave|finish|done\s+with|done)\b",
    re.IGNORECASE,
)


def is_mode_deactivation_phrase(text: str) -> bool:
    """Return True when the user's phrasing intends to turn OFF / exit / stop a mode or preset."""
    return bool(MODE_OFF_RE.search(text or ""))


_STOP = frozenset(
    {
        "a", "an", "the", "is", "are", "am", "was", "were", "be", "to", "for", "of", "in", "on", "at",
        "me", "my", "you", "your", "i", "we", "it", "this", "that", "or", "and", "with", "do", "does",
        "please", "can", "could", "would", "you", "sirva", "hey", "right", "now", "today", "just",
        "really", "actually", "yeah", "yes", "no", "ok", "okay", "well", "probably", "maybe", "uh", "um",
    }
)


def _tokenize_phrase(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Include unigrams + bigrams so short phrases like "battery health" vs "battery left" separate cleanly!
    unigrams = [w for w in words if len(w) > 1 and w not in _STOP]
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


class OnlineIntentClassifier:
    """Lightweight offline TF-IDF cosine classifier combining pre-trained presets + user's learned samples.

    Trains incrementally in O(N) milliseconds every time the user teaches or uses Sirva —
    zero external ML libraries required!
    """

    def __init__(self, extra_samples: list[tuple[str, str, float]] | None = None) -> None:
        # Each sample is (phrase, label, weight)
        self._samples: list[tuple[list[str], str, float]] = []
        self._df: Counter[str] = Counter()

        for phrase, label in PRETRAINED_INTENT_EXAMPLES:
            self.add_sample(phrase, label, weight=1.0)
        if extra_samples:
            for phrase, label, weight in extra_samples:
                # Never allow a poisoned deactivation phrase to train preset activation
                if label.startswith("preset:") and is_mode_deactivation_phrase(phrase):
                    continue
                self.add_sample(phrase, label, weight=weight)

    def add_sample(self, phrase: str, label: str, weight: float = 1.35) -> None:
        tokens = _tokenize_phrase(phrase)
        if not tokens or not label:
            return
        self._samples.append((tokens, label, float(weight)))
        for tok in set(tokens):
            self._df[tok] += 1

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    def predict(self, user_text: str, min_confidence: float = 0.42) -> tuple[str | None, float]:
        """Return ``(predicted_label, confidence_score)`` or ``(None, 0.0)`` if below threshold."""
        q_tokens = _tokenize_phrase(user_text)
        if not q_tokens or not self._samples:
            return None, 0.0

        # Long open-ended conversational sentences should go to Gemini AI, not fuzzy local intent matching!
        raw_words = re.findall(r"[a-z0-9]+", user_text.lower())
        if len(raw_words) > 10:
            return None, 0.0

        n_docs = len(self._samples)
        idf = {tok: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for tok, freq in self._df.items()}

        q_counts = Counter(q_tokens)
        q_vec = {t: (c / len(q_tokens)) * idf.get(t, 1.0) for t, c in q_counts.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        best_per_label: dict[str, float] = {}
        for d_tokens, label, weight in self._samples:
            d_counts = Counter(d_tokens)
            d_len = len(d_tokens)
            dot = 0.0
            d_sq = 0.0
            for t, c in d_counts.items():
                w = (c / d_len) * idf.get(t, 1.0)
                d_sq += w * w
                if t in q_vec:
                    dot += w * q_vec[t]
            sim = dot / (q_norm * (math.sqrt(d_sq) or 1.0))
            # User-trained samples get a gentle personal-adaptation boost (capped at 1.0)
            score = min(1.0, sim * min(1.25, weight))
            if score > best_per_label.get(label, 0.0):
                best_per_label[label] = score

        if not best_per_label:
            return None, 0.0

        ranked = sorted(best_per_label.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_score = ranked[0]
        if top_score < min_confidence:
            return None, round(top_score, 3)

        # Reject ambiguous low-margin ties so unrelated chatter never fires a random local tool!
        if len(ranked) >= 2 and top_score < 0.78 and (top_score - ranked[1][1]) < 0.07:
            return None, round(top_score, 3)

        # Safety polarity guard: if user said "off/stop/disable/exit ...", never activate a preset!
        if top_label.startswith("preset:") and is_mode_deactivation_phrase(user_text):
            preset_name = top_label.split(":", 1)[1]
            return f"preset_off:{preset_name}", round(top_score, 3)

        return top_label, round(top_score, 3)
