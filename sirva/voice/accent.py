"""Multi-accent phonetic & multilingual (English + Taglish/global) normalizer for Sirva.

Improves wake-word and command recognition across diverse human accents —
Philippine English / Taglish, Indian English, British/Commonwealth, Australian,
Southern/Regional US, and fast casual speech — without altering technical strings
like URLs, file paths, or explicit CMD commands.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Phonetic wake-word variants commonly produced by ASR across global accents
ACCENT_WAKE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:hey|hay|hi|ok|okay)\s+(?:serva|silva|sirba|cerva|surva|sirvah|servah|zirva|zurva|selva|salva|sirfa|serfa|sir\s+va|sir\s+ba|siri\s+va)\b", re.I), "hey sirva"),
    (re.compile(r"\b(?:serva|silva|sirba|cerva|surva|sirvah|servah|zirva|zurva|selva|salva|sirfa|serfa|sir\s+va|sir\s+ba|siri\s+va)\b", re.I), "sirva"),
)

# Common accent / fast-speech / offline-Vosk ASR corrections for desktop & assistant commands
ACCENT_COMMAND_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Common offline ASR mishearings of popular apps/websites
    (re.compile(r"^oh\s+(?:you\s+choose|you\s+tube|your\s+tube|youtube)\b", re.I), "open youtube"),
    (re.compile(r"^(?:open|hope\s+and|up\s+and|o\s+pen)\s+(?:you\s+choose|you\s+tube|your\s+tube|you\s+to|you\s+too|youtube)\b", re.I), "open youtube"),
    (re.compile(r"\byou\s+tube\b", re.I), "youtube"),
    (re.compile(r"\b(?:spot\s+if\s+i|spot\s+a\s+fly|spot\s+to\s+find|spotty\s+fi)\b", re.I), "spotify"),
    (re.compile(r"\bpower\s+point\b", re.I), "powerpoint"),
    (re.compile(r"\bnote\s+pad\b", re.I), "notepad"),
    (re.compile(r"\b(?:this\s+cord|disc\s+board)\b", re.I), "discord"),
    (re.compile(r"\b(?:row\s+blocks|road\s+blocks|raw\s+blocks)\b", re.I), "roblox"),
    (re.compile(r"\b(?:what's\s+app|whats\s+app)\b", re.I), "whatsapp"),
    (re.compile(r"\b(?:google\s+comb|google\s+crumble)\b", re.I), "google chrome"),
    (re.compile(r"\b(?:michael\s+greens?|my\s+core\s+group|my\s+core\s+greens?|micro\s+greens?)\b", re.I), "microgreens"),
    (re.compile(r"\b(?:a\s+i)\b", re.I), "AI"),
    (re.compile(r"\b(?:journal\s+cloud\s+or)\b", re.I), "journal platform"),
    (re.compile(r"^(?:hope\s+and|up\s+and|o\s+pen)\s+", re.I), "open "),
    # Philippine / Southeast Asian English (f/p, v/b, th/t, vowel shifts)
    (re.compile(r"\b(?:turn\s+op|switch\s+op)\b", re.I), "turn off"),
    (re.compile(r"^op\s+(study|focus|night|presentation|battery)\s+mode\b", re.I), r"off \1 mode"),
    (re.compile(r"\bstady\s+mode\b", re.I), "study mode"),
    (re.compile(r"\bfokos\s+mode\b", re.I), "focus mode"),
    (re.compile(r"\bbatery\b", re.I), "battery"),
    (re.compile(r"\bbritness\b", re.I), "brightness"),
    (re.compile(r"\bvolyum\b", re.I), "volume"),
    (re.compile(r"\bweder\b", re.I), "weather"),
    # Natural Taglish everyday commands (Filipino + English code-switching)
    (re.compile(r"^(?:buksan|paki[\s-]?buksan)\s+(?:ang\s+|yung\s+)?", re.I), "open "),
    (re.compile(r"^(?:patayin|paki[\s-]?patay)\s+(?:ang\s+|yung\s+)?", re.I), "turn off "),
    (re.compile(r"^(?:isara|paki[\s-]?sara)\s+(?:ang\s+|yung\s+)?", re.I), "close "),
    (re.compile(r"\b(?:anong\s+oras\s+na|ano\s+oras\s+na)\b", re.I), "what time is it"),
    (re.compile(r"\b(?:kamusta|kumusta)\s+(?:ang\s+|yung\s+)?battery\b", re.I), "check battery health"),
    (re.compile(r"\b(?:lakasan)\s+(?:ang\s+|yung\s+)?volume\b", re.I), "volume up"),
    (re.compile(r"\b(?:hinaan)\s+(?:ang\s+|yung\s+)?volume\b", re.I), "volume down"),
    (re.compile(r"\b(?:hinaan|babaan)\s+(?:ang\s+|yung\s+)?brightness\b", re.I), "brightness down"),
    (re.compile(r"\b(?:taasan|lakasan)\s+(?:ang\s+|yung\s+)?brightness\b", re.I), "brightness up"),
    # British / Australian / Indian / fast-speech phrasing normalization
    (re.compile(r"\b(?:torch|flashlight)\b", re.I), "flashlight"),
    (re.compile(r"\b(?:centre|center)\s+window\b", re.I), "maximize window"),
    (re.compile(r"\b(?:maximise)\b", re.I), "maximize"),
    (re.compile(r"\b(?:minimise)\b", re.I), "minimize"),
    (re.compile(r"\b(?:aeroplane)\s+mode\b", re.I), "airplane mode"),
    (re.compile(r"\b(?:colour)\b", re.I), "color"),
    (re.compile(r"\b(?:whats|wat's|wats)\b", re.I), "what's"),
    (re.compile(r"\b(?:gonna)\b", re.I), "going to"),
    (re.compile(r"\b(?:wanna)\b", re.I), "want to"),
)

# Dialect / accent cue markers used as lightweight context hints (never invasive)
_ACCENT_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:po|naman|lang|buksan|patayin|kamusta|kumusta|anong|yung|paki)\b", re.I), "Filipino / Taglish English"),
    (re.compile(r"\b(?:cheers|mate|bloody|rubbish|colour|maximise|minimise|fortnight)\b", re.I), "British / Australian English"),
    (re.compile(r"\b(?:kindly|prepone|do the needful|yaar|bhai)\b", re.I), "Indian English"),
)


@dataclass(frozen=True)
class AccentNormalizationResult:
    """Normalized text plus optional detected accent/dialect hint."""

    original: str
    normalized: str
    changed: bool
    accent_hint: str = ""


def normalize_accented_transcript(text: str, *, include_wake: bool = True) -> AccentNormalizationResult:
    """Normalize accent-shifted ASR tokens into clean canonical English for Sirva's NLU."""
    raw = (text or "").strip()
    if not raw:
        return AccentNormalizationResult(original="", normalized="", changed=False)

    # Preserve raw CMD invocations and URLs untouched
    low = raw.lower()
    if low.startswith(("cmd ", "run cmd ", "terminal ", "http://", "https://")):
        return AccentNormalizationResult(original=raw, normalized=raw, changed=False)

    hint = ""
    for pat, label in _ACCENT_HINTS:
        if pat.search(raw):
            hint = label
            break

    out = raw
    if include_wake:
        for pat, repl in ACCENT_WAKE_PATTERNS:
            out = pat.sub(repl, out)

    for pat, repl in ACCENT_COMMAND_PATTERNS:
        out = pat.sub(repl, out)

    out = re.sub(r"\s+", " ", out).strip()
    return AccentNormalizationResult(
        original=raw,
        normalized=out,
        changed=(out.lower() != raw.lower()),
        accent_hint=hint,
    )
