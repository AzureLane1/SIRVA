"""Machine Learning Phonetic & Character N-Gram Wake-Word Classifier for SIRVA.

Solves real-world ASR misrecognitions of the invented name "SIRVA" (for example,
Vosk / Google STT hearing "sarah", "sara", "sierra", "serva", "silva", "sirba",
"servo", "silver", "server", "shiva", "surfer", "sera", "sira", "sir va") using
a trained L2-regularized Logistic Regression model over:
  - Character 2/3/4-grams of the candidate wake token
  - Phonetic consonant skeleton & vowel class (handles f/p, v/b, r/l, s/z/sh accent shifts)
  - Normalized Levenshtein similarity to "sirva" and "serva"
  - Contextual features: standalone utterance, leading wake prefix ("hey"/"hi"/"ok"),
    utterance word count, assistant command verb following the token vs conversational predicate.

Zero heavy runtime dependencies (pure Python inference in <0.15 ms) so it ships cleanly
inside standalone SIRVA.exe.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any


def _default_ml_weights_path() -> Path:
    base = Path(__file__).resolve().parent / "models" / "sirva_wake_ml.json"
    if base.exists():
        return base
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "sirva" / "voice" / "models" / "sirva_wake_ml.json"
        if bundled.exists():
            return bundled
    return base


DEFAULT_WAKE_ML_PATH = _default_ml_weights_path()

WAKE_PREFIX_WORDS: frozenset[str] = frozenset(
    {"hey", "hi", "hello", "ok", "okay", "yo", "hay", "hoy", "oi", "excuse"}
)

COMMAND_STARTERS: frozenset[str] = frozenset(
    {
        "open", "close", "launch", "start", "stop", "check", "run", "show", "tell",
        "what", "what's", "whats", "who", "when", "where", "why", "how",
        "set", "turn", "switch", "dim", "brighten", "mute", "unmute", "raise", "lower",
        "volume", "brightness", "battery", "weather", "news", "time", "date", "system",
        "diagnostics", "play", "pause", "next", "previous", "skip", "search", "find",
        "look", "scan", "inspect", "review", "read", "write", "type", "save", "create",
        "make", "remind", "timer", "alarm", "sync", "lock", "sleep", "restart",
        "help", "can", "could", "would", "please", "do", "are", "is", "explain",
        "summarize", "translate", "calculate", "convert", "toggle", "activate", "off",
        "buksan", "isara", "patayin", "anong", "ano", "kamusta", "kumusta",
        "lakasan", "hinaan", "babaan", "taasan", "paki",
    }
)

CONVERSATIONAL_PREDICATES: frozenset[str] = frozenset(
    {
        "went", "said", "told", "asked", "lives", "works", "came", "called", "bought",
        "has", "had", "was", "were", "will", "got", "loves", "likes", "made", "gave",
        "crashed", "restarted", "rebooted", "responded", "failed", "timed", "down",
        "necklace", "ring", "coin", "medal", "spoon", "car", "mountains", "nevada",
        "leone", "number", "desk", "center", "centre", "cost", "fee", "station",
        "area", "tension", "water", "today", "yesterday", "tomorrow", "too", "also",
        "and", "or", "with", "from", "at", "in", "on", "to", "for", "of",
    }
)

NON_WAKE_PRECEDERS: frozenset[str] = frozenset(
    {
        "my", "our", "your", "his", "her", "their", "the", "a", "an", "this", "that",
        "friend", "sister", "brother", "mom", "cousin", "boss", "teacher", "web",
        "game", "discord", "minecraft", "database", "mail", "file", "cloud", "proxy",
        "customer", "room", "self", "full", "take", "complete", "online", "phone",
        "tell", "ask", "call", "text", "email", "meet", "saw", "seen", "about", "like",
        "restart", "fix", "connect", "join", "ping", "buy", "wear", "gold", "sterling",
    }
)

# Exact tokens we NEVER treat as SIRVA unless literally "sirva"
HARD_STOP_TOKENS: frozenset[str] = frozenset(
    {
        "service", "services", "several", "certain", "certainly", "circle", "surface",
        "survival", "survive", "search", "searching", "sorry", "sure", "start", "stop",
        "status", "system", "study", "sync", "screen", "spotify", "settings", "sleep",
        "seven", "six", "second", "serious", "simple", "single", "small", "smart",
        "sound", "speak", "super", "support", "sweet", "summer", "sunday", "saturday",
    }
)

_TOKEN_RE = re.compile(r"[a-z']+", re.I)


def phonetic_skeleton(word: str) -> str:
    """Accent-robust phonetic consonant code (handles PH v/b, f/p, r/l, s/z/sh, soft c)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    w = w.replace("ph", "f").replace("sh", "s").replace("ch", "s").replace("th", "t")
    w = w.replace("ce", "se").replace("ci", "si").replace("cy", "sy")
    w = w.replace("qu", "k").replace("ck", "k").replace("gh", "")
    # Collapse common accent consonant equivalences
    trans = str.maketrans(
        {
            "z": "s",
            "v": "f",
            "b": "f",
            "p": "f",
            "l": "r",
            "w": "f",
            "d": "t",
            "g": "k",
            "q": "k",
            "x": "s",
        }
    )
    first = w[0].translate(trans)
    body = "".join(ch for ch in w[1:].translate(trans) if ch not in "aeiouyh")
    code = first + body
    # Collapse adjacent duplicates
    dedup: list[str] = []
    for ch in code:
        if not dedup or dedup[-1] != ch:
            dedup.append(ch)
    return "".join(dedup)


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def extract_candidate_span(transcript: str) -> tuple[str, bool, str, str, int, str]:
    """Return (candidate_token, has_prefix, prev_word, next_word, total_words, trailing_text)."""
    cleaned = (transcript or "").strip()
    if not cleaned:
        return "", False, "", "", 0, ""

    matches = list(_TOKEN_RE.finditer(cleaned))
    if not matches:
        return "", False, "", "", 0, ""

    words = [m.group(0).lower().strip("'") for m in matches]
    n = len(words)

    idx = 0
    has_prefix = False
    prev_word = ""

    # Handle "excuse me <cand>"
    if n >= 3 and words[0] == "excuse" and words[1] == "me":
        idx = 2
        has_prefix = True
        prev_word = "me"
    elif n >= 2 and words[0] in WAKE_PREFIX_WORDS:
        idx = 1
        has_prefix = True
        prev_word = words[0]
    else:
        # Check if a wake prefix appears inside a short sentence (e.g. "um hey sarah open chrome")
        for i in range(min(3, n - 1)):
            if words[i] in WAKE_PREFIX_WORDS and (i == 0 or words[i - 1] in {"um", "uh", "oh", "well", "please"}):
                idx = i + 1
                has_prefix = True
                prev_word = words[i]
                break

    # Handle split two-word ASR transcriptions like "sir va", "sir ba", "serve a", "siri va"
    cand = words[idx]
    end_char = matches[idx].end()
    next_idx = idx + 1
    if idx + 1 < n and f"{words[idx]} {words[idx + 1]}" in {
        "sir va", "sir ba", "sir vaa", "sir fa", "serve a", "serve her", "siri va", "sir wa", "sir bah",
    }:
        cand = words[idx] + words[idx + 1]
        end_char = matches[idx + 1].end()
        next_idx = idx + 2

    if idx > 0 and not has_prefix:
        prev_word = words[idx - 1]
    next_word = words[next_idx] if next_idx < n else ""
    trailing = cleaned[end_char:].strip(" \t\r\n,.:;!?-")
    return cand, has_prefix, prev_word, next_word, n, trailing


def extract_wake_features(transcript: str) -> dict[str, float]:
    """Extract sparse phonetic, character n-gram, and contextual features for ML classification."""
    cand, has_prefix, prev_word, next_word, n_words, _trailing = extract_candidate_span(transcript)
    feats: dict[str, float] = {}
    if not cand:
        return feats

    w = re.sub(r"[^a-z]", "", cand.lower())
    if not w:
        return feats

    # Exact token & padded character 2/3/4-grams
    feats[f"tok:{w}"] = 1.0
    padded = f"<{w}>"
    for k in (2, 3, 4):
        for i in range(max(0, len(padded) - k + 1)):
            feats[f"ng{k}:{padded[i : i + k]}"] = 1.0

    # Phonetic skeleton
    skel = phonetic_skeleton(w)
    feats[f"skel:{skel}"] = 1.0
    if skel == "srf":
        feats["skel_exact_srf"] = 1.0
    elif skel in {"sr", "srf", "sfr", "sft"}:
        feats["skel_near_sirva"] = 1.0

    # Normalized edit similarity to "sirva" and "serva"
    d_sirva = levenshtein_distance(w, "sirva")
    d_serva = levenshtein_distance(w, "serva")
    best_d = min(d_sirva, d_serva)
    max_len = float(max(len(w), 5))
    feats["sim_sirva"] = max(0.0, 1.0 - best_d / max_len)
    feats["dist_le_1"] = 1.0 if best_d <= 1 else 0.0
    feats["dist_le_2"] = 1.0 if best_d <= 2 else 0.0
    feats["starts_s_c_z"] = 1.0 if w[0] in "scz" else 0.0
    feats["ends_a_o_er_ah"] = 1.0 if (w.endswith(("a", "ah", "o", "er", "uh")) and len(w) >= 3) else 0.0
    feats["len_ok"] = 1.0 if 4 <= len(w) <= 7 else 0.0
    feats["is_hard_stop"] = 1.0 if w in HARD_STOP_TOKENS else 0.0

    # Context & syntax features
    is_standalone = (n_words == 1) or (has_prefix and not next_word)
    feats["ctx:has_prefix"] = 1.0 if has_prefix else 0.0
    feats["ctx:standalone"] = 1.0 if is_standalone else 0.0
    feats["ctx:short_utt"] = 1.0 if n_words <= 3 else 0.0
    feats["ctx:long_utt"] = 1.0 if n_words >= 7 else 0.0
    feats["ctx:next_cmd"] = 1.0 if next_word in COMMAND_STARTERS else 0.0
    feats["ctx:next_conv"] = 1.0 if next_word in CONVERSATIONAL_PREDICATES else 0.0
    feats["ctx:prev_nonwake"] = 1.0 if prev_word in NON_WAKE_PRECEDERS else 0.0

    # Interaction indicators (critical for distinguishing "sarah" wake vs "sarah went home")
    all_words = [m.group(0).lower().strip("'") for m in _TOKEN_RE.finditer(transcript)]
    has_nonwake_any_before = any(pw in NON_WAKE_PRECEDERS for pw in all_words[:2]) and not has_prefix
    feats["ctx:nonwake_lead"] = 1.0 if has_nonwake_any_before else 0.0
    if feats["dist_le_2"] and is_standalone:
        feats["ix:close_standalone"] = 1.0
    if feats["dist_le_2"] and has_prefix:
        feats["ix:close_prefixed"] = 1.0
    if feats["dist_le_2"] and next_word in COMMAND_STARTERS:
        feats["ix:close_plus_cmd"] = 1.0
    if next_word in CONVERSATIONAL_PREDICATES and w != "sirva":
        feats["ix:ambig_conv_pred"] = 1.0

    return feats


@dataclass(frozen=True)
class WakeMLPrediction:
    is_wake: bool
    probability: float
    candidate: str
    trailing_command: str
    normalized_text: str


class SirvaWakeMLClassifier:
    """Trained L2-regularized Logistic Regression classifier for SIRVA wake transcripts."""

    def __init__(self, weights_path: Path | None = None, threshold: float = 0.62) -> None:
        self.weights_path = weights_path or DEFAULT_WAKE_ML_PATH
        self.threshold = float(threshold)
        self.bias: float = -2.0
        self.weights: dict[str, float] = {}
        self.is_loaded: bool = False
        self.metadata: dict[str, Any] = {}
        self._load(self.weights_path)

    def _load(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.bias = float(raw.get("bias", -2.0))
            self.threshold = float(raw.get("threshold", self.threshold))
            self.weights = {str(k): float(v) for k, v in (raw.get("weights") or {}).items()}
            self.metadata = dict(raw.get("metadata") or {})
            self.is_loaded = bool(self.weights)
        except Exception:
            self.is_loaded = False

    def save(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Prune near-zero weights to keep model JSON compact & fast
        compact = {k: round(float(v), 5) for k, v in self.weights.items() if abs(float(v)) >= 0.008}
        payload = {
            "model": "SirvaWakeLogisticRegression-v1",
            "bias": round(float(self.bias), 5),
            "threshold": round(float(self.threshold), 4),
            "num_features": len(compact),
            "metadata": metadata or self.metadata,
            "weights": compact,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def predict(self, transcript: str, *, threshold: float | None = None) -> WakeMLPrediction:
        """Score *transcript* and return whether the speaker was calling SIRVA."""
        cleaned = (transcript or "").strip()
        if not cleaned:
            return WakeMLPrediction(False, 0.0, "", "", "")

        cand, has_prefix, prev_word, next_word, n_words, trailing = extract_candidate_span(cleaned)
        w = re.sub(r"[^a-z]", "", cand.lower())
        if not w or w in HARD_STOP_TOKENS:
            return WakeMLPrediction(False, 0.01, w, "", cleaned)

        # Reject sentences starting with possessive/article/verb + ambiguous word (e.g. "my friend sarah")
        if prev_word in NON_WAKE_PRECEDERS and not has_prefix and w != "sirva":
            return WakeMLPrediction(False, 0.02, w, "", cleaned)

        # Require candidate to stay phonetically plausible for SIRVA
        d_min = min(levenshtein_distance(w, "sirva"), levenshtein_distance(w, "serva"))
        skel = phonetic_skeleton(w)
        if d_min > 3 and skel not in {"srf", "sr"}:
            return WakeMLPrediction(False, 0.01, w, "", cleaned)

        if not self.is_loaded:
            # Lightweight safe heuristic fallback if JSON weights are absent
            is_close = w in {"sirva", "serva", "silva", "sirba", "cerva", "surva", "sirvah", "sarah", "sara", "sierra", "servo"}
            standalone_or_cmd = (n_words == 1) or has_prefix or (next_word in COMMAND_STARTERS)
            ok = bool(is_close and standalone_or_cmd and next_word not in CONVERSATIONAL_PREDICATES)
            prob = 0.88 if ok else 0.05
        else:
            feats = extract_wake_features(cleaned)
            logit = self.bias
            wmap = self.weights
            for fk, fv in feats.items():
                wt = wmap.get(fk)
                if wt is not None:
                    logit += wt * fv
            logit = max(-25.0, min(25.0, logit))
            prob = 1.0 / (1.0 + math.exp(-logit))

        thr = self.threshold if threshold is None else float(threshold)
        is_wake = prob >= thr
        if is_wake:
            norm = f"SIRVA, {trailing}" if trailing else "SIRVA"
        else:
            norm = cleaned
        return WakeMLPrediction(
            is_wake=is_wake,
            probability=round(prob, 4),
            candidate=w,
            trailing_command=trailing if is_wake else "",
            normalized_text=norm,
        )


_SINGLETON: SirvaWakeMLClassifier | None = None


def get_wake_ml_classifier() -> SirvaWakeMLClassifier:
    """Return cached process-wide SirvaWakeMLClassifier instance."""
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = SirvaWakeMLClassifier()
    return _SINGLETON
