"""Configuration management for Sirva.

Loads defaults, persistent user settings from ``~/.sirva/config.json``, and
environment overrides from ``.env`` or OS environment variables.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


APP_DATA_DIR = Path.home() / ".sirva"
CONFIG_FILE = APP_DATA_DIR / "config.json"
STICKY_NOTES_FILE = APP_DATA_DIR / "sticky_notes.json"


DEFAULT_MODEL = "gemini-4-hydrogen"
# Deployed Sirva Cloud Cloudflare Worker (keeps GEMINI_API_KEY encrypted on the server
# so every Sirva.exe user gets full Gemini 4 AI + Screen Vision out-of-the-box with zero setup!)
DEFAULT_BACKEND_URL = "https://tuffy-cloud-backend.michaelaraneta457.workers.dev"

DEPRECATED_MODELS: frozenset[str] = frozenset(
    {
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
    }
)


@dataclass
class SirvaConfig:
    """User-configurable settings for Sirva."""

    gemini_api_key: str = ""
    backend_url: str = DEFAULT_BACKEND_URL
    use_vertex_ai: bool = False
    model: str = DEFAULT_MODEL
    wake_word: str = "sirva"
    wake_word_enabled: bool = True
    hotkey: str = "ctrl+space"
    tts_enabled: bool = True
    tts_voice: str = "en-US-AriaNeural"
    tts_rate: str = "+4%"
    edge_glow_enabled: bool = True
    learning_enabled: bool = True
    run_on_startup: bool = True
    cloud_sync_enabled: bool = True
    cloud_sync_dir: str = ""
    cloud_sync_user_id: str = "default"
    cloud_sync_secret: str = ""
    openjarvis_enabled: bool = True
    openjarvis_mode: str = "hybrid"  # "hybrid" | "local_first" | "cloud_only"
    openjarvis_server_url: str = "http://localhost:8000"
    openjarvis_ollama_url: str = "http://localhost:11434"
    openjarvis_local_model: str = ""
    auto_hide_seconds: float = 10.0
    overlay_position: str = "bottom-center"  # bottom-center | top-center | custom
    overlay_x: int | None = None
    overlay_y: int | None = None
    mic_device_index: int | None = None
    energy_threshold: int = 70
    ambient_noise_duration: float = 0.45
    listen_timeout: float = 8.0
    phrase_time_limit: float = 25.0
    post_speech_silence: float = 1.05
    wake_responses: list[str] = field(
        default_factory=lambda: [
            "At your service. What can I do for you?",
            "Yes, I'm here. Go ahead.",
            "Online and listening.",
            "Ready — what do you need?",
            "Right here, how can I help?",
            "Listening. What's the mission?",
        ]
    )

    @classmethod
    def load(cls, config_path: Path | None = None, env_path: Path | None = None) -> "SirvaConfig":
        """Load configuration from JSON file and environment variables."""
        if load_dotenv is not None:
            if env_path is not None:
                load_dotenv(dotenv_path=env_path, override=False)
            else:
                load_dotenv(override=False)

        path = config_path or CONFIG_FILE
        data: dict[str, Any] = {}
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    data.update(raw)
            except (OSError, json.JSONDecodeError):
                pass

        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        cfg = cls(**filtered)

        # Auto-upgrade retired Gemini 2.x model IDs to Gemini 4 Hydrogen
        if cfg.model.strip().lower() in DEPRECATED_MODELS:
            cfg.model = DEFAULT_MODEL

        # Auto-migrate legacy/blank wake word -> "sirva"
        if cfg.wake_word.strip().lower() in ("", "tuffy", "taffy"):
            cfg.wake_word = "sirva"

        # Enforce consistent female neural voice (never drift back to a male voice from old configs)
        from sirva.voice.tts import enforce_female_voice

        cfg.tts_voice = enforce_female_voice(cfg.tts_voice)

        # Upgrade old high default (300) to far-field sensitive threshold (90)
        if cfg.energy_threshold == 300:
            cfg.energy_threshold = 90

        # Auto-migrate previous post-speech pause presets (0.55s cut off mid-sentence; 2.0s felt sluggish)
        # -> balanced 1.05s (instant short phrases like 'Good morning' still finish in ~0.51s via VAD!)
        if any(abs(float(cfg.post_speech_silence) - old) < 0.05 for old in (0.55, 0.85, 0.9, 1.1, 1.35, 2.0)):
            cfg.post_speech_silence = 1.05

        # Normalize OpenJarvis routing mode
        if cfg.openjarvis_mode.strip().lower() not in ("hybrid", "local_first", "cloud_only"):
            cfg.openjarvis_mode = "hybrid"

        # Ensure empty saved backend_url upgrades to the hosted SIRVA Cloud backend
        if not cfg.backend_url.strip() and DEFAULT_BACKEND_URL:
            cfg.backend_url = DEFAULT_BACKEND_URL

        # Environment variables override empty or explicitly configured fields
        env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if env_key and env_key != "your_gemini_api_key_here" and not cfg.gemini_api_key:
            cfg.gemini_api_key = env_key.strip()

        if os.getenv("SIRVA_BACKEND_URL"):
            cfg.backend_url = os.environ["SIRVA_BACKEND_URL"].strip().rstrip("/")
        if os.getenv("SIRVA_MODEL"):
            cfg.model = os.environ["SIRVA_MODEL"].strip()
        if os.getenv("SIRVA_VOICE"):
            cfg.tts_voice = os.environ["SIRVA_VOICE"].strip()
        if os.getenv("SIRVA_HOTKEY"):
            cfg.hotkey = os.environ["SIRVA_HOTKEY"].strip().lower()
        if os.getenv("SIRVA_OPENJARVIS_MODE"):
            m = os.environ["SIRVA_OPENJARVIS_MODE"].strip().lower()
            if m in ("hybrid", "local_first", "cloud_only"):
                cfg.openjarvis_mode = m

        return cfg

    def save(self, config_path: Path | None = None) -> Path:
        """Persist configuration to disk."""
        path = config_path or CONFIG_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key != "your_gemini_api_key_here")

    @property
    def has_cloud_backend(self) -> bool:
        url = (self.backend_url or "").strip()
        return url.startswith(("http://", "https://"))

    @property
    def has_ai_access(self) -> bool:
        return self.has_api_key or self.has_cloud_backend
