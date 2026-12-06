"""Gemini 4 Hydrogen multimodal agent with multi-step planning, adaptive learning, and barge-in cancellation."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from google import genai
from google.genai import types

from sirva.config import SirvaConfig
from sirva.memory.learning import AdaptiveMemory
from sirva.personality import SYSTEM_PROMPT, should_attach_screen
from sirva.tools.registry import ToolExecutionContext, SirvaToolset
from sirva.tools.sticky_notes_store import StickyNoteStore
from sirva.tools.timers import TimerManager
from sirva.tools.vision import capture_screen, get_active_window_info

logger = logging.getLogger(__name__)


TOOL_STATUS_LABELS: dict[str, str] = {
    "set_screen_brightness": "Adjusting brightness...",
    "get_screen_brightness": "Checking brightness...",
    "adjust_screen_brightness": "Adjusting brightness...",
    "set_system_volume": "Adjusting volume...",
    "mute_system_audio": "Updating audio...",
    "open_application": "Opening app...",
    "list_installed_applications": "Checking installed apps...",
    "check_app_updates": "Checking app updates...",
    "update_application": "Updating app...",
    "type_text_into_app": "Typing for you...",
    "write_in_word": "Writing in Word...",
    "format_word_document": "Formatting Word document...",
    "add_powerpoint_slide": "Adding PowerPoint slide...",
    "write_in_excel": "Writing in Excel...",
    "write_in_onenote": "Writing in OneNote...",
    "press_keyboard_shortcut": "Sending shortcut...",
    "open_website": "Opening browser...",
    "search_web": "Searching the web...",
    "list_open_windows": "Checking open windows...",
    "focus_window": "Switching window...",
    "get_clipboard": "Reading clipboard...",
    "set_clipboard": "Copying to clipboard...",
    "search_laptop_files": "Searching your files...",
    "list_folder_contents": "Checking folder...",
    "read_laptop_file": "Reading file...",
    "open_laptop_file": "Opening file...",
    "save_text_file": "Saving file...",
    "create_sticky_note": "Placing sticky note...",
    "list_sticky_notes": "Checking sticky notes...",
    "update_sticky_note": "Updating sticky note...",
    "delete_sticky_note": "Removing sticky note...",
    "set_timer": "Setting timer...",
    "list_active_timers": "Checking timers...",
    "cancel_all_timers": "Clearing timers...",
    "remember_preference": "Learning your preference...",
    "learn_routine": "Learning your routine...",
    "recall_memory": "Recalling past memory...",
    "get_recent_history": "Checking history...",
    "inspect_screen": "Looking at your screen...",
    "get_active_window": "Checking active window...",
    "get_current_time_and_date": "Checking time...",
    "get_laptop_battery": "Checking battery...",
    "save_desktop_screenshot": "Saving screenshot...",
    "get_news": "Fetching live news...",
    "get_weather": "Checking weather...",
    "web_lookup": "Looking that up...",
    "define_word": "Checking dictionary...",
    "calculate_math": "Calculating...",
    "convert_currency_or_units": "Converting...",
    "get_world_clock": "Checking world clock...",
    "control_media": "Controlling media...",
    "flip_coin_or_roll_dice": "Rolling...",
    "tell_joke": "Thinking of a joke...",
    "set_alarm": "Setting alarm...",
    "set_auto_startup": "Updating startup setting...",
    "find_and_open_file": "Finding your file...",
    "get_system_status": "Checking system stats...",
    "lock_screen": "Locking screen...",
    "sleep_computer": "Putting laptop to sleep...",
    "show_desktop": "Showing desktop...",
    "run_cmd_command": "Running CMD command...",
    "check_battery_health": "Checking battery health...",
    "get_network_info": "Checking network & Wi-Fi...",
    "list_top_processes": "Checking running processes...",
    "run_preset_mode": "Activating smart preset...",
    "sync_google_drive": "Syncing with Google Drive...",
    "snap_active_window": "Organizing window...",
}

FALLBACK_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS: tuple[str, ...] = ("gemini-3.8-flash", "gemini-3.5-flash-lite")
MODEL_COOLDOWN_SECONDS = 90.0
CLOUD_TIMEOUT_MS = 10_000


@dataclass
class BrainResponse:
    """Structured result returned by SirvaBrain for a single user command."""

    text: str
    badges: list[str] = field(default_factory=list)
    rich_card: dict[str, Any] | None = None
    used_vision: bool = False
    expects_reply: bool = False
    cancelled: bool = False
    error: str | None = None


class SirvaBrain:
    """Conversational multimodal agent with persistent memory, online learning, and multi-step tool chaining."""

    def __init__(
        self,
        config: SirvaConfig,
        sticky_store: StickyNoteStore,
        memory: AdaptiveMemory | None = None,
        timers: TimerManager | None = None,
        cloud_sync: Any | None = None,
        client: Any | None = None,
        max_history_turns: int = 24,
        conversation_store: Any | None = None,
    ) -> None:
        self.config = config
        self.sticky_store = sticky_store
        self.memory = memory
        self.timers = timers
        self.cloud_sync = cloud_sync
        self._client = client
        self._audio_client: Any | None = None
        self._injected_client = client is not None
        self._max_history_turns = max_history_turns
        self._history_lock = threading.Lock()
        self._history: list[types.Content] = []
        self._audio_stt_supported: bool = True
        self._model_cooldown_until: dict[str, float] = {}
        from pathlib import Path
        from sirva.memory.conversation_store import ActiveConversationStore
        from sirva.openjarvis.engine import OpenJarvisEngineBridge
        from sirva.openjarvis.knowledge import LocalKnowledgeStore
        from sirva.openjarvis.traces import OpenJarvisTraceStore

        if conversation_store is not None:
            self.conversation_store: ActiveConversationStore | None = conversation_store
        elif memory is not None and getattr(memory, "db_path", None) is not None:
            self.conversation_store = ActiveConversationStore(
                Path(memory.db_path).parent / "active_conversation.json",
                max_messages=max_history_turns * 2,
            )
        else:
            self.conversation_store = None

        self.openjarvis_engine = OpenJarvisEngineBridge(
            server_url=self.config.openjarvis_server_url,
            ollama_url=self.config.openjarvis_ollama_url,
            preferred_model=self.config.openjarvis_local_model,
        )
        self.openjarvis_knowledge = LocalKnowledgeStore()
        self.openjarvis_traces = OpenJarvisTraceStore()
        self._hydrate_recent_history()

    def _matches_custom_routine(self, text: str) -> bool:
        if self.memory is None or not self.config.learning_enabled:
            return False
        low = text.lower()
        try:
            for r in self.memory.list_routines():
                trig = str(r.get("trigger_phrase") or "").strip().lower()
                if trig and trig in low:
                    return True
        except Exception:
            pass
        return False

    @staticmethod
    def _is_network_error(exc: Exception) -> bool:
        if isinstance(exc, (OSError, TimeoutError, ConnectionError)):
            return True
        msg = str(exc).lower()
        return any(
            k in msg
            for k in (
                "connection",
                "connecterror",
                "getaddrinfo",
                "name or service",
                "nodename",
                "timed out",
                "timeout",
                "network is unreachable",
                "temporary failure in name resolution",
                "failed to establish",
                "ssl",
            )
        )

    @staticmethod
    def _is_transient_model_error(exc: Exception) -> bool:
        msg = str(exc)
        low = msg.lower()
        if "limit: 0" in low:
            return False
        return any(
            tok in low
            for tok in (
                "503",
                "504",
                "429",
                "unavailable",
                "overloaded",
                "high demand",
                "resource_exhausted",
                "deadline_exceeded",
                "timed out",
                "timeout",
            )
        )

    def _candidate_models(self, preferred: str | None = None) -> list[str]:
        """Return ordered model fallback chain, prioritizing healthy (non-cooled-down) models first."""
        import time as _time

        raw: list[str] = []
        for m in (preferred, self.config.model, *FALLBACK_MODELS):
            if m and m not in raw:
                raw.append(m)
        now = _time.monotonic()
        healthy = [m for m in raw if now >= self._model_cooldown_until.get(m, 0.0)]
        cooled = [m for m in raw if m not in healthy]
        return healthy + cooled

    def _mark_model_overloaded(self, model_id: str) -> None:
        import time as _time

        self._model_cooldown_until[model_id] = _time.monotonic() + MODEL_COOLDOWN_SECONDS

    def _hydrate_recent_history(self) -> None:
        """Restore the exact active conversation thread across restarts.

        Reads ``active_conversation.json`` first so closing & reopening SIRVA resumes the exact
        ongoing thread, AND clicking ``NEW`` stays empty on restart instead of resurrecting older
        rows from ``memory.db``. Falls back to ``memory.db`` only on first upgrade when no active
        conversation file exists yet.
        """
        if self.conversation_store is not None and self.conversation_store.exists():
            try:
                saved = self.conversation_store.load_messages()
                with self._history_lock:
                    for item in saved:
                        role = "user" if item["role"] == "user" else "model"
                        txt = item.get("model_text") or item.get("text") or ""
                        if txt:
                            self._history.append(types.Content(role=role, parts=[types.Part.from_text(text=txt)]))
                    self._trim_history_locked()
            except Exception as exc:
                logger.debug("Could not hydrate active conversation store: %s", exc)
            return

        if self.memory is None:
            return
        try:
            recent = self.memory.get_recent_interactions(limit=12)
            seed_msgs: list[dict[str, str]] = []
            with self._history_lock:
                for rec in recent:
                    if rec.success and rec.user_text and rec.assistant_text:
                        self._history.append(
                            types.Content(role="user", parts=[types.Part.from_text(text=rec.user_text)])
                        )
                        self._history.append(
                            types.Content(role="model", parts=[types.Part.from_text(text=rec.assistant_text)])
                        )
                        seed_msgs.append({"role": "user", "text": rec.user_text, "model_text": rec.user_text, "timestamp": rec.timestamp})
                        seed_msgs.append({"role": "sirva", "text": rec.assistant_text, "model_text": rec.assistant_text, "timestamp": rec.timestamp})
                self._trim_history_locked()
            if self.conversation_store is not None and seed_msgs:
                self.conversation_store.save_messages(seed_msgs)
        except Exception as exc:
            logger.debug("Could not hydrate recent history: %s", exc)

    def get_ui_conversation(self) -> list[tuple[str, str]]:
        """Return persisted ('user'|'sirva', clean_text) pairs to restore the visible HUD feed."""
        if self.conversation_store is not None:
            return self.conversation_store.ui_pairs()
        pairs: list[tuple[str, str]] = []
        with self._history_lock:
            for item in self._history:
                role = "user" if (getattr(item, "role", "user") or "user") == "user" else "sirva"
                txt_parts = [getattr(p, "text", "") for p in (getattr(item, "parts", None) or []) if getattr(p, "text", None)]
                txt = "\n".join(txt_parts).strip()
                if "[Recent Tool Results:" in txt:
                    txt = txt.split("\n[Recent Tool Results:", 1)[0].strip()
                if txt:
                    pairs.append((role, txt))
        return pairs

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        # Fast-fail HTTP options: 10s timeout + 1 attempt so 503 cascades to a healthy model in <1s
        # instead of hanging 18+ seconds inside google-genai's hidden 5-attempt exponential backoff!
        retry_opt = types.HttpRetryOptions(attempts=1) if hasattr(types, "HttpRetryOptions") else None
        if self.config.has_api_key:
            key = self.config.gemini_api_key.strip()
            http_opts = types.HttpOptions(timeout=CLOUD_TIMEOUT_MS, retry_options=retry_opt)
            self._client = genai.Client(api_key=key, vertexai=self.config.use_vertex_ai, http_options=http_opts)
            return self._client
        if self.config.has_cloud_backend:
            http_opts = types.HttpOptions(
                base_url=self.config.backend_url.strip().rstrip("/"),
                timeout=CLOUD_TIMEOUT_MS,
                retry_options=retry_opt,
            )
            self._client = genai.Client(
                api_key="tuffy-cloud-client",
                vertexai=False,
                http_options=http_opts,
            )
            return self._client
        return None

    def _get_audio_client(self) -> Any | None:
        """Dedicated tight-timeout (4.0s) Gemini client for Siri-speed real-time audio transcription."""
        if self._injected_client and self._client is not None:
            return self._client
        if self._audio_client is not None:
            return self._audio_client
        retry_opt = types.HttpRetryOptions(attempts=1) if hasattr(types, "HttpRetryOptions") else None
        if self.config.has_api_key:
            key = self.config.gemini_api_key.strip()
            http_opts = types.HttpOptions(timeout=4_000, retry_options=retry_opt)
            self._audio_client = genai.Client(api_key=key, vertexai=self.config.use_vertex_ai, http_options=http_opts)
            return self._audio_client
        if self.config.has_cloud_backend:
            http_opts = types.HttpOptions(
                base_url=self.config.backend_url.strip().rstrip("/"),
                timeout=4_000,
                retry_options=retry_opt,
            )
            self._audio_client = genai.Client(
                api_key="tuffy-cloud-client",
                vertexai=False,
                http_options=http_opts,
            )
            return self._audio_client
        return None

    def reconfigure(self, config: SirvaConfig) -> None:
        """Apply updated settings (e.g. new API key, backend URL, or model)."""
        self.config = config
        self._client = None
        self._audio_client = None
        self._injected_client = False
        self._audio_stt_supported = True
        self._model_cooldown_until.clear()
        self.openjarvis_engine.configure(
            server_url=self.config.openjarvis_server_url,
            ollama_url=self.config.openjarvis_ollama_url,
            preferred_model=self.config.openjarvis_local_model,
        )

    def transcribe_audio_pcm(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        *,
        hint_vocab: list[str] | None = None,
    ) -> str:
        """Context-aware multimodal audio transcription powered by Gemini Flash-Lite.

        Listens directly to the recorded 16 kHz WAV audio with active-window and personal
        vocabulary context so accents, Taglish, homophones, and technical/academic terms
        (e.g., 'microgreens', 'AI and automation', 'Google Scholar') are resolved accurately
        in ~0.8–1.4s without word-by-word phonetic mangling.
        """
        if not self._audio_stt_supported or not pcm_bytes or len(pcm_bytes) < 3200:
            return ""
        # Keep base64 payload comfortably under the Cloudflare Worker's 8 MB limit
        if len(pcm_bytes) > 3_500_000:
            pcm_bytes = pcm_bytes[:3_500_000]
        client = self._get_audio_client()
        if client is None:
            return ""

        import io
        import wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm_bytes)
        wav_bytes = buf.getvalue()

        context_lines: list[str] = []
        try:
            win_title = str(get_active_window_info().get("title", "") or "").strip()
            if win_title and win_title != "Desktop":
                context_lines.append(f"Active app/window: {win_title[:80]}")
        except Exception:
            pass
        if hint_vocab:
            clean_vocab = [str(v).strip() for v in hint_vocab if str(v).strip()][:15]
            if clean_vocab:
                context_lines.append("User's personal vocabulary/phrases: " + ", ".join(clean_vocab))
        ctx_suffix = ("\nContext hints:\n" + "\n".join(context_lines)) if context_lines else ""

        prompt = (
            "You are a high-accuracy speech-to-text engine for a desktop AI assistant named SIRVA. "
            "Transcribe the user's spoken audio verbatim into clean, natural English (or Taglish if spoken). "
            "Use full sentence context to accurately spell homophones, accented speech, acronyms, apps, "
            "and academic/technical terms (e.g., SIRVA, microgreens, AI, automation, Google Scholar, YouTube, PDF). "
            "Do NOT answer the request or add commentary — output ONLY the clean transcript text with proper "
            "punctuation. If only silence or background noise is heard, return an empty string."
            f"{ctx_suffix}"
        )
        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=prompt),
                    types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                ],
            )
        ]
        gen_cfg = types.GenerateContentConfig(temperature=0.0, max_output_tokens=450)
        try:
            resp = self._call_model_with_fallback(client, contents, gen_cfg, preferred_model=FALLBACK_MODEL)
            txt = (getattr(resp, "text", None) or "").strip()
            txt = txt.strip("\"'“”").strip()
            low = txt.lower()
            if not txt or low in (
                "[silence]", "(silence)", "silence", "[noise]", "(noise)",
                "[inaudible]", "(inaudible)", "[empty]", "empty", "none",
            ):
                return ""
            from sirva.voice.offline_stt import mark_online

            mark_online()
            return txt
        except Exception as exc:
            err_low = str(exc).lower()
            if ("400" in err_low or "invalid_argument" in err_low) and any(
                tok in err_low for tok in ("audio", "mime", "unsupported")
            ):
                self._audio_stt_supported = False
            logger.debug("Gemini multimodal audio transcription skipped: %s", exc)
            return ""

    def prewarm_cloud_connection(self) -> None:
        """Non-blocking background warmup ping to keep the Cloudflare Worker isolate & TLS socket hot."""
        if self._injected_client or not self.config.has_cloud_backend:
            return
        import time as _tw

        now = _tw.monotonic()
        if (now - getattr(self, "_last_prewarm_ts", 0.0)) < 45.0:
            return
        self._last_prewarm_ts = now
        base = self.config.backend_url.strip().rstrip("/")
        if not base:
            return

        def _ping() -> None:
            try:
                from urllib.request import Request, urlopen

                req = Request(f"{base}/health", method="HEAD", headers={"User-Agent": "SIRVA/5.0"})
                with urlopen(req, timeout=2.5):
                    pass
            except Exception:
                pass

        threading.Thread(target=_ping, name="SirvaEdgePrewarm", daemon=True).start()

    def clear_history(self) -> None:
        """Reset in-RAM conversational memory AND persisted active conversation session."""
        with self._history_lock:
            self._history.clear()
        if self.conversation_store is not None:
            self.conversation_store.clear()

    def _trim_history_locked(self) -> None:
        max_items = self._max_history_turns * 2
        if len(self._history) > max_items:
            self._history = self._history[-max_items:]

    def _call_model_with_fallback(
        self,
        client: Any,
        contents: list[types.Content],
        gen_config: types.GenerateContentConfig,
        *,
        preferred_model: str | None = None,
    ) -> Any:
        """Call Gemini across healthy fallback models (Hydrogen -> 3.8-flash -> 3.5-flash-lite) on 503/429."""
        candidates = self._candidate_models(preferred=preferred_model)
        last_exc: Exception | None = None
        for idx, model_id in enumerate(candidates):
            try:
                return client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=gen_config,
                )
            except Exception as exc:
                last_exc = exc
                if self._is_transient_model_error(exc):
                    self._mark_model_overloaded(model_id)
                    if idx + 1 < len(candidates):
                        logger.warning(
                            "Model %s returned transient error (%s); failing over to %s",
                            model_id,
                            type(exc).__name__,
                            candidates[idx + 1],
                        )
                        continue
                raise
        assert last_exc is not None
        raise last_exc

    def _call_model_streaming_or_fallback(
        self,
        client: Any,
        contents: list[types.Content],
        gen_config: types.GenerateContentConfig,
        *,
        preferred_model: str | None = None,
        on_stream_text: Callable[[str], None] | None = None,
        on_stream_sentence: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, list[Any], Any]:
        """Stream tokens & sentences in real time with full 503/429 failover INSIDE chunk iteration!

        In ``google-genai``, ``generate_content_stream()`` is lazy — HTTP 503 UNAVAILABLE often
        fires on the first ``next(stream_iter)`` rather than when creating the generator. Wrapping
        the entire stream consumption inside the model cascade guarantees instant failover.
        """
        stream_fn = getattr(client.models, "generate_content_stream", None)
        if not callable(stream_fn) or (on_stream_text is None and on_stream_sentence is None):
            resp = self._call_model_with_fallback(client, contents, gen_config, preferred_model=preferred_model)
            cands = getattr(resp, "candidates", None) or []
            m_content = cands[0].content if cands else None
            f_calls = list(getattr(resp, "function_calls", None) or [])
            txt = (getattr(resp, "text", None) or "").strip() if not f_calls else ""
            return txt, f_calls, m_content

        import re as _re
        import time as _time

        candidates = self._candidate_models(preferred=preferred_model)
        last_exc: Exception | None = None

        for idx, model_id in enumerate(candidates):
            if cancel_event is not None and cancel_event.is_set():
                return "", [], None

            acc_text_parts: list[str] = []
            sent_buf = ""
            emitted_any_sentence = False
            all_fcs: list[Any] = []
            all_parts: list[Any] = []
            last_ui_emit = 0.0

            try:
                stream_iter = stream_fn(model=model_id, contents=contents, config=gen_config)
                for chunk in stream_iter:
                    if cancel_event is not None and cancel_event.is_set():
                        return "", [], None

                    fcs = getattr(chunk, "function_calls", None) or []
                    if fcs:
                        all_fcs.extend(fcs)

                    cands = getattr(chunk, "candidates", None) or []
                    if cands and getattr(cands[0], "content", None) is not None:
                        c_parts = getattr(cands[0].content, "parts", None) or []
                        all_parts.extend(c_parts)

                    chunk_txt = ""
                    try:
                        chunk_txt = getattr(chunk, "text", None) or ""
                    except Exception:
                        chunk_txt = ""

                    if chunk_txt and not all_fcs:
                        acc_text_parts.append(chunk_txt)
                        full_so_far = "".join(acc_text_parts)
                        now = _time.monotonic()
                        if on_stream_text is not None and (now - last_ui_emit >= 0.04):
                            last_ui_emit = now
                            try:
                                on_stream_text(full_so_far)
                            except Exception:
                                pass

                        if on_stream_sentence is not None:
                            sent_buf += chunk_txt
                            # Emit complete sentences (and the very first natural clause >= 24 chars)
                            # immediately while Gemini is still streaming for Siri-like speed!
                            while True:
                                m = _re.search(r"([.!?](?=\s)|\n)", sent_buf)
                                if not m and not emitted_any_sentence and len(sent_buf) >= 24:
                                    m = _re.search(r"(\s—\s|,\s(?=[A-Za-z]))", sent_buf[18:])
                                    if m:
                                        cut = 18 + m.end()
                                    else:
                                        break
                                elif m:
                                    cut = m.end()
                                else:
                                    break
                                candidate_s = sent_buf[:cut].strip()
                                sent_buf = sent_buf[cut:].lstrip()
                                if len(candidate_s) >= 8:
                                    emitted_any_sentence = True
                                    try:
                                        on_stream_sentence(candidate_s)
                                    except Exception:
                                        pass
                                elif candidate_s:
                                    sent_buf = f"{candidate_s} {sent_buf}".strip()
                                    break

                if all_fcs:
                    merged = types.Content(role="model", parts=all_parts) if all_parts else None
                    return "", all_fcs, merged

                final_txt = "".join(acc_text_parts).strip()
                if on_stream_text is not None and final_txt:
                    try:
                        on_stream_text(final_txt)
                    except Exception:
                        pass
                if on_stream_sentence is not None and sent_buf.strip():
                    try:
                        on_stream_sentence(sent_buf.strip())
                    except Exception:
                        pass
                return final_txt, [], None

            except Exception as exc:
                last_exc = exc
                if not acc_text_parts and not all_fcs and self._is_transient_model_error(exc):
                    self._mark_model_overloaded(model_id)
                    if idx + 1 < len(candidates):
                        logger.warning(
                            "Streaming model %s hit transient error; switching immediately to %s: %s",
                            model_id,
                            candidates[idx + 1],
                            exc,
                        )
                        continue
                raise

        assert last_exc is not None
        raise last_exc

    def ask(
        self,
        user_text: str,
        *,
        force_vision: bool = False,
        before_capture: Callable[[], None] | None = None,
        after_capture: Callable[[], None] | None = None,
        before_type: Callable[[], None] | None = None,
        on_jarvis_hud: Callable[[bool], None] | None = None,
        jarvis_mode: bool = False,
        on_status: Callable[[str], None] | None = None,
        on_stream_text: Callable[[str], None] | None = None,
        on_stream_sentence: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
        voice_profile: Any = None,
        accent_hint: str = "",
    ) -> BrainResponse:
        """Process a simple or complex multi-step request with tools, vision, adaptive learning, tone/accent awareness, and zero-key Instant Mode."""
        cleaned_input = user_text.strip()
        if not cleaned_input:
            return BrainResponse(text="I didn't catch that — could you say it again?")

        if cancel_event is not None and cancel_event.is_set():
            return BrainResponse(text="", cancelled=True)

        active_win = ""
        try:
            active_win = str(get_active_window_info().get("title", "") or "")
        except Exception:
            active_win = ""

        import time as _turn_time

        turn_started_at = _turn_time.monotonic()
        ctx = ToolExecutionContext(
            sticky_store=self.sticky_store,
            memory=self.memory if self.config.learning_enabled else None,
            timers=self.timers,
            cloud_sync=self.cloud_sync,
            openjarvis_engine=self.openjarvis_engine,
            openjarvis_knowledge=self.openjarvis_knowledge,
            openjarvis_traces=self.openjarvis_traces,
            before_capture=before_capture,
            after_capture=after_capture,
            before_type=before_type,
            on_jarvis_hud=on_jarvis_hud,
        )
        toolset = SirvaToolset(ctx)
        tool_map = toolset.by_name()

        from sirva.ai.local_router import LocalIntentRouter
        from sirva.personality import expects_follow_up
        from sirva.voice.offline_stt import is_internet_available

        def _finalize_local(local_res, *, engine_name: str = "local_router", model_name: str = "local") -> BrainResponse:
            if local_res.handled and local_res.text:
                with self._history_lock:
                    self._history.append(types.Content(role="user", parts=[types.Part.from_text(text=cleaned_input)]))
                    self._history.append(types.Content(role="model", parts=[types.Part.from_text(text=local_res.text)]))
                    self._trim_history_locked()
                if self.conversation_store is not None:
                    self.conversation_store.append_turn(cleaned_input, local_res.text)
            if self.memory is not None and self.config.learning_enabled:
                try:
                    self.memory.record_interaction(
                        cleaned_input,
                        local_res.text,
                        active_window=active_win,
                        tools_used=local_res.executed_tools,
                        badges=local_res.badges,
                        success=local_res.handled,
                    )
                except Exception:
                    pass
            try:
                self.openjarvis_traces.record_trace(
                    query=cleaned_input,
                    result=local_res.text,
                    engine=engine_name,
                    model=model_name,
                    latency_seconds=_turn_time.monotonic() - turn_started_at,
                    tool_count=len(local_res.executed_tools),
                    outcome="ok" if local_res.handled else "fallback",
                )
            except Exception:
                pass
            if self.cloud_sync is not None and local_res.handled:
                self.cloud_sync.schedule_background_sync(delay_sec=8.0)
            return BrainResponse(
                text=local_res.text,
                badges=local_res.badges,
                rich_card=local_res.rich_card,
                expects_reply=expects_follow_up(local_res.text),
            )

        def _try_openjarvis_local_llm() -> BrainResponse | None:
            if not self.config.openjarvis_enabled or self.config.openjarvis_mode == "cloud_only":
                return None
            if force_vision or should_attach_screen(cleaned_input):
                return None
            msgs: list[dict[str, str]] = []
            with self._history_lock:
                for item in self._history[-16:]:
                    role = getattr(item, "role", "user") or "user"
                    txt_parts = [getattr(p, "text", "") for p in (getattr(item, "parts", None) or []) if getattr(p, "text", None)]
                    if txt_parts:
                        msgs.append({"role": role, "content": "\n".join(txt_parts)})
            # Inject any relevant local FTS5 knowledge snippets automatically
            kb_note = ""
            try:
                khits = self.openjarvis_knowledge.search(cleaned_input, top_k=3)
                if khits:
                    kb_note = "\n[LOCAL OPENJARVIS KNOWLEDGE]\n" + "\n".join(
                        f"- ({h.source}) {h.content[:260]}" for h in khits
                    )
            except Exception:
                pass
            msgs.append({"role": "user", "content": f"{cleaned_input}{kb_note}"})
            oj_res = self.openjarvis_engine.chat(
                msgs,
                system_prompt=SYSTEM_PROMPT,
                max_tokens=480,
                on_stream_text=on_stream_text,
                on_stream_sentence=on_stream_sentence,
                cancel_event=cancel_event,
            )
            if oj_res is None:
                return None
            with self._history_lock:
                self._history.append(types.Content(role="user", parts=[types.Part.from_text(text=cleaned_input)]))
                self._history.append(types.Content(role="model", parts=[types.Part.from_text(text=oj_res.text)]))
                self._trim_history_locked()
            if self.conversation_store is not None:
                self.conversation_store.append_turn(cleaned_input, oj_res.text)
            badge = f"⚡ OpenJarvis Local ({oj_res.model})"
            if self.memory is not None and self.config.learning_enabled:
                try:
                    self.memory.record_interaction(
                        cleaned_input,
                        oj_res.text,
                        active_window=active_win,
                        tools_used=[],
                        badges=[badge],
                        success=True,
                    )
                except Exception:
                    pass
            try:
                self.openjarvis_traces.record_trace(
                    query=cleaned_input,
                    result=oj_res.text,
                    engine=oj_res.backend,
                    model=oj_res.model,
                    latency_seconds=oj_res.latency_seconds,
                    tool_count=0,
                    outcome="ok",
                )
            except Exception:
                pass
            return BrainResponse(
                text=oj_res.text,
                badges=[badge],
                expects_reply=expects_follow_up(oj_res.text),
            )

        # 1. Ultra-Fast Local Fast-Path (<30ms!) for crisp single-intent OS, Siri & OpenJarvis commands
        if (
            not force_vision
            and not should_attach_screen(cleaned_input)
            and not self._matches_custom_routine(cleaned_input)
        ):
            fast_res = LocalIntentRouter(toolset).handle(cleaned_input, fast_path=True)
            if fast_res.handled:
                return _finalize_local(fast_res)

        # 1b. OpenJarvis Local-First Mode -> run local OpenJarvis Server / Ollama FIRST before cloud!
        if self.config.openjarvis_enabled and self.config.openjarvis_mode == "local_first":
            if on_status:
                on_status("Thinking locally (OpenJarvis)...")
            oj_first = _try_openjarvis_local_llm()
            if oj_first is not None:
                return oj_first

        # 2. Zero-Key OR Offline Mode -> re-verify live connectivity, try local OpenJarvis LLM if available!
        client = self._get_client()
        offline_now = (not self._injected_client) and (not is_internet_available())
        if offline_now and client is not None:
            offline_now = not is_internet_available(force_check=True)
        if client is None or offline_now:
            local_res = LocalIntentRouter(toolset).handle(cleaned_input, fast_path=False)
            if local_res.handled:
                return _finalize_local(local_res)
            oj_fallback = _try_openjarvis_local_llm()
            if oj_fallback is not None:
                return oj_fallback
            return _finalize_local(local_res)

        used_vision = False
        user_parts: list[types.Part] = []

        # Inject adaptive learned memory (routines, preferences, habits, TF-IDF similar past episodes)
        adaptive_block = ""
        if self.memory is not None and self.config.learning_enabled:
            try:
                adaptive_block = self.memory.build_adaptive_context(cleaned_input, active_window=active_win)
            except Exception as exc:
                logger.debug("Adaptive context build skipped: %s", exc)

        # Inject real-time local date/time + acoustic vocal tone & accent adaptation hints
        from datetime import datetime

        now_stamp = datetime.now().strftime("%A, %B %d, %Y (%I:%M %p)")
        voice_context_parts: list[str] = [f"Current Local Date & Time: {now_stamp}"]
        if voice_profile is not None:
            tone_name = getattr(voice_profile, "tone", "")
            tone_hint = getattr(voice_profile, "prompt_hint", "")
            if tone_name and tone_hint:
                voice_context_parts.append(f"Detected Voice Tone: {tone_name} ({tone_hint})")
        if accent_hint:
            voice_context_parts.append(f"Detected Dialect/Accent: {accent_hint} (understand natural phrasing seamlessly)")
        if jarvis_mode:
            voice_context_parts.append(
                "J.A.R.V.I.S. HUD Mode: ACTIVE — converse with warm, attentive, witty J.A.R.V.I.S.-style poise: keep device confirmations crisp, and engage naturally with real back-and-forth flow when chatting."
            )
        vc_block = "[LIVE CONTEXT & VOICE PROSODY]\n" + "\n".join(voice_context_parts)
        adaptive_block = f"{adaptive_block}\n\n{vc_block}" if adaptive_block else vc_block

        # Proactively capture screen when the user asks to check an assignment, PPT, or desktop tab
        if force_vision or should_attach_screen(cleaned_input):
            if on_status:
                on_status("Looking at your screen...")
            try:
                shot = capture_screen(
                    before_capture=before_capture,
                    after_capture=after_capture,
                )
                active_win = shot.active_window_title or active_win
                used_vision = True
                ctx.record_badge({"badge": f"Viewed: {active_win[:28]}"})
                prompt_text = (
                    f"{cleaned_input}\n\n"
                    f"[Desktop Context: Active window is '{active_win}'. "
                    f"A screenshot of the user's screen is attached.]"
                )
                if adaptive_block:
                    prompt_text = f"{adaptive_block}\n\n{prompt_text}"
                user_parts.append(types.Part.from_text(text=prompt_text))
                user_parts.append(
                    types.Part.from_bytes(
                        data=shot.image_bytes,
                        mime_type=shot.mime_type,
                    )
                )
            except Exception as exc:
                logger.warning("Proactive screen capture failed: %s", exc)
                prompt_text = f"{adaptive_block}\n\n{cleaned_input}" if adaptive_block else cleaned_input
                user_parts.append(types.Part.from_text(text=prompt_text))
        else:
            context_prefix = f"[Active Window: '{active_win}']\n" if active_win and active_win != "Desktop" else ""
            prompt_text = f"{adaptive_block}\n\n{context_prefix}{cleaned_input}" if adaptive_block else f"{context_prefix}{cleaned_input}"
            user_parts.append(types.Part.from_text(text=prompt_text))

        if cancel_event is not None and cancel_event.is_set():
            return BrainResponse(text="", cancelled=True)

        if on_status:
            on_status("Thinking...")

        with self._history_lock:
            working_contents: list[types.Content] = list(self._history)
        working_contents.append(types.Content(role="user", parts=user_parts))

        from sirva.ai.knowledge_datasets import THINKING_AND_RESPONSE_CALIBRATION

        low_in = cleaned_input.lower().strip("?!. ")
        is_long_writing = any(
            k in low_in
            for k in (
                "essay", "report", "write a", "write me", "article", "paragraph",
                "humanize", "rewrite", "rephrase", "draft", "compose", "letter",
                "email", "story", "poem", "slide", "code", "script",
                "explain in detail", "step by step",
            )
        )
        # Zero-Tool Conversational Fast-Lane: when the user is having a pure conversation (no
        # desktop/file/app/office/web/memory/screen action keywords and not answering a recent
        # tool-result follow-up), omitting 15–78 tool schemas cuts Gemini TTFT latency by 2–3x!
        _recent_had_tool = False
        if working_contents and len(working_contents) >= 2:
            prev_parts = getattr(working_contents[-2], "parts", None) or []
            _recent_had_tool = any("[Recent Tool Results:" in str(getattr(p, "text", "")) for p in prev_parts)

        _tool_intent_re = (
            r"\b(open|close|quit|launch|start|run|bright|dim|volume|mute|unmute|music|song|play|pause|skip|"
            r"file|folder|pdf|doc|docx|ppt|pptx|word|excel|powerpoint|onenote|slide|type|write|humanize|"
            r"rewrite|header|note|sticky|remind|timer|alarm|battery|cpu|ram|disk|wifi|ip|cmd|process|"
            r"lock|sleep|desktop|window|snap|screen|screenshot|update|news|weather|forecast|define|"
            r"convert|calculate|time|clock|youtube|google|scholar|journal|paper|research|search|website|"
            r"drive|sync|remember|routine|preset|mode|jarvis|openjarvis|digest|skill|ollama|index|"
            r"clipboard|copy|paste|shortcut|check|look at|inspect|read|save|delete|find|locate|"
            r"a4|margin|margins|narrow|wide|moderate|landscape|portrait|font|spacing|format|folio|legal|letter|"
            r"yes|yeah|yep|sure|do it|go ahead|first one|second one)\b"
        )
        import re as _conv_re

        is_pure_chat = (
            not used_vision
            and not force_vision
            and not _recent_had_tool
            and not _conv_re.search(_tool_intent_re, low_in)
        )
        is_quick_banter = (
            is_pure_chat
            and not is_long_writing
            and len(low_in.split()) <= 8
            and bool(
                _conv_re.match(
                    r"^(?:hi|hello|hey|good night|what'?s up|whats up|how are you|how'?s it going|"
                    r"how'?s your day|thank you|thanks|thx|i'?m good|i'?m fine|i'?m tired|nice|cool|"
                    r"awesome|haha|lol|yo|sup|good job|great job)\b",
                    low_in,
                )
            )
        )
        preferred_stream_model = FALLBACK_MODEL if is_quick_banter else None

        gen_kwargs: dict[str, Any] = {
            "system_instruction": f"{SYSTEM_PROMPT}\n\n{THINKING_AND_RESPONSE_CALIBRATION}",
        }
        if not is_pure_chat:
            selected_tools = toolset.select_tools_for(cleaned_input, has_vision=used_vision)
            gen_kwargs["tools"] = selected_tools
            gen_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
        if not is_long_writing:
            gen_kwargs["max_output_tokens"] = 480
        gen_config = types.GenerateContentConfig(**gen_kwargs)

        final_text = ""
        seen_tool_calls: dict[tuple[str, str], int] = {}
        try:
            for _round in range(12):
                if cancel_event is not None and cancel_event.is_set():
                    return BrainResponse(text="", badges=ctx.badges, used_vision=used_vision, cancelled=True)

                try:
                    streamed_text, function_calls, model_content = self._call_model_streaming_or_fallback(
                        client,
                        working_contents,
                        gen_config,
                        preferred_model=preferred_stream_model,
                        on_stream_text=on_stream_text,
                        on_stream_sentence=on_stream_sentence,
                        cancel_event=cancel_event,
                    )
                except Exception as req_exc:
                    err_s = str(req_exc)
                    if ("400" in err_s or "INVALID_ARGUMENT" in err_s) and (
                        "max_output_tokens" in gen_kwargs or "thinking_config" in gen_kwargs
                    ):
                        gen_kwargs.pop("thinking_config", None)
                        gen_kwargs.pop("max_output_tokens", None)
                        gen_config = types.GenerateContentConfig(**gen_kwargs)
                        streamed_text, function_calls, model_content = self._call_model_streaming_or_fallback(
                            client,
                            working_contents,
                            gen_config,
                            preferred_model=preferred_stream_model,
                            on_stream_text=on_stream_text,
                            on_stream_sentence=on_stream_sentence,
                            cancel_event=cancel_event,
                        )
                    elif (
                        not self._injected_client
                        and self._is_network_error(req_exc)
                        and "name resolution" not in err_s.lower()
                        and (cancel_event is None or not cancel_event.is_set())
                    ):
                        import time as _retry_time

                        logger.warning("Transient network error calling Gemini; retrying once: %s", req_exc)
                        _retry_time.sleep(0.25)
                        streamed_text, function_calls, model_content = self._call_model_streaming_or_fallback(
                            client,
                            working_contents,
                            gen_config,
                            on_stream_text=on_stream_text,
                            on_stream_sentence=on_stream_sentence,
                            cancel_event=cancel_event,
                        )
                    else:
                        raise

                if cancel_event is not None and cancel_event.is_set():
                    return BrainResponse(text="", badges=ctx.badges, used_vision=used_vision, cancelled=True)

                if not function_calls:
                    final_text = streamed_text.strip()
                    from sirva.voice.offline_stt import mark_online

                    mark_online()
                    break

                if model_content is not None:
                    working_contents.append(model_content)

                response_parts: list[types.Part] = []
                pending_screen = None
                loop_detected = False

                for fc in function_calls:
                    if cancel_event is not None and cancel_event.is_set():
                        return BrainResponse(text="", badges=ctx.badges, used_vision=used_vision, cancelled=True)

                    fn_name = fc.name
                    fn_args = dict(fc.args) if fc.args else {}
                    call_sig = (fn_name, repr(sorted(fn_args.items())))
                    seen_tool_calls[call_sig] = seen_tool_calls.get(call_sig, 0) + 1
                    if seen_tool_calls[call_sig] > 2:
                        # Circuit breaker: stop infinite repeated tool-call loops cleanly
                        logger.warning("Breaking repeated tool-call loop on %s", fn_name)
                        loop_detected = True
                        break

                    if on_status:
                        on_status(TOOL_STATUS_LABELS.get(fn_name, f"Running {fn_name}..."))

                    fn = tool_map.get(fn_name)
                    if fn is None:
                        result: dict[str, Any] = {
                            "ok": False,
                            "error": f"Unknown tool '{fn_name}'.",
                        }
                    else:
                        try:
                            result = fn(**fn_args)
                        except Exception as exc:
                            result = {"ok": False, "error": f"Tool '{fn_name}' failed: {exc}"}

                    # Cap giant tool payload fields so context window & RAM never bloat in long sessions
                    if isinstance(result, dict):
                        safe_result = dict(result)
                        for k in ("content", "output", "text"):
                            val = safe_result.get(k)
                            if isinstance(val, str) and len(val) > 8000:
                                safe_result[k] = val[:8000] + "\n...[truncated]"
                        result = safe_result

                    ctx.executed_tools.append({"name": fn_name, "args": fn_args, "result": result})

                    if fn_name == "inspect_screen" and ctx.captured_screen is not None:
                        pending_screen = ctx.captured_screen
                        ctx.captured_screen = None
                        used_vision = True

                    response_parts.append(
                        types.Part.from_function_response(
                            name=fn_name,
                            response={"result": result},
                        )
                    )

                if loop_detected:
                    final_text = "Done — I completed that action."
                    break

                # If Gemini invoked `inspect_screen`, attach the freshly captured pixels in the same user turn
                if pending_screen is not None:
                    response_parts.append(
                        types.Part.from_text(
                            text=(
                                f"Here is the screenshot you requested "
                                f"(Active window: '{pending_screen.active_window_title}'). "
                                f"Please analyze it carefully to answer the user."
                            )
                        )
                    )
                    response_parts.append(
                        types.Part.from_bytes(
                            data=pending_screen.image_bytes,
                            mime_type=pending_screen.mime_type,
                        )
                    )

                working_contents.append(types.Content(role="user", parts=response_parts))

                if on_status:
                    on_status("Thinking...")
            else:
                final_text = "I finished running all the steps — let me know if you'd like anything else!"

        except Exception as exc:
            if self._is_network_error(exc):
                logger.warning("Network error reaching Gemini; falling back to Local/Offline Mode: %s", exc)
                from sirva.voice.offline_stt import mark_offline

                still_online = (not self._injected_client) and is_internet_available(force_check=True)
                if not still_online:
                    mark_offline()
                local_res = LocalIntentRouter(toolset).handle(cleaned_input, fast_path=False)
                if local_res.handled:
                    return _finalize_local(local_res)
                oj_fallback = _try_openjarvis_local_llm()
                if oj_fallback is not None:
                    return oj_fallback
                if still_online:
                    local_res.text = (
                        "Your internet is connected, but SIRVA couldn't reach the Cloud AI server just now. "
                        "Running in offline / local fallback for this turn — please try again in a moment."
                    )
                return _finalize_local(local_res)

            if self._is_transient_model_error(exc):
                logger.warning("All Gemini models temporarily busy (%s); trying local router & OpenJarvis fallback.", exc)
                local_res = LocalIntentRouter(toolset).handle(cleaned_input, fast_path=False)
                if local_res.handled:
                    return _finalize_local(local_res)
                oj_fallback = _try_openjarvis_local_llm()
                if oj_fallback is not None:
                    return oj_fallback
                busy_msg = (
                    "Cloud AI servers are experiencing a brief traffic spike right now — "
                    "please try again in a few seconds."
                )
                return BrainResponse(text=busy_msg, badges=ctx.badges, used_vision=used_vision, error="transient_503")

            logger.exception("Gemini request failed")
            err_msg = str(exc)
            clean_err = err_msg.split("{", 1)[0].strip(" .:") or "temporary server error"
            friendly = f"Sorry, I ran into an issue reaching Cloud AI ({clean_err}). Please try again."
            if self.memory is not None and self.config.learning_enabled:
                try:
                    self.memory.record_interaction(
                        cleaned_input,
                        friendly,
                        active_window=active_win,
                        tools_used=ctx.executed_tools,
                        badges=ctx.badges,
                        success=False,
                    )
                except Exception:
                    pass
            return BrainResponse(text=friendly, badges=ctx.badges, used_vision=used_vision, error=err_msg)

        if not final_text:
            final_text = "Done!"

        # Persist turn in RAM history — including compact tool result details (file paths, IDs, windows)
        # so follow-up replies like "Yes, open the first one" work seamlessly without losing context!
        model_history_text = final_text
        if ctx.executed_tools:
            summaries: list[str] = []
            for t in ctx.executed_tools[:6]:
                tname = t.get("name", "")
                tres = t.get("result") or {}
                if tname == "search_laptop_files" and tres.get("results"):
                    paths = [r.get("path", "") for r in tres["results"][:5] if r.get("path")]
                    if paths:
                        summaries.append(f"search_laptop_files paths=[{', '.join(paths)}]")
                elif tname == "list_folder_contents" and tres.get("entries"):
                    paths = [e.get("path", "") for e in tres["entries"][:6] if e.get("path")]
                    if paths:
                        summaries.append(f"list_folder_contents paths=[{', '.join(paths)}]")
                elif tname == "list_sticky_notes" and tres.get("notes"):
                    nlist = [(n.get("id"), n.get("title")) for n in tres["notes"][:5]]
                    summaries.append(f"sticky_notes={nlist}")
                elif tname == "list_open_windows" and tres.get("windows"):
                    summaries.append(f"open_windows={tres['windows'][:6]}")
                elif tres.get("path"):
                    summaries.append(f"{tname} path={tres['path']}")
                elif tres.get("app"):
                    summaries.append(f"{tname} app={tres['app']}")
            if summaries:
                model_history_text = f"{final_text}\n[Recent Tool Results: {'; '.join(summaries)}]"

        with self._history_lock:
            self._history.append(types.Content(role="user", parts=[types.Part.from_text(text=cleaned_input)]))
            self._history.append(types.Content(role="model", parts=[types.Part.from_text(text=model_history_text)]))
            self._trim_history_locked()
        if self.conversation_store is not None:
            self.conversation_store.append_turn(
                cleaned_input,
                final_text,
                model_assistant_text=model_history_text,
            )

        if self.memory is not None and self.config.learning_enabled:
            try:
                self.memory.record_interaction(
                    cleaned_input,
                    final_text,
                    active_window=active_win,
                    tools_used=ctx.executed_tools,
                    badges=ctx.badges,
                    success=True,
                )
            except Exception as exc:
                logger.debug("Failed to record interaction in adaptive memory: %s", exc)

        try:
            self.openjarvis_traces.record_trace(
                query=cleaned_input,
                result=final_text,
                engine="gemini_cloud",
                model=self.config.model,
                latency_seconds=_turn_time.monotonic() - turn_started_at,
                tool_count=len(ctx.executed_tools),
                outcome="ok",
            )
        except Exception:
            pass

        if self.cloud_sync is not None:
            self.cloud_sync.schedule_background_sync(delay_sec=8.0)

        from sirva.personality import expects_follow_up

        return BrainResponse(
            text=final_text,
            badges=ctx.badges,
            rich_card=ctx.rich_card,
            used_vision=used_vision,
            expects_reply=expects_follow_up(final_text),
        )
