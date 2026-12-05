"""Tests for Gemini-Live-style streaming tokens + sentence-by-sentence pipelined TTS,
Piper offline neural TTS detection, faster-whisper optional tier, and live overlay bubble.
"""

import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from tuffy.ai.brain import TuffyBrain
from tuffy.config import TuffyConfig
from tuffy.tools.sticky_notes_store import StickyNoteStore
from tuffy.ui.overlay import TuffyOverlay
from tuffy.voice.offline_stt import OfflineWhisperEngine
from tuffy.voice.tts import SpeechEngine, split_into_sentences


def test_split_into_sentences_preserves_abbreviations_and_splits_cleanly():
    text = "Dr. Smith checked the 3.5 GB file. Everything looks great! Want me to open it?"
    parts = split_into_sentences(text)
    assert len(parts) == 3
    assert parts[0].startswith("Dr. Smith")
    assert parts[1] == "Everything looks great!"
    assert parts[2] == "Want me to open it?"


def test_streaming_speech_session_pipelines_sentences_in_order(monkeypatch):
    played: list[str] = []
    engine = SpeechEngine(enabled=True)
    monkeypatch.setattr(engine, "_synthesize_to_file", lambda text: ("file", f"fake://{text}", False))
    monkeypatch.setattr(engine, "_play_audio_file", lambda path: played.append(path))

    sess = engine.start_streaming_session()
    sess.push_sentence("First sentence ready immediately.")
    sess.push_sentence("Second sentence synthesized in parallel.")
    sess.finish_and_wait(timeout=5.0)

    assert sess.spoken_any is True
    assert played == [
        "fake://First sentence ready immediately.",
        "fake://Second sentence synthesized in parallel.",
    ]


def test_brain_streams_tokens_and_sentences_in_real_time(tmp_path: Path):
    """TuffyBrain streams chunks live via generate_content_stream and emits complete sentences early."""
    streamed_updates: list[str] = []
    streamed_sentences: list[str] = []

    class StreamingModels:
        def generate_content_stream(self, model, contents, config):
            yield SimpleNamespace(text="Streaming is super fast. ", function_calls=[], candidates=[])
            yield SimpleNamespace(text="You hear the first sentence right away! ", function_calls=[], candidates=[])
            yield SimpleNamespace(text="No more waiting.", function_calls=[], candidates=[])

    store = StickyNoteStore(storage_path=tmp_path / "stream_notes.json")
    brain = TuffyBrain(TuffyConfig(gemini_api_key="test-key"), store, client=SimpleNamespace(models=StreamingModels()))

    reply = brain.ask(
        "tell me how streaming works",
        on_stream_text=streamed_updates.append,
        on_stream_sentence=streamed_sentences.append,
    )
    assert "Streaming is super fast." in reply.text
    assert len(streamed_updates) >= 1
    assert len(streamed_sentences) == 3
    assert streamed_sentences[0] == "Streaming is super fast."
    assert streamed_sentences[2] == "No more waiting."


def test_overlay_live_streaming_bubble_updates_without_duplicates():
    app = QApplication.instance() or QApplication([])
    overlay = TuffyOverlay(auto_hide_seconds=0)
    overlay.append_user_message("explain quantum computing")
    overlay.update_streaming_assistant_message("Quantum computing uses")
    overlay.update_streaming_assistant_message("Quantum computing uses qubits.")
    overlay.append_assistant_message("Quantum computing uses qubits.")
    app.processEvents()

    tuffy_msgs = [m for role, m in overlay._messages if role == "tuffy"]
    assert len(tuffy_msgs) == 1
    assert tuffy_msgs[0] == "Quantum computing uses qubits."


def test_offline_whisper_engine_initializes_safely():
    eng = OfflineWhisperEngine()
    assert isinstance(eng.is_available, bool)
    if not eng.is_available:
        assert eng.transcribe_pcm(b"\x00\x01" * 100) == ""
