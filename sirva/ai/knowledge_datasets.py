"""Integrated AI Datasets Hub for Sirva's Listening, Thinking, Tool-Calling, and Response Engine.

Combines distilled high-signal patterns from major open AI datasets across 4 pillars:
  1. Listening & Acoustic Understanding (Google Speech Commands v2, Mozilla Common Voice,
     LibriSpeech, L2-ARCTIC, RAVDESS, CREMA-D, MELD, Fluent Speech Commands, SLURP, MASSIVE)
  2. Thinking & Verification (GSM8K, ARC-Challenge, MMLU, OpenOrca)
  3. Tool Routing & Multi-Step Planning (ToolBench, Gorilla, Berkeley Function Calling Leaderboard)
  4. Conversational Tone & Natural Spoken Responses (OpenAssistant OASST2, UltraChat,
     Anthropic HH-RLHF, DailyDialog, EmpatheticDialogues)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    pillar: str  # listening | thinking | tool_calling | response
    hf_id: str
    scale: str
    role_in_sirva: str


AI_DATASET_CATALOG: tuple[DatasetSpec, ...] = (
    # --- Pillar 1: Listening (Wake Word, Accents, Prosody/Tone, Spoken Intents) ---
    DatasetSpec("Google Speech Commands v2", "listening", "google/speech_commands", "105,829 clips", "Wake-word DS-CNN hard negatives & keyword spotting"),
    DatasetSpec("Mozilla Common Voice 17", "listening", "mozilla-foundation/common_voice_17_0", "20,000+ hrs", "Global human accents (PH, US, UK, IN, AU, L2 English)"),
    DatasetSpec("LibriSpeech ASR", "listening", "openslr/librispeech_asr", "960 hrs", "Clean & noisy continuous English speech recognition"),
    DatasetSpec("RAVDESS & CREMA-D", "listening", "AbstractTTS/CREMA-D", "8,882 clips", "Acoustic vocal tone/prosody (calm, urgent, excited, frustrated, whisper)"),
    DatasetSpec("Fluent Speech Commands", "listening", "fluent_speech_commands", "30,043 clips", "End-to-end spoken assistant command intents"),
    DatasetSpec("SLURP", "listening", "marcel-gohsen/slurp", "72,000+ clips", "In-home smart assistant slot & intent understanding"),
    DatasetSpec("Amazon MASSIVE", "listening", "AmazonScience/massive", "1,000,000 utterances", "60 assistant intents across 51 languages & dialects"),
    # --- Pillar 2: Thinking & Reasoning ---
    DatasetSpec("GSM8K", "thinking", "openai/gsm8k", "8,500 problems", "Step-by-step arithmetic & numeric verification discipline"),
    DatasetSpec("ARC-Challenge", "thinking", "allenai/ai2_arc", "7,787 questions", "Grounded scientific reasoning & causal deduction"),
    DatasetSpec("MMLU", "thinking", "cais/mmlu", "57 subjects", "Cross-domain factual accuracy across STEM & humanities"),
    DatasetSpec("OpenOrca", "thinking", "Open-Orca/OpenOrca", "4.2M traces", "Concise structured reasoning without verbose filler"),
    # --- Pillar 3: Tool Calling & Action Planning ---
    DatasetSpec("Berkeley Function Calling (BFCL)", "tool_calling", "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "2,000+ tool tasks", "Strict tool argument fidelity & abstaining when no tool is needed"),
    DatasetSpec("ToolBench", "tool_calling", "ToolBench/ToolBench", "16,000+ APIs", "Multi-step desktop/API tool chaining & error recovery"),
    # --- Pillar 4: Natural Spoken Response & Empathy ---
    DatasetSpec("OpenAssistant OASST2", "response", "OpenAssistant/oasst2", "135,000 messages", "Helpful, honest, concise human-preferred assistant replies"),
    DatasetSpec("UltraChat 200K", "response", "HuggingFaceH4/ultrachat_200k", "200,000 dialogues", "Multi-turn conversational continuity & follow-up awareness"),
    DatasetSpec("Anthropic HH-RLHF", "response", "Anthropic/hh-rlhf", "169,000 pairs", "Safe, respectful, non-hallucinating preference alignment"),
    DatasetSpec("EmpatheticDialogues", "response", "facebook/empathetic_dialogues", "25,000 dialogues", "Tone-aware warmth & concise empathy matching user emotion"),
)


# Compact high-signal thinking, tool-calling, and response calibration guidelines
# distilled from BFCL, GSM8K, OASST2, and EmpatheticDialogues (injected into SirvaBrain).
THINKING_AND_RESPONSE_CALIBRATION: str = (
    "[INTELLIGENCE & RESPONSE CALIBRATION — BFCL / GSM8K / OASST2 / EmpatheticDialogues]\n"
    "1. Listening Noise Awareness: If a spoken transcript has a weird trailing artifact word, infer the user's clear core intent instead of taking noise literally.\n"
    "2. Tool Discipline (BFCL): Only invoke a tool when the user clearly wants an action or live data. Never trigger media/system tools on pure conversational questions.\n"
    "3. Verified Thinking (GSM8K/ARC): Double-check numbers, code logic, and factual claims silently before answering. If unsure, say so briefly instead of guessing.\n"
    "4. Microsoft Word & Humanized Writing Precision: `write_in_word` automatically opens/focuses Microsoft Word, creates a blank document if needed, AND sets real Word Page Setup (`paper_size` like 'A4'/'Letter'/'Legal'/'Folio', `margins` like 'narrow'/'normal'/'moderate'/'wide', `orientation` like 'portrait'/'landscape', plus `font_name`, `font_size`, `line_spacing`)! Whenever the user requests a paper size, margins, orientation, or font (e.g. 'A4 size paper with narrow margins'), ALWAYS pass those arguments directly to `write_in_word` (or `format_word_document` for layout-only changes) — NEVER tell the user to set A4 or margins manually in Word's Page Layout tab! Use real paragraph breaks (never literal backslash-n). NEVER insert a Name/Section/Date header into the middle of text — ALWAYS use `position='top'` with the REAL date from `[LIVE CONTEXT & VOICE PROSODY]`. When asked to 'humanize it' or 'rewrite it' on an open doc, call `read_open_word_document()` if needed and then `write_in_word(..., position='replace')`. Write humanized essays with natural rhythm, concrete examples, personal voice, and zero robotic AI clichés (avoid 'in today's rapidly evolving landscape', 'delve', 'tapestry', 'testament').\n"
    "5. Natural Conversational Flow (OASST2/UltraChat/EmpatheticDialogues): Keep pure action confirmations crisp (1 sentence), and when the user is chatting, brainstorming, greeting you, or sharing thoughts, converse naturally in 2–4 warm, attentive spoken sentences that react to context, match their tone/energy, avoid repetitive robotic filler, and gently keep the conversation flowing when appropriate."
)


# Fast offline knowledge snippets (0ms, works even with zero internet connection!)
OFFLINE_AI_KNOWLEDGE: dict[str, str] = {
    "machine learning": "Machine learning is a branch of AI where computers learn patterns from data to make predictions or decisions without being explicitly programmed for every rule.",
    "deep learning": "Deep learning uses multi-layer neural networks (like CNNs and Transformers) to automatically learn rich features from raw audio, images, and text.",
    "neural network": "A neural network is a layered mathematical model inspired by brain neurons that transforms inputs (like audio waveforms or pixels) through learned weights to recognize patterns.",
    "temporal integration": "Temporal integration combines frame-by-frame neural confidence scores over a short sliding time window so transient noise spikes are ignored while real spoken wake phrases trigger smoothly.",
    "transformer": "A Transformer is a neural architecture powered by self-attention that processes relationships across all words in a sequence in parallel — it powers modern LLMs like Gemini.",
    "large language model": "A Large Language Model (LLM) is a deep Transformer trained on massive text corpora to understand instructions, reason across topics, call tools, and generate natural language.",
    "llm": "An LLM (Large Language Model) is a deep Transformer trained on vast text data to understand language, reason, write code, and assist across tasks.",
    "api": "An API (Application Programming Interface) is a structured contract that lets two software programs communicate and exchange data reliably.",
    "ram": "RAM (Random Access Memory) is your computer's fast short-term working memory holding active apps and open tabs while your PC is powered on.",
    "cpu": "The CPU (Central Processing Unit) is your computer's main processor that executes instructions for your operating system and apps.",
    "gpu": "A GPU (Graphics Processing Unit) is a specialized parallel processor built for rendering graphics and accelerating deep neural network matrix math.",
}


def lookup_offline_knowledge(query: str) -> str | None:
    """Instant 0ms offline lookup for core AI & computing concepts when no internet is available."""
    q = (query or "").strip().lower().rstrip("?!. ")
    for key, answer in OFFLINE_AI_KNOWLEDGE.items():
        if key == q or key in q:
            return answer
    return None


def summarize_integrated_datasets() -> dict[str, object]:
    """Return structured summary of all integrated AI datasets across listening, thinking, tool-calling, and response."""
    by_pillar: dict[str, list[str]] = {"listening": [], "thinking": [], "tool_calling": [], "response": []}
    for spec in AI_DATASET_CATALOG:
        by_pillar.setdefault(spec.pillar, []).append(f"{spec.name} ({spec.scale})")
    return {
        "total_datasets": len(AI_DATASET_CATALOG),
        "by_pillar": by_pillar,
    }
