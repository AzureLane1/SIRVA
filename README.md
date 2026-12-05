# Sirva — Siri-like Desktop AI Assistant for Windows

*Created by **Vivencio Michael Araneta***

**Sirva** is a floating, voice-activated desktop AI assistant for **Windows 10 / 11** powered by **Google Gemini 4 Hydrogen** and **PyQt6**. Instead of a static orb, Sirva pops up as a translucent glassmorphic **live sound recording wave** whenever you call out **"Sirva"** (or press `Ctrl+Space`).

## Features

- **Wake Word & Conversational Personality** — Call out *"Sirva"* (or *"Hey Sirva"*) and Sirva pops up and replies naturally (*"Yes, what can I do for you today?"*, *"Uh huh?"*, *"Yes?"*, *"I'm here! What's up?"*) using Microsoft Edge Neural TTS (with offline Windows SAPI5 fallback). You can also chain commands in one breath: *"Sirva, set brightness to 60%"*.
- **Floating Animated Sound-Wave Overlay** — Always-on-top translucent dark glassmorphic pill with a 60 FPS animated sound recording wave that reacts live to your microphone volume, thinking state, screen vision scan, and Sirva's voice. Includes quick text input for quiet spaces.
- **Screen Vision & Live Desktop Commentary** — Working on an assignment in Chrome or designing a PowerPoint deck? Ask *"Sirva, is this correct?"* or *"Sirva, how is this design?"* — Sirva briefly hides its overlay, inspects your active screen & window, and gives clear, constructive feedback on accuracy, math/code errors, or slide design & visual hierarchy.
- **Floating Desktop Sticky Notes** — Say *"Sirva, place a sticky note for what I need to do tomorrow: finish biology lab, email professor, and pack charger"* to spawn draggable, editable, color-customizable pastel sticky notes right on your desktop that persist across restarts.
- **Full Laptop File Access** — Search across your laptop (`Desktop`, `Documents`, `Downloads`, `OneDrive`, or any drive), list folders, open files directly, and read text, code, **PDF**, **Word (`.docx`)**, and **PowerPoint (`.pptx`)** documents.
- **Open Apps & Websites** — Indexes your Windows Start Menu and popular app aliases (*PowerPoint / PPT, Word, Excel, Chrome, Edge, VS Code, Spotify, Discord, Calculator, Settings, File Explorer*, etc.).
- **System Controls** — Adjust screen brightness (*"turn brightness to high"*, *"low"*, *"25%"*, *"change brightness from 25% to 60%"*, *"turn it up 15%"*), control system volume/mute, and check battery or time.

---

## Quick Start (Windows 10 / 11)

### 1. Get a Free Gemini API Key
1. Visit [Google AI Studio](https://aistudio.google.com/apikey) and click **Create API key**.
2. Copy the key (`AIza...`).

### 2. Install & Run (One Click)
1. Ensure **Python 3.10+** is installed (check **"Add Python to PATH"** during installation).
2. Double-click **`run_sirva.bat`** — it automatically creates `.venv`, installs dependencies, and launches Sirva!
3. Click the **gear icon (`⚙`)** on Sirva's floating pop-up (or right-click the Sirva icon in your Windows System Tray → **Settings...**) and paste your Gemini API key.

### Manual Setup (PowerShell / Terminal)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Edit .env and add GEMINI_API_KEY=your_key
python -m sirva
```

> **Note on Microphone / PyAudio (Windows):** `pip install PyAudio` installs prebuilt wheels automatically on Python 3.10–3.12 on Windows. If you ever run into a mic issue, you can still summon Sirva with `Ctrl+Space` and type directly in the floating overlay.

---

## Example Voice Commands

| Category | Say to Sirva... |
|---|---|
| **Wake Up** | *"Sirva"* / *"Hey Sirva"* → *"Yes, what can I do for you today?"*, *"Uh huh?"*, *"Yes?"* |
| **Brightness** | *"Turn brightness to high"* / *"Set brightness to low"* / *"Change brightness from 25% to 60%"* |
| **Volume** | *"Set volume to 40%"* / *"Mute my laptop"* |
| **Open Apps** | *"Open PowerPoint"* / *"Open Spotify"* / *"Open VS Code"* / *"Open Calculator"* |
| **Sticky Notes** | *"Place a sticky note and put the things needed to do for tomorrow: submit essay and review slides"* |
| **Assignment Check** | *"Sirva, is this correct?"* / *"Check my assignment on this tab"* |
| **PPT Design Review** | *"Sirva, how is this design?"* / *"Review my PowerPoint slide layout"* |
| **Files on Laptop** | *"Find my physics assignment PDF"* / *"Read my notes.docx on Desktop"* / *"Open my thesis folder"* |

---

## Project Architecture

```text
sirva/
├── __main__.py              # Application entry point (`python -m sirva`)
├── config.py                # Persistent config (~/.sirva/config.json) + .env loader
├── personality.py           # Wake phrase matcher, Siri-like responses, vision intent detector
├── controller.py            # Main Qt controller wiring voice, hotkey, AI brain, UI & sticky notes
├── ai/
│   └── brain.py             # Gemini 4 Hydrogen multimodal agent with function calling & memory
├── tools/
│   ├── registry.py          # Unified Gemini tool declarations & execution dispatcher
│   ├── brightness.py        # Windows WMI / DDC-CI screen brightness control
│   ├── volume.py            # Windows Core Audio volume & mute control
│   ├── apps.py              # Windows Start Menu indexer + fuzzy app & URL launcher
│   ├── files.py             # Laptop-wide file search, listing, opening & PDF/DOCX/PPTX reader
│   ├── vision.py            # Active window detection + mss/Pillow screen capture
│   ├── sticky_notes_store.py# Persistent JSON store for desktop sticky notes
│   └── system_info.py       # Time/date, battery status, save screenshot
├── voice/
│   ├── stt.py               # Continuous 'Sirva' wake-word listener & command speech-to-text
│   ├── tts.py               # Edge neural TTS with offline pyttsx3 SAPI5 fallback
│   └── audio_monitor.py     # Real-time microphone RMS meter driving the sound wave
└── ui/
    ├── waveform.py          # 60 FPS QPainter Siri-inspired animated sound recording wave
    ├── overlay.py           # Floating translucent glassmorphic pop-up overlay
    ├── sticky_note.py       # Floating draggable/editable desktop sticky note windows
    ├── settings_dialog.py   # Settings UI (API key, model, voice, wake word, hotkey)
    ├── tray.py              # System tray icon & menu
    └── theme.py             # Glassmorphic dark theme & pastel sticky note palettes
```

## Running Tests

```bash
pytest -v
```

---

## Android App (`Sirva-Android.apk`)

Sirva is also available as a full native Kotlin Android app (`android/`) published alongside `Sirva.exe` on [GitHub Releases](https://github.com/AzureLane1/SIRVA/releases/tag/latest):

- **Same Everything Integrated**: Zero-API-key Gemini 4 Hydrogen cloud backend, 100% offline Local Instant Mode, native Siri-style in-app News/Weather/Knowledge/Calculator/Converter/World Clock cards, 1-Click Quick-Action Chips, Smart Mode Presets (ON & OFF), Android device controls (brightness, volume/mute, flashlight, media playback, open any installed app, battery health & temperature, RAM/storage/Wi-Fi monitor, timers & alarms, sticky notes), and **Two-Way Google Drive Sync** (`SirvaData/sirva_cloud_sync.json`) shared directly with Windows `Sirva.exe`!
- **Install**: Download `Sirva-Android.apk` on your Android phone and open it to install.

---

## Deep Neural `"Hey Sirva"` Wake Word & Human Voice Datasets

- **DS-CNN + Temporal Integration** (`sirva/voice/neural_wake.py` & `android/.../NeuralWakeWordDetector.kt`): Streams 16 kHz raw PCM waveform samples through a 40-band Log-Mel filterbank and 4-layer Depthwise-Separable CNN, integrating frame probabilities over time via an exponentially weighted sliding-window `TemporalIntegrator` with refractory cooldown.
- **Acoustic Tone & Multi-Accent Support** (`sirva/voice/prosody.py`, `sirva/voice/accent.py`): Detects vocal tone (`calm`, `curious`, `excited`, `urgent`, `frustrated`, `whisper`, `tired`) from F0 pitch, RMS dB, and speaking rate, and normalizes multi-accent & Taglish phrasings seamlessly.
- **Train on Large Human Voice Datasets** (`scripts/train_voice_models.py`): Supports training & exporting shared weights for both Windows and Android from public speech datasets (**Google Speech Commands v2**, **Mozilla Common Voice**, **RAVDESS / CREMA-D**, **Fluent Speech Commands**, **Amazon MASSIVE**):
  ```bash
  python scripts/train_voice_models.py --list-datasets
  python scripts/train_voice_models.py --dataset-dir ./voice_data --epochs 15
  ```

