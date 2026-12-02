# Tuffy — Siri-like Desktop AI Assistant for Windows

*Created by **Vivencio Michael Araneta***

**Tuffy** is a floating, voice-activated desktop AI assistant for **Windows 10 / 11** powered by **Google Gemini 4 Hydrogen** and **PyQt6**. Instead of a static orb, Tuffy pops up as a translucent glassmorphic **live sound recording wave** whenever you call out **"Tuffy"** (or press `Ctrl+Space`).

## Features

- **Wake Word & Conversational Personality** — Call out *"Tuffy"* (or *"Hey Tuffy"*) and Tuffy pops up and replies naturally (*"Yes, what can I do for you today?"*, *"Uh huh?"*, *"Yes?"*, *"I'm here! What's up?"*) using Microsoft Edge Neural TTS (with offline Windows SAPI5 fallback). You can also chain commands in one breath: *"Tuffy, set brightness to 60%"*.
- **Floating Animated Sound-Wave Overlay** — Always-on-top translucent dark glassmorphic pill with a 60 FPS animated sound recording wave that reacts live to your microphone volume, thinking state, screen vision scan, and Tuffy's voice. Includes quick text input for quiet spaces.
- **Screen Vision & Live Desktop Commentary** — Working on an assignment in Chrome or designing a PowerPoint deck? Ask *"Tuffy, is this correct?"* or *"Tuffy, how is this design?"* — Tuffy briefly hides its overlay, inspects your active screen & window, and gives clear, constructive feedback on accuracy, math/code errors, or slide design & visual hierarchy.
- **Floating Desktop Sticky Notes** — Say *"Tuffy, place a sticky note for what I need to do tomorrow: finish biology lab, email professor, and pack charger"* to spawn draggable, editable, color-customizable pastel sticky notes right on your desktop that persist across restarts.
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
2. Double-click **`run_tuffy.bat`** — it automatically creates `.venv`, installs dependencies, and launches Tuffy!
3. Click the **gear icon (`⚙`)** on Tuffy's floating pop-up (or right-click the Tuffy icon in your Windows System Tray → **Settings...**) and paste your Gemini API key.

### Manual Setup (PowerShell / Terminal)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Edit .env and add GEMINI_API_KEY=your_key
python -m tuffy
```

> **Note on Microphone / PyAudio (Windows):** `pip install PyAudio` installs prebuilt wheels automatically on Python 3.10–3.12 on Windows. If you ever run into a mic issue, you can still summon Tuffy with `Ctrl+Space` and type directly in the floating overlay.

---

## Example Voice Commands

| Category | Say to Tuffy... |
|---|---|
| **Wake Up** | *"Tuffy"* / *"Hey Tuffy"* → *"Yes, what can I do for you today?"*, *"Uh huh?"*, *"Yes?"* |
| **Brightness** | *"Turn brightness to high"* / *"Set brightness to low"* / *"Change brightness from 25% to 60%"* |
| **Volume** | *"Set volume to 40%"* / *"Mute my laptop"* |
| **Open Apps** | *"Open PowerPoint"* / *"Open Spotify"* / *"Open VS Code"* / *"Open Calculator"* |
| **Sticky Notes** | *"Place a sticky note and put the things needed to do for tomorrow: submit essay and review slides"* |
| **Assignment Check** | *"Tuffy, is this correct?"* / *"Check my assignment on this tab"* |
| **PPT Design Review** | *"Tuffy, how is this design?"* / *"Review my PowerPoint slide layout"* |
| **Files on Laptop** | *"Find my physics assignment PDF"* / *"Read my notes.docx on Desktop"* / *"Open my thesis folder"* |

---

## Project Architecture

```text
tuffy/
├── __main__.py              # Application entry point (`python -m tuffy`)
├── config.py                # Persistent config (~/.tuffy/config.json) + .env loader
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
│   ├── stt.py               # Continuous 'Tuffy' wake-word listener & command speech-to-text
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
