# SIRVA Voice & Wake-Word Machine Learning Datasets

Created by **Vivencio Michael Araneta** for **SIRVA** (Windows & Android).

## Included Datasets
| File | Format | Size / Rows | Purpose |
| :--- | :--- | :--- | :--- |
| `audio/hey_sirva/*.wav` | 16 kHz mono PCM-16 WAV | 64 clips | Real multi-accent neural voice clips (`Hey Sirva`, `Hi Sirva`, `OK Sirva`, `Hello Sirva`, `Hey Serva`) |
| `audio/sirva/*.wav` | 16 kHz mono PCM-16 WAV | 64 clips | Standalone `Sirva` / `Serva` / `Sirvah` calls across 16 global accents incl. Filipino (`en-PH`) |
| `audio/other_speech/*.wav` | 16 kHz mono PCM-16 WAV | 64 clips | Acoustic hard negatives (`Sarah`, `server`, `service`, `survey`, `silver`, `sierra`, everyday speech) |
| `audio/background/*.wav` | 16 kHz mono PCM-16 WAV | 48 clips | Ambient room noise, 50/60 Hz fan hum, pink HVAC noise, keyboard clicks, desk thumps |
| `audio_manifest.csv` | CSV | 240 rows | File paths, labels, accent tags, voice IDs, speed/pitch, train/val split |
| `sirva_logmel_features.npz` | NumPy NPZ (float16) | 855 train / 138 val | 4× augmented `(40, 32)` CMVN Log-Mel spectrograms |
| `sirva_wake_transcripts.jsonl` / `.csv` | JSONL & CSV | 2774 rows | Labeled wake phrases & real Vosk/Google ASR confusions (`sarah`, `sara`, `sierra`, `serva`, `silva`, `sirba`, Taglish) + hard negatives |
| `sirva_commands_intents.jsonl` | JSONL | 142 rows | Multi-accent & Taglish assistant intent utterances |

## Trained Machine Learning Models
1. **4-Layer Depthwise-Separable 2D CNN (`HeySirvaDSCNN`)**
   - Windows: `sirva/voice/models/hey_sirva_dscnn.npz`
   - Android: `android/app/src/main/assets/hey_sirva_weights.json`
   - Held-out **Binary Wake Val Accuracy**: **79.7%** (Precision **80.8%**, Recall **91.3%**, F1 **85.7%**)
   - Held-out **4-Class Val Accuracy**: **76.1%**

2. **Phonetic & Character N-Gram Logistic Regression (`SirvaWakeMLClassifier`)**
   - Weights: `sirva/voice/models/sirva_wake_ml.json`
   - Held-out **Val Accuracy**: **97.7%** (Precision **98.7%**, Recall **97.2%**, F1 **98.0%**, False Positive Rate **1.72%**)

## Live On-Device Voice Dataset Collection
Every time you speak to SIRVA on Windows, `sirva/voice/dataset_collector.py` automatically saves clean 16 kHz `.wav` clips to `~/.sirva/voice_dataset/` (capped at 500 clips FIFO) and enrolls your voice embedding into the DS-CNN. Retrain on your personal voice anytime:
```bash
python scripts/train_voice_models.py --dataset-dir ~/.sirva/voice_dataset --epochs 25
```

## Rebuild Everything From Scratch
```bash
python scripts/build_sirva_datasets.py
```
