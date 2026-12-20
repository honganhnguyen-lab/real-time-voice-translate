# Real-Time Voice Translate

**Live, translated subtitles for anything playing in Chrome**: YouTube, dramas, lectures, podcasts, video calls in the browser. Speech is transcribed with **Whisper large-v3-turbo** and translated into **English and/or Vietnamese** by a small AI model that understands who is talking to whom. Everything runs **on your own Mac**: no cloud service, no account, no cost per minute.

It also works offline: drop in an **audio or video file** (MP4 included) and get a full transcript, translations, and `.srt` subtitle files.

**Spoken languages:** English · Vietnamese · Korean · Japanese (auto-detected)
**Subtitle languages:** English · Vietnamese (one or both)

![Captions on a video: English and Vietnamese lines with the Korean original underneath](docs/images/captions.png)

<table>
<tr>
<td width="34%"><img src="docs/images/popup.png" alt="The extension popup: status, start button, language choices and a live preview"></td>
<td><img src="docs/images/files.png" alt="The file page: progress, player with subtitles, downloads and a clickable transcript"></td>
</tr>
<tr>
<td align="center"><sub>The extension popup</sub></td>
<td align="center"><sub>Transcribing a file</sub></td>
</tr>
</table>

<sub>Screenshots show example text.</sub>

## Features

- **Live subtitles on any tab.** Captions sit on the video itself, follow it as it moves, and work in fullscreen.
- **Calm to read.** One box, one line per language. Words stay put as new ones arrive, and the English and Vietnamese lines change together.
- **Keeps family and address terms.** Vietnamese, Korean and Japanese use words like *mẹ/con*, *엄마/오빠/선배* and *お母さん/お兄ちゃん/先輩* as pronouns. Typical translators flatten them to "I/you"; this one keeps the relationship: *Mẹ yêu con* → "Mom loves you", *할머니, 저 왔어요* → "Bà ơi, cháu về rồi".
- **Transcribe files.** Audio or video in (MP4, MOV, MKV, WebM, MP3, M4A, WAV). Out come a player with subtitles, a clickable transcript, `.srt` files for each language and a `.txt` transcript.
- **Private.** Audio never leaves your computer.

## How it works

```
┌──────────── Chrome extension ─────────────┐         ┌────────────── Local server (Python) ──────────────┐
│ tab audio ─► offscreen page ─► 16 kHz PCM │ ──────► │ streaming.py   splits speech into sentences       │
│                                           │  Web-   │ asr.py         Whisper large-v3-turbo             │
│ content.js  caption box on the page   ◄───┼──────── │                (WhisperKit, Apple Neural Engine)  │
│ popup       start / stop, languages       │ Socket  │ translator.py  Qwen3-4B, context-aware (mlx-lm)   │
└───────────────────────────────────────────┘         └───────────────────────────────────────────────────┘
```

- **Whisper transcribes; a separate model translates.** Whisper large-v3-turbo wasn't trained to translate, and Whisper can only translate into English. So Whisper writes down what is said, and the translator turns it into English or Vietnamese, seeing the previous few lines as context.
- **Why a local server instead of running in the browser:** the models total about 4 GB, too heavy for an extension without large accuracy losses. The extension stays small and streams audio to the server on your machine.
- **Speed on an M4 MacBook (16 GB), measured:** each Whisper pass takes ~0.5 s on the Neural Engine, and a translated line ~0.3 s. Words appear on screen about 1 s after they're spoken.

A step-by-step diagram is in [`docs/flow.html`](docs/flow.html) (open it in a browser).

## Requirements

- **A Mac with Apple Silicon** (M1 or newer) and about **8 GB of free memory**. Developed and tested on an M4 with 16 GB.
  The server also runs on Linux/Windows with an NVIDIA GPU (via faster-whisper and NLLB-200), but that path is less tested and doesn't include the context-aware translator.
- **Google Chrome**
- **Python 3.10+** (tested with 3.12)
- **Homebrew for Apple Silicon** (in `/opt/homebrew`), to install WhisperKit
- About **5 GB of disk space** for the models, downloaded automatically on first start

## Installation

### 1. Get the code

```bash
git clone https://github.com/honganhnguyen-lab/real-time-voice-translate.git
cd real-time-voice-translate
```

### 2. Set up the server

```bash
cd server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Install WhisperKit (fastest speech recognition on a Mac)

```bash
/opt/homebrew/bin/brew install whisperkit-cli
```

Use the Homebrew in **`/opt/homebrew`**. If your Mac also has an older Homebrew in `/usr/local`, that one runs under Rosetta and installs an Intel build that can't use the Neural Engine. Without WhisperKit the server falls back to mlx-whisper on the GPU, which works but is about 1.4× slower.

### 4. Start the server

```bash
python server.py
```

The **first start downloads the models** (~4 GB) and takes several minutes. Later starts take about 30 seconds. It's ready when you see:

```
Uvicorn running on http://127.0.0.1:8765
```

Leave this Terminal window open while you use the extension.

### 5. Load the extension in Chrome

1. Open `chrome://extensions` and turn on **Developer mode** (top right).
2. Click **Load unpacked** and choose the **`extension`** folder.
3. Click the puzzle icon 🧩 in Chrome's toolbar and **pin** Voice Translate, so the pink icon stays visible.

## Usage

### Live subtitles

1. Start the server (`python server.py` in the `server` folder, with the virtual environment active).
2. Open a video in Chrome, for example on YouTube.
3. Click the pink icon and pick:
   - **Video language:** Auto, or the language being spoken (a little faster and more reliable).
   - **Show subtitles in:** English, Vietnamese, or both.
   - **Appearance:** text size (S–XL) and whether to show the original text.
4. Click **Start subtitles** (or press **Alt+Shift+T**).

**Tips**

- **Drag** the subtitles anywhere; **double-click** them to snap back onto the video.
- Talking videos (vlogs, news, interviews, lectures) work best. Songs and loud action scenes are much harder for speech recognition.
- If you change the extension's code, click ↻ on it in `chrome://extensions` and refresh the video's tab.

### Transcribe a file

1. With the server running, click the pink icon, then **Transcribe a file instead**, or open **http://127.0.0.1:8765/**.
2. Drop in an audio or video file, choose the languages, and click **Transcribe and translate**.
3. When it finishes, play the file with subtitles, click any time in the transcript to jump there, or download:
   - **`.srt`** subtitle files (one per language) for VLC, video editors, or uploading to YouTube
   - a **`.txt`** transcript with timestamps

A whole file is transcribed more accurately than live audio, because Whisper hears every sentence complete. For example, a 31-second Korean clip was transcribed word for word, and took 15 seconds in total including translation. The file is deleted from the server after processing.

### Troubleshooting

| What you see | What to do |
|---|---|
| "Can't reach the translation server" | Start the server (step 4), then wait. It reconnects by itself. |
| No subtitles appear | Refresh the video's tab and click **Start subtitles** again. |
| Subtitles in the wrong language | Choose the **Video language** yourself instead of Auto. |
| Everything is slow | Close other heavy apps, and make sure only one `server.py` is running. The server log prints how long each step takes. |
| Nothing on Netflix or similar sites | Some streaming sites use copy protection that may stop Chrome from capturing their audio. |

## Accuracy and limitations

**Speech recognition.** Published Whisper large-v3 results on clean speech are roughly 95% word accuracy for English, Korean and Japanese, and about 90% for Vietnamese. Turbo is within 1–2 points of that. Real videos score lower: background music, people talking over each other, whispering and slang all add errors. Songs work poorly.

**Translation.** On a 21-sentence family-dialogue test (Vietnamese, Korean and Japanese into English, and Korean and Japanese into Vietnamese), the context-aware translator kept the relationship in **20 of 21** lines, against **12 of 21** for Meta's NLLB-200. Known weak spots, which larger instructions and an 8B model didn't fix:

- In Vietnamese, a sentence that only **talks about** someone sometimes comes out as if calling them (*Bà ơi, bà ốm lắm* instead of *Bà ốm lắm*).
- Korean *우리 딸* sometimes becomes "our daughter" instead of "my daughter".

**Other limits**

- Subtitles don't show who is speaking.
- To stop Whisper inventing lines during music, very short lines such as "Thank you" or "Bye" on their own are filtered out, which can drop real dialogue.
- Live subtitles run about 1 second behind the audio on an M4; slower Macs will lag more.

## Configuration

Settings are environment variables, for example `VT_MT_BACKEND=ct2 python server.py`. All of them are in [`server/config.py`](server/config.py).

| Variable | Default | What it does |
|---|---|---|
| `VT_ASR_BACKEND` | `auto` | Speech recognition: `whisperkit` (Neural Engine), `mlx` (Apple GPU), `faster` (NVIDIA GPU or CPU). `auto` picks the best available. |
| `VT_MT_BACKEND` | `auto` | Translator: `llm` (context-aware, default on Apple Silicon), `ct2` (NLLB-200 on CPU), `torch` (NLLB-200 with PyTorch, default with NVIDIA). |
| `VT_LLM_MODEL` | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | Any mlx-lm chat model. Bigger models are slower and, in our tests, not clearly better. |
| `VT_MT_MODEL` | `facebook/nllb-200-distilled-1.3B` | NLLB model for the `ct2` and `torch` translators. |
| `VT_STEP` | `0.5` | Seconds between Whisper passes. Lower is quicker but uses more power. |
| `VT_ENDPOINT_SILENCE` | `0.6` | Pause (seconds) that ends a sentence. |
| `VT_LANG_RECHECK` | `30` | With Auto, how often (seconds) the spoken language is checked again. |
| `VT_PORT` | `8765` | Server port. If you change it, update the **Server** address in the popup. |
| `VT_HOST` | `127.0.0.1` | `0.0.0.0` lets other computers connect. Only do this on a network you trust. |

## Project structure

```
extension/                 Chrome extension (Manifest V3)
  manifest.json
  background.js            starts/stops capture, passes messages between the parts
  offscreen.js             captures the tab's audio and streams it to the server
  audio-processor.js       converts audio to 16 kHz mono
  content.js               the subtitle box on the page
  popup.html/.css/.js      the popup
  icons/
server/                    local server (Python, FastAPI)
  server.py                live WebSocket, file upload API, file page
  streaming.py             live: splits speech into sentences, filters Whisper's invented lines
  files.py                 file transcription jobs
  asr.py                   Whisper via WhisperKit, mlx-whisper or faster-whisper
  translator.py            context-aware translator (mlx-lm) or NLLB-200
  config.py                settings
  web/transcribe.html      the file page
  test_streaming.py, test_files.py
tools/
  stream_test.py           plays a WAV to the server in real time and prints when each line arrives
  make_icons.py            draws the extension icons
docs/
  flow.html                step-by-step diagram of the data flow
  images/                  screenshots
```

## Development

Run the tests (no models needed):

```bash
cd server
python -m unittest test_streaming test_files
```

Measure live latency with a test recording (the server must be running):

```bash
say -v Samantha -o talk.wav --data-format=LEI16@16000 "Hi everyone, welcome back to my channel."
server/.venv/bin/python tools/stream_test.py en en talk.wav
```

Redraw the extension icon with a different word under the microphone:

```bash
python3 tools/make_icons.py extension/icons "Xin chào"
```

## Ideas for improving Vietnamese

| Resource | What it could add |
|---|---|
| [`vinai/PhoWhisper-large`](https://huggingface.co/vinai/PhoWhisper-large) | Whisper fine-tuned on 844 h of Vietnamese with many accents, for better Vietnamese recognition |
| [`vinai/vinai-translate-en2vi-v2`](https://huggingface.co/vinai/vinai-translate-en2vi-v2) / [`vi2en-v2`](https://huggingface.co/vinai/vinai-translate-vi2en-v2) | Dedicated English↔Vietnamese translators trained on PhoMT |
| [PhoMT](https://github.com/VinAIResearch/PhoMT), [OPUS](https://opus.nlpl.eu/) | Large English–Vietnamese (and Korean/Japanese–Vietnamese) parallel text for fine-tuning |
| [FLEURS](https://huggingface.co/datasets/google/fleurs), [Common Voice](https://commonvoice.mozilla.org/), [VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) | Speech test sets to measure accuracy |

## Built with

[Whisper](https://github.com/openai/whisper) (OpenAI) · [WhisperKit](https://github.com/argmaxinc/WhisperKit) (Argmax) · [mlx-whisper and mlx-lm](https://github.com/ml-explore) (Apple) · [Qwen3](https://huggingface.co/Qwen) (Alibaba) · [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-1.3B) and [CTranslate2](https://github.com/OpenNMT/CTranslate2) · [FastAPI](https://fastapi.tiangolo.com/) · [PyAV](https://github.com/PyAV-Org/PyAV)
