"""Whisper large-v3-turbo backends: WhisperKit (Apple Neural Engine), mlx-whisper (Apple GPU)
and faster-whisper (CUDA/CPU).

Both only *transcribe*; translation is done by translator.py, because
large-v3-turbo was not trained for Whisper's translate task and Whisper can
only translate into English anyway.
"""
import atexit
import io
import json
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import SAMPLE_RATE, Settings


@dataclass
class Segment:
    start: float
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float


@dataclass
class Transcription:
    language: str
    language_prob: float
    segments: list[Segment]


def _pick_allowed(probs: list[tuple[str, float]] | None, allowed: list[str], fallback: str) -> tuple[str, float]:
    best = max(((lang, p) for lang, p in (probs or []) if lang in allowed), key=lambda x: x[1], default=None)
    return best or (fallback, 0.0)


class FasterWhisperASR:
    def __init__(self, cfg: Settings):
        import ctranslate2
        from faster_whisper import WhisperModel

        cuda = ctranslate2.get_cuda_device_count() > 0
        device, compute = ("cuda", "float16") if cuda else ("cpu", "int8")
        self.model = WhisperModel(cfg.faster_model, device=device, compute_type=compute)
        self.beam_size = cfg.beam_size
        self.name = f"faster-whisper {cfg.faster_model} ({device}/{compute})"

    def _run(self, audio, language, prompt):
        segments, info = self.model.transcribe(
            audio,
            language=language,
            task="transcribe",
            beam_size=self.beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            temperature=0.0,  # no fallback re-decodes: they can take several seconds
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
        )
        segs = [
            Segment(s.start, s.end, s.text.strip(), s.avg_logprob, s.no_speech_prob, s.compression_ratio)
            for s in segments
        ]
        return segs, info

    def transcribe(self, audio: np.ndarray, language: str | None, allowed: list[str], fallback: str,
                   prompt: str = "") -> Transcription:
        if language:
            segs, _ = self._run(audio, language, prompt)
            return Transcription(language, 1.0, segs)
        segs, info = self._run(audio, None, prompt)
        if info.language in allowed:
            return Transcription(info.language, info.language_probability, segs)
        # Detected a language we don't support: re-run with the most likely allowed one.
        lang, prob = _pick_allowed(info.all_language_probs, allowed, fallback)
        segs, _ = self._run(audio, lang, prompt)
        return Transcription(lang, prob, segs)


class MlxWhisperASR:
    def __init__(self, cfg: Settings):
        import mlx_whisper

        self._mlx = mlx_whisper
        self.repo = cfg.mlx_model
        self.name = f"mlx-whisper {cfg.mlx_model}"
        # Download/load weights now rather than on the first request.
        self._run(np.zeros(16000, dtype=np.float32), "en", "")

    def _run(self, audio, language, prompt):
        result = self._mlx.transcribe(
            audio,
            path_or_hf_repo=self.repo,
            language=language,
            task="transcribe",
            temperature=0.0,  # no fallback re-decodes: they can take several seconds
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
            verbose=None,
        )
        segs = [
            Segment(s["start"], s["end"], s["text"].strip(), s.get("avg_logprob", 0.0),
                    s.get("no_speech_prob", 0.0), s.get("compression_ratio", 1.0))
            for s in result.get("segments", [])
        ]
        return segs, result.get("language") or language or "en"

    def transcribe(self, audio: np.ndarray, language: str | None, allowed: list[str], fallback: str,
                   prompt: str = "") -> Transcription:
        segs, detected = self._run(audio, language, prompt)
        if language or detected in allowed:
            return Transcription(language or detected, 1.0 if language else 0.8, segs)
        # mlx-whisper doesn't expose per-language probabilities; fall back to the session's language.
        segs, _ = self._run(audio, fallback, prompt)
        return Transcription(fallback, 0.0, segs)


_SENTENCE_END = ".!?。！？"


def split_at_sentences(segments: list[Segment], words: list[dict]) -> list[Segment]:
    """Re-cuts segments at sentence ends using word timestamps.

    WhisperKit often returns several sentences as one segment; the streaming
    logic can only commit whole segments, so long segments would sit in the
    buffer (and be re-transcribed) until the speaker pauses.
    """
    if not words or not segments:
        return segments

    def parent(word):  # quality scores come from the segment the word sits in
        mid = (word["start"] + word["end"]) / 2
        return min(segments, key=lambda s: 0 if s.start <= mid <= s.end else min(abs(mid - s.start), abs(mid - s.end)))

    out, current = [], []
    for i, w in enumerate(words):
        current.append(w)
        ends_sentence = w["word"].strip().rstrip("\"'”’」)").endswith(tuple(_SENTENCE_END))
        if ends_sentence or i == len(words) - 1:
            p = parent(current[0])
            text = "".join(x["word"] for x in current).strip()
            if text:
                out.append(Segment(current[0]["start"], current[-1]["end"], text,
                                   p.avg_logprob, p.no_speech_prob, p.compression_ratio))
            current = []
    return out


def _find_whisperkit() -> str | None:
    return shutil.which("whisperkit-cli") or next(
        (p for p in ("/opt/homebrew/bin/whisperkit-cli",) if Path(p).exists()), None)


class WhisperKitASR:
    """Talks to a local `whisperkit-cli serve` (Core ML on the Neural Engine), starting it if needed."""

    def __init__(self, cfg: Settings):
        self.model = cfg.whisperkit_model
        self.port = cfg.whisperkit_port
        self.url = f"http://localhost:{self.port}/v1/audio/transcriptions"
        self.name = f"WhisperKit {self.model} (Neural Engine)"
        self._proc = None
        if not self._listening():
            self._launch()
        # First request loads the Core ML model; do it now rather than mid-video.
        self._run(np.zeros(SAMPLE_RATE, dtype=np.float32), "en", "")

    def _listening(self) -> bool:
        try:
            socket.create_connection(("localhost", self.port), timeout=0.5).close()
            return True
        except OSError:
            return False

    def _launch(self):
        binary = _find_whisperkit()
        if not binary:
            raise RuntimeError("whisperkit-cli not found. Install it with: /opt/homebrew/bin/brew install whisperkit-cli")
        root = Path(__file__).parent / "models" / "whisperkit"
        root.mkdir(parents=True, exist_ok=True)
        (Path(__file__).parent / "logs").mkdir(exist_ok=True)
        log = open(Path(__file__).parent / "logs" / "whisperkit.log", "a")
        self._proc = subprocess.Popen(
            [binary, "serve", "--model", self.model, "--port", str(self.port),
             "--download-model-path", str(root / "models"), "--download-tokenizer-path", str(root / "tokenizers"),
             "--temperature-fallback-count", "0",  # no fallback re-decodes: they can take seconds
             "--chunking-strategy", "none"],  # we send short buffers; our own logic splits them
            stdout=log, stderr=subprocess.STDOUT)
        atexit.register(self._proc.terminate)
        deadline = time.time() + 900  # the first run downloads ~1.5 GB
        while not self._listening():
            if self._proc.poll() is not None:
                raise RuntimeError("whisperkit-cli exited; see server/logs/whisperkit.log")
            if time.time() > deadline:
                raise RuntimeError("whisperkit-cli did not start; see server/logs/whisperkit.log")
            time.sleep(0.5)

    def _run(self, audio, language, prompt):
        wav = io.BytesIO()
        with wave.open(wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        # Word timestamps cost nothing measurable and let us split segments into sentences.
        fields = {"model": self.model, "response_format": "verbose_json", "temperature": "0",
                  "timestamp_granularities[]": "word"}
        if language:
            fields["language"] = language
        # No prompt: on short buffers WhisperKit tends to repeat the prompt text back, with broken timestamps.
        boundary = uuid.uuid4().hex
        body = b"".join(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
            for k, v in fields.items())
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                 "Content-Type: audio/wav\r\n\r\n").encode() + wav.getvalue() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(self.url, data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            result = json.load(r)
        segs = [
            Segment(s["start"], s["end"], s["text"].strip(), s.get("avg_logprob", 0.0),
                    s.get("no_speech_prob", 0.0), s.get("compression_ratio", 1.0))
            for s in result.get("segments", [])
        ]
        return split_at_sentences(segs, result.get("words") or []), result.get("language") or language or "en"

    def transcribe(self, audio: np.ndarray, language: str | None, allowed: list[str], fallback: str,
                   prompt: str = "") -> Transcription:
        segs, detected = self._run(audio, language, prompt)
        if language or detected in allowed:
            return Transcription(language or detected, 1.0 if language else 0.8, segs)
        # The server API doesn't expose per-language probabilities; fall back to the session's language.
        segs, _ = self._run(audio, fallback, prompt)
        return Transcription(fallback, 0.0, segs)


def load_asr(cfg: Settings):
    backend = cfg.asr_backend
    if backend == "auto":
        apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
        if apple_silicon:
            backend = "whisperkit" if _find_whisperkit() else "mlx"
        else:
            backend = "faster"
    if backend == "whisperkit":
        return WhisperKitASR(cfg)
    if backend == "mlx":
        return MlxWhisperASR(cfg)
    return FasterWhisperASR(cfg)
