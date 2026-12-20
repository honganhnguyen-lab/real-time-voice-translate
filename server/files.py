"""Transcribes and translates a whole uploaded audio or video file (not live).

Working on a complete file lets Whisper hear every sentence whole, with context on both sides,
which is more accurate than live subtitles. The file is cut into pieces of up to 30 s (Whisper's
window), each cut placed at the quietest moment near the boundary so words aren't split.
Pieces go through the same single Whisper worker as live sessions, so live subtitles keep
working in between.
"""
import os
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from config import LANGUAGES, SAMPLE_RATE, Settings
from streaming import is_hallucination

CHUNK_SECONDS = 30.0
SEARCH_SECONDS = 5.0  # how far back from a piece's end to look for a quiet place to cut
MAX_JOBS = 20


def decode_audio(path: str) -> np.ndarray:
    """The first audio track of any audio or video file (mp4, mov, mkv, webm, mp3, m4a, wav...) as
    16 kHz mono float32, using PyAV."""
    import av

    with av.open(path) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("This file has no audio track.")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        for frame in container.decode(stream):
            chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
        chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))  # flush
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def cut_points(audio: np.ndarray, chunk: float = CHUNK_SECONDS, search: float = SEARCH_SECONDS) -> list[int]:
    """Sample indices to split at: every piece is at most `chunk` seconds, cut at the quietest 100 ms
    in the last `search` seconds of the piece."""
    win = int(0.1 * SAMPLE_RATE)
    cuts = [0]
    while len(audio) - cuts[-1] > chunk * SAMPLE_RATE:
        end = cuts[-1] + int(chunk * SAMPLE_RATE)
        lo = end - int(search * SAMPLE_RATE)
        frames = (end - lo) // win
        energy = (audio[lo:lo + frames * win].reshape(frames, win) ** 2).mean(axis=1)
        cuts.append(lo + int(np.argmin(energy)) * win + win // 2)
    cuts.append(len(audio))
    return cuts


@dataclass
class Job:
    filename: str
    source_lang: str
    target_langs: list[str]
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "queued"  # queued | reading | transcribing | translating | done | error
    progress: float = 0.0  # 0..1 within the current status
    duration: float = 0.0
    language: str | None = None
    segments: list[dict] = field(default_factory=list)  # {start, end, text, translations}
    error: str = ""
    started: float = field(default_factory=time.time)
    finished: float | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id, "filename": self.filename, "status": self.status, "progress": round(self.progress, 3),
            "duration": round(self.duration, 2), "language": self.language, "source_lang": self.source_lang,
            "target_langs": self.target_langs, "segments": self.segments, "error": self.error,
            "elapsed": round((self.finished or time.time()) - self.started, 1),
        }


class FileJobs:
    def __init__(self, asr, translator, cfg: Settings, asr_executor):
        self.asr = asr
        self.translator = translator
        self.cfg = cfg
        self.asr_executor = asr_executor
        self.jobs: OrderedDict[str, Job] = OrderedDict()

    def start(self, path: str, filename: str, source_lang: str, target_langs: list[str]) -> Job:
        job = Job(filename, source_lang if source_lang in LANGUAGES else "auto",
                  [t for t in target_langs if t in LANGUAGES] or ["en"])
        self.jobs[job.id] = job
        while len(self.jobs) > MAX_JOBS:
            self.jobs.popitem(last=False)
        threading.Thread(target=self._run, args=(job, path), name=f"file-{job.id}", daemon=True).start()
        return job

    def _run(self, job: Job, path: str):
        try:
            job.status = "reading"
            audio = decode_audio(path)
            job.duration = len(audio) / SAMPLE_RATE
            if job.duration < 0.5:
                raise ValueError("The file has no audio, or it is shorter than half a second.")
            self._transcribe(job, audio)
            self._translate(job)
            job.status = "done"
        except Exception as exc:  # shown to the user on the page
            job.status = "error"
            job.error = str(exc) or exc.__class__.__name__
        finally:
            job.finished = time.time()
            try:
                os.remove(path)
            except OSError:
                pass

    def _transcribe(self, job: Job, audio: np.ndarray):
        job.status = "transcribing"
        lang = None if job.source_lang == "auto" else job.source_lang
        prompt = ""
        cuts = cut_points(audio)
        for a, b in zip(cuts, cuts[1:]):
            piece = audio[a:b]
            if float(np.sqrt(np.mean(piece ** 2))) >= self.cfg.silence_rms:
                result = self.asr_executor.submit(
                    self.asr.transcribe, piece, lang, list(LANGUAGES), lang or "en", prompt).result()
                if lang is None and result.segments:
                    lang = result.language  # detect once, then keep it for the whole file
                offset = a / SAMPLE_RATE
                for s in result.segments:
                    if is_hallucination(s):
                        continue
                    job.segments.append({
                        "start": round(offset + max(0.0, s.start), 2),
                        "end": round(offset + min(s.end, len(piece) / SAMPLE_RATE), 2),
                        "text": s.text.strip(), "translations": {},
                    })
                if self.cfg.use_prompt and job.segments:
                    prompt = job.segments[-1]["text"][-200:]
            job.progress = b / len(audio)
        job.language = lang or "en"

    def _translate(self, job: Job):
        job.status = "translating"
        job.progress = 0.0
        texts = [s["text"] for s in job.segments]
        for i, seg in enumerate(job.segments):
            context = texts[max(0, i - 3):i]  # the lines before, so mom / son / oppa come out right
            seg["translations"] = {t: self.translator.translate(seg["text"], job.language, t, None, context)
                                   for t in job.target_langs}
            job.progress = (i + 1) / len(job.segments)
