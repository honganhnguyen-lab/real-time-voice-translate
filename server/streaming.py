"""Turns a continuous audio stream into subtitle events.

Every `step` seconds the whole pending buffer is re-transcribed. Segments that
Whisper has clearly finished (followed by more speech, or by silence) are
committed as "final" events; the remaining tail is sent as a "partial" event
and stays in the buffer so the next pass sees full context.

Transcription and translation run on separate threads (Whisper on the GPU,
NLLB on the CPU), so a slow translation never delays the next transcription.
Each line of text has an id: partials carry the id the line will have once
final, and "translation" events refer to that id.
"""
import threading
import time
from collections import deque
from dataclasses import replace

import numpy as np

from config import LANGUAGES, SAMPLE_RATE, Settings

# Phrases Whisper is known to hallucinate on silence/music (from subtitle-heavy training data).
HALLUCINATIONS = (
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subtitles by",
    "ご視聴ありがとうございました",
    "チャンネル登録",
    "시청해주셔서 감사합니다",
    "구독과 좋아요",
    "hãy subscribe",
    "ghiền mì gõ",
    "cảm ơn các bạn đã theo dõi",
    "đăng ký kênh",
    "ủng hộ kênh",
)


# Whole-line outputs Whisper produces on music intros and instrumental breaks.
SHORT_HALLUCINATIONS = {"", "you", "thank you", "thanks", "bye", "so", "music", "applause"}


def is_hallucination(seg) -> bool:
    text = seg.text.strip().lower()
    if text.strip(" .,!?…♪♫()[]*-") in SHORT_HALLUCINATIONS:
        return True
    if seg.compression_ratio > 2.4:  # repetitive loops
        return True
    if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
        return True
    if seg.avg_logprob < -1.5:
        return True
    return any(h in text for h in HALLUCINATIONS) and len(text) < 80


def join_text(segments, lang: str) -> str:
    sep = "" if lang in ("ja",) else " "
    return sep.join(s.text.strip() for s in segments).strip()


class StreamSession:
    def __init__(self, asr, cfg: Settings, source_lang: str = "auto"):
        self.asr = asr
        self.cfg = cfg
        self._lock = threading.Lock()
        self._buffer = np.zeros(0, dtype=np.float32)
        self._new_samples = 0
        self._offset = 0.0  # stream time (s) of buffer[0]
        self._prompt = ""
        self._last_lang = "en"
        self._locked_lang = None  # auto mode: detected language, reused until _lock_until
        self._lock_until = 0.0
        self._had_partial = False
        self._next_id = 1
        self.configure(source_lang)

    def configure(self, source_lang: str):
        self.source_lang = source_lang if source_lang in LANGUAGES else "auto"
        self._locked_lang = None
        if self.source_lang != "auto":
            self._last_lang = self.source_lang

    def add_audio(self, pcm: np.ndarray):
        with self._lock:
            self._buffer = np.concatenate([self._buffer, pcm])
            self._new_samples += len(pcm)

    @property
    def buffered_seconds(self) -> float:
        return len(self._buffer) / SAMPLE_RATE

    @property
    def current_language(self) -> str:
        return self.source_lang if self.source_lang != "auto" else f"auto ({self._locked_lang or 'detecting'})"

    def ready(self) -> bool:
        return self._new_samples >= self.cfg.step * SAMPLE_RATE

    def _trim(self, seconds: float):
        n = max(0, int(seconds * SAMPLE_RATE))
        with self._lock:
            n = min(n, len(self._buffer))
            self._buffer = self._buffer[n:]
            self._offset += n / SAMPLE_RATE

    def _language_for_pass(self, now: float):
        if self.source_lang != "auto":
            return self.source_lang
        # Detecting the language costs an extra encoder pass, so reuse it for a while.
        if self._locked_lang and now < self._lock_until:
            return self._locked_lang
        return None

    def process(self, flush: bool = False) -> list[dict]:
        with self._lock:
            audio = self._buffer.copy()
            self._new_samples = 0
        dur = len(audio) / SAMPLE_RATE
        events: list[dict] = []
        if dur < 0.3:
            return events

        if float(np.sqrt(np.mean(audio**2))) < self.cfg.silence_rms:
            self._trim(max(0.0, dur - 0.5))
            return self._partial(events, "")

        lang = self._language_for_pass(self._offset + dur)
        prompt = self._prompt if self.cfg.use_prompt else ""
        result = self.asr.transcribe(audio, lang, list(LANGUAGES), self._last_lang, prompt)
        segs = self._drop_repeated_start([s for s in result.segments if not is_hallucination(s)])
        if lang is None and segs:
            self._locked_lang = result.language
            self._lock_until = self._offset + dur + self.cfg.lang_recheck

        if flush or dur >= self.cfg.max_buffer:
            committed, pending = segs, []
        elif segs and dur - segs[-1].end >= self.cfg.endpoint_silence:
            committed, pending = segs, []  # speaker paused: everything is final
        else:
            committed = [s for s in segs[:-1] if s.end <= dur - self.cfg.commit_guard]
            pending = segs[len(committed):]

        if committed:
            self._emit_final(events, committed, result.language)
            # Keep the audio after the last committed word: Whisper may not have transcribed it yet
            # (it often holds back trailing words until it hears more), so dropping it loses speech.
            forced = flush or dur >= self.cfg.max_buffer
            self._trim(dur if forced else min(committed[-1].end, dur))
        elif not segs and (flush or dur >= 5.0):
            self._trim(dur - 0.5)  # long stretch with no usable speech (music, noise)

        return self._partial(events, join_text(pending, result.language), result.language)

    def _drop_repeated_start(self, segs):
        """Removes words at the start of a pass that repeat the end of the last final line.

        The buffer is cut at the last committed word's end time, which can be slightly early,
        so the tail of that word gets transcribed again ("...30 minutes." then "minutes.").
        A single repeated word is only dropped when it sits right at the start of the buffer,
        so a sentence that legitimately starts with the previous one's last word survives.
        """
        if not segs or not self._prompt:
            return segs

        def norm(w):
            return w.strip(".,!?…\"'。、！？").lower()

        prev = [norm(w) for w in self._prompt.split()]
        words = segs[0].text.split()
        cur = [norm(w) for w in words]
        for k in range(min(8, len(cur), len(prev)), 0, -1):
            if cur[:k] == prev[-k:] and (k >= 2 or segs[0].start < 0.2):
                rest = " ".join(words[k:]).strip()
                return ([replace(segs[0], text=rest)] if rest else []) + segs[1:]
        return segs

    def _emit_final(self, events, segments, lang):
        text = join_text(segments, lang)
        if not text:
            return
        self._last_lang = lang
        self._prompt = text[-200:]
        events.append({
            "type": "final",
            "id": self._next_id,
            "lang": lang,
            "text": text,
            "start": round(self._offset + segments[0].start, 2),
            "end": round(self._offset + segments[-1].end, 2),
            "ts": time.time(),
        })
        self._next_id += 1

    def _partial(self, events, text, lang=None):
        if text or self._had_partial:
            events.append({"type": "partial", "id": self._next_id, "lang": lang or self._last_lang, "text": text})
        self._had_partial = bool(text)
        return events


class TranslationWorker:
    """Translates finals (in order, full quality) and the newest partial (fast, latest wins)."""

    def __init__(self, translator, cfg: Settings, emit, target_langs=("en",)):
        self.translator = translator
        self.cfg = cfg
        self.emit = emit
        self._cv = threading.Condition()
        self._finals: deque[dict] = deque()
        self._partial: dict | None = None
        self._history: deque[tuple[int, str]] = deque(maxlen=3)  # recent finished lines, as context
        self._stopped = False
        self.configure(target_langs)
        self._thread = threading.Thread(target=self._run, name="translation", daemon=True)
        self._thread.start()

    def configure(self, target_langs):
        self.target_langs = [t for t in target_langs if t in LANGUAGES] or ["en"]

    def submit(self, event: dict):
        with self._cv:
            if event["type"] == "final":
                self._finals.append(event)
                if self._partial and self._partial["id"] <= event["id"]:
                    self._partial = None  # the final supersedes it
            elif event["type"] == "partial":
                self._partial = event if event["text"] and self.cfg.translate_partials else None
            self._cv.notify()

    def stop(self):
        with self._cv:
            self._stopped = True
            self._cv.notify()

    def _next_job(self):
        with self._cv:
            while not self._stopped and not self._finals and not self._partial:
                self._cv.wait()
            if self._stopped:
                return None
            if self._finals:
                return self._finals.popleft(), True
            job, self._partial = self._partial, None
            return job, False

    def _run(self):
        while (item := self._next_job()) is not None:
            event, final = item
            beams = self.cfg.mt_beams if final else self.cfg.partial_beams
            # The lines before this one, so the translator knows who is talking to whom.
            context = [text for line_id, text in self._history if line_id < event["id"]]
            try:
                translations = {t: self.translator.translate(event["text"], event["lang"], t, beams, context)
                                for t in self.target_langs}
            except Exception as exc:  # keep the worker alive; report and move on
                self.emit({"type": "error", "message": f"translation failed: {exc}"})
                continue
            if final:
                self._history.append((event["id"], event["text"]))
            self.emit({"type": "translation", "id": event["id"], "final": final,
                       "text": event["text"], "translations": translations})
