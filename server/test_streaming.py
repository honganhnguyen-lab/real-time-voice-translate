"""Segmentation tests with a fake ASR (no models needed): python3 -m unittest test_streaming"""
import threading
import unittest

import numpy as np

from asr import Segment, Transcription
from config import SAMPLE_RATE, Settings
from streaming import StreamSession, TranslationWorker


class FakeASR:
    def __init__(self):
        self.segments = []
        self.language = "ko"
        self.calls = []

    def transcribe(self, audio, language, allowed, fallback, prompt=""):
        self.calls.append(language)
        dur = len(audio) / SAMPLE_RATE
        segs = [s for s in self.segments if s.end <= dur + 0.01]
        return Transcription(language or self.language, 0.9, segs)


class FakeMT:
    def __init__(self, gate=None):
        self.gate = gate
        self.calls = []
        self.contexts = []

    def translate(self, text, src, tgt, beams=None, context=()):
        if self.gate:
            self.gate.wait()
        self.calls.append((text, tgt, beams))
        self.contexts.append(list(context))
        return f"[{src}->{tgt}] {text}"


def seg(start, end, text, **kw):
    return Segment(start, end, text, kw.get("logprob", -0.2), kw.get("nospeech", 0.01), kw.get("cr", 1.2))


def tone(seconds):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.asr = FakeASR()
        self.s = StreamSession(self.asr, Settings(), "auto")

    def test_pending_tail_is_partial_then_committed_after_pause(self):
        self.asr.segments = [seg(0.0, 2.5, "안녕하세요")]
        self.s.add_audio(tone(2.8))
        events = self.s.process()
        self.assertEqual(events, [{"type": "partial", "id": 1, "lang": "ko", "text": "안녕하세요"}])

        self.s.add_audio(np.zeros(SAMPLE_RATE, dtype=np.float32) + 0.01)  # 1 s of near-silence
        events = self.s.process()
        self.assertEqual(events[0]["type"], "final")
        self.assertEqual((events[0]["id"], events[0]["text"]), (1, "안녕하세요"))
        self.assertEqual(events[-1], {"type": "partial", "id": 2, "lang": "ko", "text": ""})

    def test_finished_segments_commit_while_speech_continues(self):
        self.asr.segments = [seg(0.0, 2.0, "First."), seg(2.1, 4.0, "Second."), seg(4.1, 5.9, "Third")]
        self.s.add_audio(tone(6.0))
        events = self.s.process()
        self.assertEqual(events[0]["type"], "final")
        self.assertEqual(events[0]["text"], "First. Second.")
        self.assertEqual((events[1]["id"], events[1]["text"]), (2, "Third"))
        # Buffer was trimmed at the end of "Second." so "Third" is re-transcribed next pass.
        self.assertAlmostEqual(self.s._offset, 4.0, places=2)

    def test_pause_commit_keeps_untranscribed_tail(self):
        # Whisper reported nothing after 2.0 s, but the last 2 s may hold words it hasn't output yet.
        self.asr.segments = [seg(0.0, 2.0, "Hi everyone.")]
        self.s.add_audio(tone(4.0))
        events = self.s.process()
        self.assertEqual(events[0]["text"], "Hi everyone.")
        self.assertAlmostEqual(self.s._offset, 2.0, places=2)
        self.assertAlmostEqual(self.s.buffered_seconds, 2.0, places=2)

    def test_repeated_tail_of_last_final_is_dropped(self):
        self.asr.segments = [seg(0.0, 2.0, "Under 30 minutes.")]
        self.s.add_audio(tone(4.0))
        self.s.process()  # commits "Under 30 minutes."
        self.asr.segments = [seg(0.0, 0.1, "minutes."), seg(0.5, 1.6, "First, I import")]
        events = self.s.process()
        self.assertEqual([e["text"] for e in events if e["type"] == "partial"], ["First, I import"])

    def test_sentence_starting_with_previous_last_word_is_kept(self):
        self.asr.segments = [seg(0.0, 2.0, "I like it.")]
        self.s.add_audio(tone(4.0))
        self.s.process()
        self.asr.segments = [seg(0.6, 1.6, "It is good")]  # not at the buffer start: real speech
        events = self.s.process()
        self.assertEqual([e["text"] for e in events if e["type"] == "partial"], ["It is good"])

    def test_language_is_detected_once_then_reused(self):
        self.asr.segments = [seg(0.0, 0.4, "하나")]
        for _ in range(3):
            self.s.add_audio(tone(0.5))
            self.s.process()
        self.assertEqual(self.asr.calls[0], None)
        self.assertEqual(self.asr.calls[1:], ["ko", "ko"])

    def test_hallucinations_are_dropped(self):
        self.asr.segments = [seg(0.0, 1.0, "Thank you for watching!"), seg(1.0, 2.0, "loop loop", cr=3.0),
                             seg(2.0, 2.5, " you"), seg(2.5, 3.0, "♪ ♪")]
        self.s.add_audio(tone(4.0))
        self.assertEqual(self.s.process(), [])

    def test_silence_is_trimmed_without_asr(self):
        self.s.add_audio(np.zeros(3 * SAMPLE_RATE, dtype=np.float32))
        self.assertEqual(self.s.process(), [])
        self.assertEqual(self.asr.calls, [])
        self.assertLessEqual(len(self.s._buffer), SAMPLE_RATE // 2)

    def test_flush_commits_everything(self):
        self.asr.segments = [seg(0.0, 1.8, "끝")]
        self.s.add_audio(tone(2.0))
        events = self.s.process(flush=True)
        self.assertEqual(events[0]["type"], "final")
        self.assertEqual(len(self.s._buffer), 0)


class TranslationWorkerTests(unittest.TestCase):
    def collect(self, mt, events, expected):
        out, done = [], threading.Event()

        def emit(e):
            out.append(e)
            if len(out) == expected:
                done.set()

        worker = TranslationWorker(mt, Settings(), emit, ["en", "vi"])
        for e in events:
            worker.submit(e)
        if mt.gate:
            mt.gate.set()
        self.assertTrue(done.wait(2))
        worker.stop()
        return out

    def test_final_translated_with_full_beams_for_each_target(self):
        mt = FakeMT()
        out = self.collect(mt, [{"type": "final", "id": 1, "lang": "ko", "text": "안녕"}], 1)
        self.assertEqual(out[0], {"type": "translation", "id": 1, "final": True, "text": "안녕",
                                  "translations": {"en": "[ko->en] 안녕", "vi": "[ko->vi] 안녕"}})
        self.assertEqual({c[2] for c in mt.calls}, {Settings().mt_beams})

    def test_earlier_finished_lines_are_passed_as_context(self):
        mt = FakeMT()
        events = [
            {"type": "final", "id": 1, "lang": "vi", "text": "Mẹ về rồi đây."},
            {"type": "final", "id": 2, "lang": "vi", "text": "Con ăn cơm chưa?"},
        ]
        self.collect(mt, events, 2)
        # Two targets per line (en, vi): line 1 has no context, line 2 sees line 1.
        self.assertEqual(mt.contexts, [[], [], ["Mẹ về rồi đây."], ["Mẹ về rồi đây."]])

    def test_only_newest_partial_is_translated_and_final_supersedes_it(self):
        mt = FakeMT(gate=threading.Event())  # hold the worker until everything is queued
        events = [
            {"type": "partial", "id": 1, "lang": "en", "text": "Hi"},
            {"type": "partial", "id": 1, "lang": "en", "text": "Hi every"},
            {"type": "final", "id": 1, "lang": "en", "text": "Hi everyone."},
            {"type": "partial", "id": 2, "lang": "en", "text": "Today"},
            {"type": "partial", "id": 2, "lang": "en", "text": "Today I want"},
        ]
        out = self.collect(mt, events, 2)
        self.assertEqual([(e["id"], e["final"], e["text"]) for e in out],
                         [(1, True, "Hi everyone."), (2, False, "Today I want")])


class SentenceSplitTests(unittest.TestCase):
    def test_long_segment_is_cut_at_sentence_ends(self):
        from asr import split_at_sentences

        segs = [seg(0.0, 6.2, "Hi everyone, welcome back. Today I want to show", logprob=-0.3)]
        words = [{"word": w, "start": s, "end": e} for w, s, e in [
            (" Hi", 0.0, 0.2), (" everyone,", 0.2, 0.6), (" welcome", 0.9, 1.3), (" back.", 1.3, 2.8),
            (" Today", 3.0, 3.4), (" I", 3.4, 3.5), (" want", 3.5, 3.8), (" to", 3.8, 3.9), (" show", 3.9, 6.2)]]
        out = split_at_sentences(segs, words)
        self.assertEqual([(s.start, s.end, s.text) for s in out],
                         [(0.0, 2.8, "Hi everyone, welcome back."), (3.0, 6.2, "Today I want to show")])
        self.assertEqual({s.avg_logprob for s in out}, {-0.3})

    def test_japanese_words_join_without_spaces(self):
        from asr import split_at_sentences

        segs = [seg(0.0, 3.0, "こんにちは。元気")]
        words = [{"word": "こんにちは。", "start": 0.0, "end": 1.0}, {"word": "元気", "start": 1.2, "end": 3.0}]
        self.assertEqual([s.text for s in split_at_sentences(segs, words)], ["こんにちは。", "元気"])

    def test_without_words_segments_are_unchanged(self):
        from asr import split_at_sentences

        segs = [seg(0.0, 1.0, "Hi.")]
        self.assertEqual(split_at_sentences(segs, []), segs)


class SentenceCacheTests(unittest.TestCase):
    def test_split_sentences(self):
        from translator import split_sentences
        self.assertEqual(split_sentences("Hi there. How are you? Fine"), ["Hi there.", "How are you?", "Fine"])
        self.assertEqual(split_sentences("こんにちは。元気ですか？はい"), ["こんにちは。", "元気ですか？", "はい"])

    def test_only_new_sentences_reach_the_model(self):
        from translator import _Base

        class Echo(_Base):
            def __init__(self):
                super().__init__(Settings())
                self.batches = []

            def _generate(self, texts, src, tgt, beams):
                self.batches.append(texts)
                return [t.upper() for t in texts]

        mt = Echo()
        self.assertEqual(mt.translate("One. Two", "en", "vi", 1), "ONE. TWO")
        self.assertEqual(mt.translate("One. Two three.", "en", "vi", 1), "ONE. TWO THREE.")
        self.assertEqual(mt.batches, [["One.", "Two"], ["Two three."]])


if __name__ == "__main__":
    unittest.main()
