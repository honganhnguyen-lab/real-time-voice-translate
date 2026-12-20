"""File transcription tests with a fake ASR and translator (no models): python3 -m unittest test_files"""
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from asr import Segment, Transcription
from config import SAMPLE_RATE, Settings
from files import FileJobs, Job, cut_points


def tone(seconds, level=0.1):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class PieceASR:
    """Returns one segment per piece, naming the piece's length, and records the language it was asked for."""

    def __init__(self):
        self.languages = []

    def transcribe(self, audio, language, allowed, fallback, prompt=""):
        self.languages.append(language)
        dur = len(audio) / SAMPLE_RATE
        return Transcription(language or "ko", 0.9, [Segment(0.5, dur - 0.5, f"piece {dur:.1f}s", -0.2, 0.01, 1.2)])


class ContextMT:
    def __init__(self):
        self.contexts = []

    def translate(self, text, src, tgt, beams=None, context=()):
        self.contexts.append(list(context))
        return f"[{src}->{tgt}] {text}"


class CutPointTests(unittest.TestCase):
    def test_short_audio_is_one_piece(self):
        self.assertEqual(cut_points(tone(12)), [0, 12 * SAMPLE_RATE])

    def test_pieces_are_at_most_30s_and_cut_in_the_quiet_part(self):
        audio = tone(70)
        audio[int(27.0 * SAMPLE_RATE):int(27.4 * SAMPLE_RATE)] = 0  # a pause near the first boundary
        cuts = cut_points(audio)
        self.assertTrue(all(b - a <= 30 * SAMPLE_RATE for a, b in zip(cuts, cuts[1:])))
        self.assertTrue(27.0 <= cuts[1] / SAMPLE_RATE <= 27.4)
        self.assertEqual(cuts[-1], len(audio))


class DecodeTests(unittest.TestCase):
    def test_reads_audio_and_resamples_to_16k_mono(self):
        try:
            import av  # noqa: F401
        except ImportError:
            self.skipTest("PyAV not installed")
        import os
        import tempfile
        import wave

        from files import decode_audio

        stereo_44k = (np.stack([tone(2.0), tone(2.0)], axis=1) * 32767).astype("<i2")  # 2 s at 16 kHz...
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name
        with wave.open(path, "wb") as w:  # ...written as if it were 32 kHz stereo, so it's 1 s long
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(32000)
            w.writeframes(stereo_44k.tobytes())
        try:
            audio = decode_audio(path)
        finally:
            os.remove(path)
        self.assertEqual(audio.dtype, np.float32)
        self.assertAlmostEqual(len(audio) / SAMPLE_RATE, 1.0, delta=0.05)


class FileJobTests(unittest.TestCase):
    def setUp(self):
        self.asr, self.mt = PieceASR(), ContextMT()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.jobs = FileJobs(self.asr, self.mt, Settings(), self.executor)

    def tearDown(self):
        self.executor.shutdown()

    def test_segments_get_file_timestamps_and_language_is_detected_once(self):
        job = Job("talk.mp4", "auto", ["en", "vi"])
        self.jobs._transcribe(job, tone(65))
        self.assertEqual(job.language, "ko")
        self.assertEqual(self.asr.languages[0], None)  # first piece detects
        self.assertTrue(all(lang == "ko" for lang in self.asr.languages[1:]))  # the rest reuse it
        starts = [s["start"] for s in job.segments]
        self.assertEqual(starts, sorted(starts))
        self.assertGreater(job.segments[-1]["start"], 50)
        self.assertEqual(job.progress, 1.0)

    def test_silent_pieces_are_skipped(self):
        job = Job("quiet.wav", "en", ["en"])
        self.jobs._transcribe(job, np.zeros(40 * SAMPLE_RATE, dtype=np.float32))
        self.assertEqual(job.segments, [])
        self.assertEqual(self.asr.languages, [])

    def test_translation_sees_previous_lines(self):
        job = Job("talk.mp4", "ko", ["vi"])
        job.language = "ko"
        job.segments = [{"start": i, "end": i + 1, "text": f"line {i}", "translations": {}} for i in range(5)]
        self.jobs._translate(job)
        self.assertEqual(self.mt.contexts[0], [])
        self.assertEqual(self.mt.contexts[4], ["line 1", "line 2", "line 3"])
        self.assertEqual(job.segments[2]["translations"], {"vi": "[ko->vi] line 2"})


if __name__ == "__main__":
    unittest.main()
