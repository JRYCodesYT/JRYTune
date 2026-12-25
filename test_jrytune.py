import tempfile
import unittest
from pathlib import Path

import numpy as np

from JRYTune import (
    detect_pitch,
    load_wav,
    note_from_pitch,
    save_wav,
    target_pitch,
    tune,
)


class PitchTests(unittest.TestCase):
    def setUp(self):
        self.rate = 44100
        t = np.arange(3 * self.rate) / self.rate
        self.audio = (0.2 * np.sin(2 * np.pi * 216 * t)).astype(np.float32)

    def test_detection(self):
        self.assertAlmostEqual(
            detect_pitch(self.audio[: self.rate], self.rate), 216, delta=1
        )
        self.assertEqual(note_from_pitch(216), "A3")
        self.assertEqual(target_pitch(216), 220)

    def test_tuning(self):
        corrected = tune(self.audio, self.rate, 1, 0)
        self.assertEqual(len(corrected), len(self.audio))
        self.assertTrue(np.isfinite(corrected).all())
        pitch = detect_pitch(corrected[self.rate : 2 * self.rate], self.rate)
        self.assertAlmostEqual(pitch, 220, delta=2)

    def test_bypass_and_silence(self):
        np.testing.assert_array_equal(tune(self.audio, self.rate, 0), self.audio)
        silence = np.zeros_like(self.audio)
        np.testing.assert_array_equal(tune(silence, self.rate), silence)

    def test_wav_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tone.wav"
            save_wav(path, self.audio, self.rate)
            audio, rate = load_wav(path)
        self.assertEqual(rate, self.rate)
        self.assertEqual(len(audio), len(self.audio))
        np.testing.assert_allclose(audio, self.audio, atol=0.0001)


if __name__ == "__main__":
    unittest.main()
