"""
Unit and integration tests for Phase 2A DDSP Dataset Preparation Pipeline.
"""

import unittest
from pathlib import Path
import numpy as np
import soundfile as sf

from phase2_ddsp.audio_utils import (
    load_and_normalize_audio,
    slice_audio_chunks,
    augment_pitch_shift,
    compute_loudness_db,
)
from phase2_ddsp.dataset import (
    AudioChunk,
    compute_ml_normalized_features,
    save_sharded_dataset,
    verify_processed_dataset,
)


class TestPhase2AudioUtils(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path("test_scratch_p2")
        self.test_dir.mkdir(parents=True, exist_ok=True)
        self.sr = 16000

        # Create a 7.0 second synthetic audio file (sine wave at 440 Hz)
        t = np.arange(int(7.0 * self.sr)) / self.sr
        audio = 0.8 * np.sin(2 * np.pi * 440 * t)
        self.wav_path = self.test_dir / "test_audio_7s.wav"
        sf.write(str(self.wav_path), audio.astype(np.float32), self.sr)

    def tearDown(self):
        import shutil
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_load_and_normalize(self):
        audio, sr = load_and_normalize_audio(self.wav_path, target_sr=16000)
        self.assertEqual(sr, 16000)
        self.assertAlmostEqual(float(np.max(np.abs(audio))), 0.95, delta=0.01)

    def test_slice_audio_chunks(self):
        # 7.0 seconds with 4.0s window and 2.0s hop -> starts at 0.0s and 2.0s = 2 chunks
        audio = np.zeros(int(7.0 * 16000), dtype=np.float32)
        chunks = slice_audio_chunks(audio, sr=16000, chunk_sec=4.0, hop_sec=2.0)
        self.assertEqual(len(chunks), 2)
        for c in chunks:
            self.assertEqual(len(c), 64000)

    def test_augment_pitch_shift(self):
        t = np.arange(int(4.0 * self.sr)) / self.sr
        audio = 0.8 * np.sin(2 * np.pi * 440 * t)
        augmented = augment_pitch_shift(audio, sr=self.sr, n_steps=(-2.0, 2.0))
        self.assertEqual(len(augmented), 2)
        self.assertEqual(augmented[0][0], -2.0)
        self.assertEqual(augmented[1][0], 2.0)
        self.assertEqual(len(augmented[0][1]), 64000)

    def test_compute_loudness_db(self):
        audio = np.random.normal(0, 0.1, 64000).astype(np.float32)
        loudness = compute_loudness_db(audio, sr=16000, target_frames=400)
        self.assertEqual(loudness.shape, (400, 1))
        self.assertFalse(np.isnan(loudness).any())
        self.assertTrue(np.all(loudness <= 0.0))
        self.assertTrue(np.all(loudness >= -80.0))


class TestFeatureNormalization(unittest.TestCase):
    def test_ml_normalization_formula(self):
        # Test f0 = 440 Hz (MIDI 69) -> 69 / 127 = 0.5433
        f0 = np.array([440.0, 0.0])  # 440 Hz voiced, 0 Hz unvoiced
        prob = np.array([1.0, 0.0])
        loud = np.array([-20.0, -80.0])

        f0_clean, f0_norm, loud_db, loud_norm, p = compute_ml_normalized_features(
            f0_hz=f0,
            voicing_prob=prob,
            loudness_db=loud,
            target_frames=2,
        )

        # 440 Hz -> MIDI 69
        expected_f0_norm = 69.0 / 127.0
        self.assertAlmostEqual(float(f0_norm[0, 0]), expected_f0_norm, delta=0.001)
        # Unvoiced -> 0.0
        self.assertEqual(float(f0_norm[1, 0]), 0.0)

        # -20 dB -> (-20 + 80) / 80 = 60 / 80 = 0.75
        self.assertAlmostEqual(float(loud_norm[0, 0]), 0.75, delta=0.001)
        # -80 dB -> (-80 + 80) / 80 = 0.0
        self.assertAlmostEqual(float(loud_norm[1, 0]), 0.0, delta=0.001)


if __name__ == "__main__":
    unittest.main()
