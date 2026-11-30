"""
Automated unit and integration tests for Phase 1 Extraction Pipeline.
"""

import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa

from phase1_extraction.preprocess import load_and_preprocess_audio, save_audio, PreprocessResult
from phase1_extraction.extract_features import (
    AudioFeatures,
    extract_audio_features,
    smooth_pitch_contour,
    export_features_to_csv,
    export_features_to_json,
)
from phase1_extraction.synthesizer import synthesize_verification_tone, save_synthesized_audio
from phase1_extraction.visualizer import plot_verification_dashboard


class TestAudioPreprocessing(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path("test_scratch")
        self.test_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = 44100
        # 0.5s silence + 1.0s 440Hz tone + 0.5s silence
        t = np.arange(int(1.0 * self.sample_rate)) / self.sample_rate
        tone = 0.8 * np.sin(2 * np.pi * 440 * t)
        silence = np.zeros(int(0.5 * self.sample_rate))
        audio = np.concatenate([silence, tone, silence])
        self.wav_path = self.test_dir / "test_tone.wav"
        sf.write(str(self.wav_path), audio.astype(np.float32), self.sample_rate)

    def test_load_and_preprocess(self):
        result = load_and_preprocess_audio(self.wav_path, target_sr=16000, top_db=25)
        self.assertIsInstance(result, PreprocessResult)
        self.assertEqual(result.sample_rate, 16000)
        # Should trim leading and trailing silence (approx 1.0s remaining)
        self.assertAlmostEqual(result.duration_sec, 1.0, delta=0.25)
        self.assertLess(result.duration_sec, result.original_duration_sec)
        # Peak normalization check
        self.assertAlmostEqual(float(np.max(np.abs(result.audio))), 0.95, delta=0.01)


class TestFeatureExtraction(unittest.TestCase):
    def setUp(self):
        self.sr = 16000
        # 1-second 440 Hz (A4) test signal
        t = np.arange(int(1.0 * self.sr)) / self.sr
        self.audio = 0.7 * np.sin(2 * np.pi * 440 * t)

    def test_feature_extraction(self):
        features = extract_audio_features(self.audio, sr=self.sr, fmin=100.0, fmax=800.0)
        self.assertIsInstance(features, AudioFeatures)
        self.assertGreater(len(features.times), 0)
        self.assertEqual(len(features.times), len(features.f0_smoothed))
        self.assertEqual(len(features.times), len(features.loudness_db))

        # Check detected pitch is close to 440 Hz
        voiced_f0 = features.f0_smoothed[features.is_voiced]
        self.assertGreater(len(voiced_f0), 10)
        median_pitch = float(np.median(voiced_f0))
        self.assertAlmostEqual(median_pitch, 440.0, delta=5.0)

        # Check detected MIDI note is A4
        valid_notes = [n for n in features.note_names if n]
        self.assertIn("A4", valid_notes)

    def test_pitch_smoothing_octave_glitch_correction(self):
        # Construct synthetic f0 contour with an intentional 1-frame octave doubling glitch
        f0 = np.full(20, 220.0)
        f0[10] = 440.0  # Octave doubling glitch
        is_voiced = np.ones(20, dtype=bool)
        prob = np.ones(20, dtype=float)

        smoothed_f0, _ = smooth_pitch_contour(f0, is_voiced, prob, median_kernel_size=3)
        # The glitch at index 10 should be eliminated back to 220
        self.assertAlmostEqual(smoothed_f0[10], 220.0, delta=2.0)


class TestSynthesizer(unittest.TestCase):
    def test_synthesizer_output(self):
        sr = 16000
        t = np.arange(int(0.8 * sr)) / sr
        audio = 0.6 * np.sin(2 * np.pi * 330 * t)
        features = extract_audio_features(audio, sr=sr)

        synth = synthesize_verification_tone(features, sr=sr, waveform="triangle")
        self.assertIsInstance(synth, np.ndarray)
        self.assertGreater(len(synth), 0)
        # Verify no clipping
        self.assertLessEqual(np.max(np.abs(synth)), 1.0)


if __name__ == "__main__":
    unittest.main()
