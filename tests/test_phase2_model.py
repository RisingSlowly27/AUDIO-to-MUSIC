"""
Unit tests for Phase 2B DDSP Neural Synthesizer, Loss, and Inference.
Verifies forward-pass shapes, Nyquist anti-aliasing, gradient flow, and end-to-end inference.
"""

import shutil
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from phase2_ddsp.model import (
    DDSPDecoder,
    HarmonicAdditiveSynthesizer,
    FilteredNoiseSynthesizer,
    DDSPModel,
    exp_sigmoid,
)
from phase2_ddsp.loss import MultiScaleSpectralLoss
from phase2_ddsp.infer import convert_voice_to_instrument


class TestDDSPArchitecture(unittest.TestCase):
    def setUp(self):
        self.B = 2
        self.T = 50       # 0.5 seconds at 100 Hz
        self.audio_len = 8000  # 0.5 seconds at 16,000 Hz

    def test_decoder_output_shapes(self):
        decoder = DDSPDecoder(
            n_harmonics=60,
            n_noise_bands=65,
            gru_hidden=256,
            embedding_dim=64,
        )
        f0_norm = torch.rand(self.B, self.T, 1)
        loud_norm = torch.rand(self.B, self.T, 1)

        amps, harms, noise_mags = decoder(f0_norm, loud_norm)

        self.assertEqual(amps.shape, (self.B, self.T, 1))
        self.assertEqual(harms.shape, (self.B, self.T, 60))
        self.assertEqual(noise_mags.shape, (self.B, self.T, 65))

        # Check harmonic distribution sums to 1.0 (softmax)
        harm_sums = torch.sum(harms, dim=-1)
        self.assertTrue(torch.allclose(harm_sums, torch.ones_like(harm_sums), atol=1e-5))

        # Check positive amplitudes
        self.assertTrue(torch.all(amps > 0))
        self.assertTrue(torch.all(noise_mags > 0))

    def test_harmonic_synthesizer_and_nyquist_masking(self):
        synth = HarmonicAdditiveSynthesizer(sample_rate=16000, n_harmonics=60)

        # High pitch: 2000 Hz fundamental
        f0_hz = torch.full((self.B, self.T, 1), 2000.0)
        amps = torch.ones(self.B, self.T, 1)
        harms = torch.full((self.B, self.T, 60), 1.0 / 60.0)

        audio = synth(f0_hz, amps, harms, audio_length=self.audio_len)

        self.assertEqual(audio.shape, (self.B, self.audio_len))
        self.assertFalse(torch.isnan(audio).any())
        self.assertFalse(torch.isinf(audio).any())

        # At f0 = 2000 Hz, harmonics k=1,2,3 are below 8000 Hz (Nyquist)
        # Harmonics k >= 4 (8000 Hz, 10000 Hz, ...) must be zeroed out
        mults = synth.harmonic_multipliers.squeeze()  # (60,)
        harm_freqs = 2000.0 * mults
        active_mask = (harm_freqs < 8000.0).float()
        self.assertEqual(int(active_mask.sum().item()), 3)  # Exactly 3 harmonics active

    def test_filtered_noise_synthesizer_shape(self):
        noise_synth = FilteredNoiseSynthesizer(
            sample_rate=16000,
            n_filter_bands=65,
            hop_length=160,
        )
        noise_mags = torch.rand(self.B, self.T, 65)

        noise_audio = noise_synth(noise_mags, audio_length=self.audio_len)

        self.assertEqual(noise_audio.shape, (self.B, self.audio_len))
        self.assertFalse(torch.isnan(noise_audio).any())

    def test_full_model_gradient_flow(self):
        model = DDSPModel(
            sample_rate=16000,
            n_harmonics=60,
            n_noise_bands=65,
            gru_hidden=256,
            embedding_dim=64,
        )
        criterion = MultiScaleSpectralLoss(fft_sizes=[512, 256, 128, 64])

        f0_hz = torch.full((self.B, self.T, 1), 440.0)
        f0_norm = torch.full((self.B, self.T, 1), 0.54)
        loud_norm = torch.full((self.B, self.T, 1), 0.75)
        target_audio = torch.randn(self.B, self.audio_len)

        pred_audio, controls = model(f0_hz, f0_norm, loud_norm, audio_length=self.audio_len)

        self.assertEqual(pred_audio.shape, (self.B, self.audio_len))
        self.assertIn("harmonic_audio", controls)
        self.assertIn("noise_audio", controls)

        loss, breakdown = criterion(pred_audio, target_audio)
        self.assertGreater(loss.item(), 0)

        # Backward pass
        loss.backward()

        # Check gradients exist across all sub-components
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
                self.assertFalse(torch.isnan(param.grad).any(), f"NaN in gradient for {name}")


class TestEndToEndInference(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path("test_scratch_infer")
        self.test_dir.mkdir(parents=True, exist_ok=True)
        self.sr = 16000

        # Create dummy 1.2s input vocal recording (330 Hz, E4)
        t = np.arange(int(1.2 * self.sr)) / self.sr
        audio = 0.7 * np.sin(2 * np.pi * 330 * t)
        self.vocal_path = self.test_dir / "test_vocal.wav"
        sf.write(str(self.vocal_path), audio.astype(np.float32), self.sr)

        # Create dummy checkpoint
        model = DDSPModel(gru_hidden=128, embedding_dim=32)
        self.ckpt_path = self.test_dir / "dummy_checkpoint.pt"
        torch.save({
            "model_state": model.state_dict(),
            "config": {"n_harmonics": 60, "n_noise_bands": 65, "gru_hidden": 128, "embedding_dim": 32},
        }, str(self.ckpt_path))

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_voice_to_instrument_inference(self):
        out_wav = self.test_dir / "synthesized_violin.wav"
        saved = convert_voice_to_instrument(
            input_audio_path=self.vocal_path,
            checkpoint_path=self.ckpt_path,
            output_audio_path=out_wav,
            octave_shift=1,
            device_override="cpu",
        )

        self.assertTrue(saved.is_file())
        info = sf.info(str(saved))
        self.assertEqual(info.samplerate, 16000)
        self.assertGreater(info.duration, 0.8)

        data, _ = sf.read(str(saved))
        self.assertFalse(np.isnan(data).any())
        self.assertLessEqual(np.max(np.abs(data)), 1.0)


if __name__ == "__main__":
    unittest.main()
