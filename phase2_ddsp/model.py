"""
PyTorch DDSP Neural Synthesizer.
Implements:
- Decoder Network (GRU + MLPs) predicting harmonic amplitude, 60 harmonic weights, and 65 noise bands.
- Differentiable Harmonic Additive Synthesizer with continuous phase integration and Nyquist anti-aliasing.
- Differentiable Filtered Noise Synthesizer with frequency-domain FIR filtering and overlap-add.
"""

import math
from typing import Dict, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def exp_sigmoid(x: torch.Tensor, exponent: float = 2.302585092994046, max_value: float = 2.0, threshold: float = 1e-7) -> torch.Tensor:
    """
    Modified exponential sigmoid activation:
        y = max_value * (sigmoid(x) ** log(10)) + threshold
    Provides logarithmic/perceptual control over amplitude and filter magnitudes.
    """
    return max_value * (torch.sigmoid(x) ** exponent) + threshold


class HarmonicAdditiveSynthesizer(nn.Module):
    """
    Differentiable Harmonic Additive Synthesizer.
    Generates K harmonic sinusoidal oscillators driven by continuous f0 and harmonic distribution.
    Applies Nyquist frequency anti-aliasing masking to prevent aliasing distortion.
    """
    def __init__(self, sample_rate: int = 16000, n_harmonics: int = 60):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_harmonics = n_harmonics
        # Harmonic multipliers [1, 2, ..., K]
        self.register_buffer(
            "harmonic_multipliers",
            torch.arange(1, n_harmonics + 1, dtype=torch.float32).view(1, 1, n_harmonics),
        )

    def forward(
        self,
        f0_hz: torch.Tensor,       # (B, T, 1) in Hz
        amplitudes: torch.Tensor,  # (B, T, 1) global harmonic amplitude
        harmonics: torch.Tensor,   # (B, T, K) normalized harmonic distribution (sums to 1)
        audio_length: int = 64000,
    ) -> torch.Tensor:
        """
        Synthesize audio waveform from frame-rate controls.

        Returns
        -------
        harmonic_audio : torch.Tensor of shape (B, audio_length)
        """
        B, T, _ = f0_hz.shape

        # 1. Linear interpolation from frame rate (100 Hz) to audio rate (16 kHz)
        # Input to interpolate is (B, C, T) -> Output is (B, C, audio_length)
        f0_audio = F.interpolate(
            f0_hz.transpose(1, 2), size=audio_length, mode="linear", align_corners=True
        ).transpose(1, 2)  # (B, audio_length, 1)

        amp_audio = F.interpolate(
            amplitudes.transpose(1, 2), size=audio_length, mode="linear", align_corners=True
        ).transpose(1, 2)  # (B, audio_length, 1)

        harm_audio = F.interpolate(
            harmonics.transpose(1, 2), size=audio_length, mode="linear", align_corners=True
        ).transpose(1, 2)  # (B, audio_length, K)

        # 2. Compute instantaneous harmonic frequencies: f_k[n] = k * f0[n]
        # (B, audio_length, 1) * (1, 1, K) -> (B, audio_length, K)
        harmonic_freqs = f0_audio * self.harmonic_multipliers

        # 3. Continuous instantaneous phase integration via cumulative sum:
        # phi[n] = 2 * pi * cumsum(f0 / sr)
        # Integrating fundamental phase and multiplying by k is exact for harmonic oscillators
        rad_per_sample = (2.0 * math.pi * f0_audio) / float(self.sample_rate)
        fundamental_phase = torch.cumsum(rad_per_sample, dim=1)  # (B, audio_length, 1)
        harmonic_phase = fundamental_phase * self.harmonic_multipliers  # (B, audio_length, K)

        # 4. Anti-Aliasing Nyquist Masking:
        # Zero out any harmonic with frequency >= Nyquist (sample_rate / 2.0 = 8000 Hz)
        nyquist_limit = float(self.sample_rate) / 2.0
        nyquist_mask = (harmonic_freqs < nyquist_limit).float()

        # 5. Generate sinusoidal waves and apply harmonic weights + Nyquist mask
        sine_waves = torch.sin(harmonic_phase)
        weighted_harmonics = harm_audio * sine_waves * nyquist_mask

        # Sum over all K harmonics and scale by global amplitude
        harmonic_sum = torch.sum(weighted_harmonics, dim=-1, keepdim=True)  # (B, audio_length, 1)
        harmonic_audio = (amp_audio * harmonic_sum).squeeze(-1)  # (B, audio_length)

        return harmonic_audio


class FilteredNoiseSynthesizer(nn.Module):
    """
    Differentiable Filtered Noise Synthesizer.
    Convolves uniform white noise with frame-wise frequency-domain FIR filters
    derived from predicted magnitude bands via irfft, Hann windowing, and overlap-add.
    """
    def __init__(
        self,
        sample_rate: int = 16000,
        n_filter_bands: int = 65,
        hop_length: int = 160,
        fir_length: int = 128,
        frame_length: int = 256,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_filter_bands = n_filter_bands
        self.hop_length = hop_length
        self.fir_length = fir_length
        self.frame_length = frame_length

        # Hann windows
        self.register_buffer("fir_window", torch.hann_window(fir_length))
        self.register_buffer("frame_window", torch.hann_window(frame_length))

    def forward(
        self,
        noise_magnitudes: torch.Tensor,  # (B, T, 65)
        audio_length: int = 64000,
    ) -> torch.Tensor:
        """
        Synthesize filtered noise waveform.

        Returns
        -------
        noise_audio : torch.Tensor of shape (B, audio_length)
        """
        B, T, _ = noise_magnitudes.shape
        device = noise_magnitudes.device

        # 1. Inverse real FFT on 65 magnitude bands to obtain 128-point impulse response
        # torch.fft.irfft with n=128 accepts (B, T, 65) and returns (B, T, 128)
        ir_raw = torch.fft.irfft(noise_magnitudes, n=self.fir_length)

        # 2. Circular shift to center impulse response peak at center (fir_length // 2 = 64)
        ir_centered = torch.roll(ir_raw, shifts=self.fir_length // 2, dims=-1)

        # 3. Apply Hann window to smoothly taper FIR filter edges
        ir_windowed = ir_centered * self.fir_window  # (B, T, 128)

        # 4. Generate uniform white noise in [-1.0, 1.0]
        # Frame total length for overlap-add with hop 160 and frame 256
        total_len = (T - 1) * self.hop_length + self.frame_length
        white_noise = (torch.rand(B, total_len, device=device) * 2.0 - 1.0)

        # Unfold noise into overlapping frames: shape (B, T, frame_length)
        noise_frames = white_noise.unfold(dimension=-1, size=self.frame_length, step=self.hop_length)[:, :T, :]

        # 5. Frequency-domain FIR convolution:
        # Zero-pad FIR filter from 128 to frame_length (256) and compute rfft
        H_fir = torch.fft.rfft(ir_windowed, n=self.frame_length)        # (B, T, 129)
        N_fft = torch.fft.rfft(noise_frames, n=self.frame_length)      # (B, T, 129)

        # Multiply in frequency domain and convert back via irfft
        filtered_frames = torch.fft.irfft(N_fft * H_fir, n=self.frame_length)  # (B, T, 256)
        filtered_windowed = filtered_frames * self.frame_window

        # 6. Overlap-Add reconstruction using F.fold
        # F.fold takes (B, kernel_size, num_blocks), output_size=(1, total_len)
        folded = F.fold(
            filtered_windowed.transpose(1, 2),
            output_size=(1, total_len),
            kernel_size=(1, self.frame_length),
            stride=(1, self.hop_length),
        )

        # Normalization window folding to ensure flat unity overlap-add response
        norm_frames = self.frame_window.view(1, self.frame_length, 1).expand(B, self.frame_length, T)
        norm_folded = F.fold(
            norm_frames,
            output_size=(1, total_len),
            kernel_size=(1, self.frame_length),
            stride=(1, self.hop_length),
        )

        # Flatten folded output and clamp/slice to exact target audio length
        reconstructed = (folded / torch.clamp(norm_folded, min=1e-4)).squeeze(1).squeeze(1)
        noise_audio = reconstructed[:, :audio_length]

        # In case total_len < audio_length, pad
        if noise_audio.shape[-1] < audio_length:
            noise_audio = F.pad(noise_audio, (0, audio_length - noise_audio.shape[-1]))

        return noise_audio


class DDSPDecoder(nn.Module):
    """
    Autoregressive/Recurrent DDSP Decoder Network.
    Maps conditioning inputs (f0_norm, loudness_norm) to synthesis parameters:
    - Harmonic Amplitude A(t)
    - Harmonic Distribution c_k(t)
    - Filtered Noise Magnitudes H(t)
    """
    def __init__(
        self,
        n_harmonics: int = 60,
        n_noise_bands: int = 65,
        gru_hidden: int = 512,
        embedding_dim: int = 128,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.n_harmonics = n_harmonics
        self.n_noise_bands = n_noise_bands

        # Feature Encoders for f0 and loudness
        self.f0_mlp = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.LeakyReLU(0.2),
        )

        self.loudness_mlp = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.LeakyReLU(0.2),
        )

        # Joint projection
        combined_dim = embedding_dim * 2
        self.dense_in = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
        )

        # Recurrent Core
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=gru_hidden // (2 if bidirectional else 1),
            batch_first=True,
            num_layers=1,
            bidirectional=bidirectional,
        )

        # Post-GRU processing MLP
        self.post_gru = nn.Sequential(
            nn.Linear(gru_hidden, gru_hidden),
            nn.LayerNorm(gru_hidden),
            nn.LeakyReLU(0.2),
        )

        # Output Projection Heads
        self.amp_head = nn.Linear(gru_hidden, 1)
        self.harm_head = nn.Linear(gru_hidden, n_harmonics)
        self.noise_head = nn.Linear(gru_hidden, n_noise_bands)

    def forward(
        self,
        f0_norm: torch.Tensor,        # (B, T, 1) in [0, 1]
        loudness_norm: torch.Tensor,  # (B, T, 1) in [0, 1]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        amplitudes : torch.Tensor of shape (B, T, 1)
        harmonics  : torch.Tensor of shape (B, T, 60), softmax normalized
        noise_mags : torch.Tensor of shape (B, T, 65)
        """
        # Embed conditioning features
        f0_emb = self.f0_mlp(f0_norm)
        loud_emb = self.loudness_mlp(loudness_norm)

        # Concatenate and project
        joint = torch.cat([f0_emb, loud_emb], dim=-1)
        x = self.dense_in(joint)

        # Recurrent Core
        gru_out, _ = self.gru(x)
        features = self.post_gru(gru_out)

        # 1. Global Harmonic Amplitude: exp_sigmoid(x)
        amplitudes = exp_sigmoid(self.amp_head(features))

        # 2. Harmonic Distribution: softmax normalized over K harmonics
        harmonics = F.softmax(self.harm_head(features), dim=-1)

        # 3. Filtered Noise Magnitudes: exp_sigmoid(x)
        noise_mags = exp_sigmoid(self.noise_head(features))

        return amplitudes, harmonics, noise_mags


class DDSPModel(nn.Module):
    """
    End-to-End DDSP Neural Synthesizer.
    Combines DDSPDecoder, HarmonicAdditiveSynthesizer, and FilteredNoiseSynthesizer.
    """
    def __init__(
        self,
        sample_rate: int = 16000,
        n_harmonics: int = 60,
        n_noise_bands: int = 65,
        gru_hidden: int = 512,
        embedding_dim: int = 128,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.sample_rate = sample_rate

        self.decoder = DDSPDecoder(
            n_harmonics=n_harmonics,
            n_noise_bands=n_noise_bands,
            gru_hidden=gru_hidden,
            embedding_dim=embedding_dim,
            bidirectional=bidirectional,
        )

        self.harmonic_synth = HarmonicAdditiveSynthesizer(
            sample_rate=sample_rate,
            n_harmonics=n_harmonics,
        )

        self.noise_synth = FilteredNoiseSynthesizer(
            sample_rate=sample_rate,
            n_filter_bands=n_noise_bands,
            hop_length=160,
        )

    def forward(
        self,
        f0_hz: torch.Tensor,
        f0_norm: torch.Tensor,
        loudness_norm: torch.Tensor,
        audio_length: int = 64000,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward synthesis pass.

        Parameters
        ----------
        f0_hz : torch.Tensor of shape (B, T, 1)
        f0_norm : torch.Tensor of shape (B, T, 1)
        loudness_norm : torch.Tensor of shape (B, T, 1)
        audio_length : int (default 64,000 samples = 4.0s @ 16 kHz)

        Returns
        -------
        audio : torch.Tensor of shape (B, audio_length)
        controls : Dict of predicted intermediate control signals
        """
        # Predict synthesis controls
        amplitudes, harmonics, noise_mags = self.decoder(f0_norm, loudness_norm)

        # Synthesize harmonic component
        harmonic_audio = self.harmonic_synth(
            f0_hz=f0_hz,
            amplitudes=amplitudes,
            harmonics=harmonics,
            audio_length=audio_length,
        )

        # Synthesize noise component
        noise_audio = self.noise_synth(
            noise_magnitudes=noise_mags,
            audio_length=audio_length,
        )

        # Final audio output
        total_audio = harmonic_audio + noise_audio

        controls = {
            "amplitudes": amplitudes,
            "harmonics": harmonics,
            "noise_mags": noise_mags,
            "harmonic_audio": harmonic_audio,
            "noise_audio": noise_audio,
        }

        return total_audio, controls
