"""
Audio utility functions for Phase 2 DDSP dataset preparation:
- Multi-format audio loading & resampling
- Overlapping window slicing
- Pitch-shift data augmentation (-2 and +2 semitones)
- A-weighted and RMS frame loudness computation
"""

from pathlib import Path
from typing import List, Tuple, Union
import numpy as np
import librosa


def load_and_normalize_audio(
    file_path: Union[str, Path],
    target_sr: int = 16000,
    peak_norm: float = 0.95,
) -> Tuple[np.ndarray, int]:
    """
    Load an audio file in mono, resample to target_sr (16 kHz),
    and peak-normalize amplitude.

    Parameters
    ----------
    file_path : str or Path
        Path to audio file (.wav, .mp3, .flac, etc.).
    target_sr : int, optional
        Sampling rate in Hz (default 16,000).
    peak_norm : float, optional
        Target peak magnitude (default 0.95).

    Returns
    -------
    audio : np.ndarray
        Mono float32 array normalized to [-peak_norm, peak_norm].
    sr : int
        Sample rate (target_sr).
    """
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # librosa.load handles wav, mp3, flac, ogg and downmixes to mono
    y, sr = librosa.load(str(path), sr=target_sr, mono=True)

    # Peak normalization
    max_amp = float(np.max(np.abs(y)))
    if max_amp > 1e-6:
        y = (y / max_amp) * peak_norm

    return y.astype(np.float32), sr


def slice_audio_chunks(
    audio: np.ndarray,
    sr: int = 16000,
    chunk_sec: float = 4.0,
    hop_sec: float = 2.0,
) -> List[np.ndarray]:
    """
    Slice continuous audio into overlapping fixed-duration windows.

    Parameters
    ----------
    audio : np.ndarray
        Continuous 1D audio waveform.
    sr : int
        Sample rate in Hz.
    chunk_sec : float
        Window length in seconds (default 4.0s = 64,000 samples).
    hop_sec : float
        Hop size in seconds (default 2.0s = 32,000 samples, 50% overlap).

    Returns
    -------
    List[np.ndarray]
        List of 1D float32 chunks, each of length int(chunk_sec * sr).
    """
    chunk_samples = int(round(chunk_sec * sr))
    hop_samples = int(round(hop_sec * sr))

    if len(audio) < chunk_samples:
        return []

    chunks = []
    total_samples = len(audio)
    for start in range(0, total_samples - chunk_samples + 1, hop_samples):
        chunk = audio[start : start + chunk_samples]
        if len(chunk) == chunk_samples:
            chunks.append(chunk.astype(np.float32))

    return chunks


def augment_pitch_shift(
    audio: np.ndarray,
    sr: int = 16000,
    n_steps: Tuple[float, ...] = (-2.0, 2.0),
) -> List[Tuple[float, np.ndarray]]:
    """
    Generate pitch-shifted variants of an audio waveform.

    Parameters
    ----------
    audio : np.ndarray
        Source audio signal.
    sr : int
        Sample rate in Hz.
    n_steps : tuple of float
        Semitone shifts to generate (e.g. -2.0, +2.0).

    Returns
    -------
    List[Tuple[float, np.ndarray]]
        List of (semitone_shift, augmented_audio) pairs.
    """
    augmented = []
    for step in n_steps:
        shifted = librosa.effects.pitch_shift(
            y=audio,
            sr=sr,
            n_steps=step,
        )
        # Ensure peak normalization on shifted variant
        max_amp = float(np.max(np.abs(shifted)))
        if max_amp > 1e-6:
            shifted = (shifted / max_amp) * 0.95
        augmented.append((step, shifted.astype(np.float32)))
    return augmented


def compute_loudness_db(
    audio: np.ndarray,
    sr: int = 16000,
    n_fft: int = 2048,
    hop_length: int = 160,
    target_frames: int = 400,
    use_a_weighting: bool = True,
) -> np.ndarray:
    """
    Compute frame-by-frame loudness in decibels (A-weighted or log-RMS)
    at exactly `target_frames` resolution (100 Hz frame rate).

    Parameters
    ----------
    audio : np.ndarray
        Audio signal chunk (e.g. 64,000 samples).
    sr : int
        Sampling rate in Hz (16,000).
    n_fft : int
        FFT window length.
    hop_length : int
        Hop length in samples (160 samples = 10ms = 100 Hz).
    target_frames : int
        Expected output frame count (400 frames for 4.0s).
    use_a_weighting : bool
        If True, applies ITU-R 468 / IEC 61672 A-weighting curve across frequencies.

    Returns
    -------
    loudness_db : np.ndarray
        Array of shape (target_frames, 1), float32, in decibels.
    """
    if use_a_weighting:
        # Compute magnitude spectrogram
        stft = np.abs(librosa.stft(y=audio, n_fft=n_fft, hop_length=hop_length, center=True))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

        # Apply A-weighting curve across frequency bins
        a_weights = librosa.A_weighting(freqs)
        # Reshape for broadcasting: (n_bins, 1)
        a_weights = a_weights[:, np.newaxis]

        # Weight power spectrum
        weighted_power = (stft ** 2) * (10.0 ** (a_weights / 10.0))
        mean_power = np.mean(weighted_power, axis=0)

        # Convert to decibels relative to reference (max power)
        loudness_db = 10.0 * np.log10(np.maximum(mean_power, 1e-12))
        # Normalize relative to reference 0 dB peak floor
        peak = np.max(loudness_db) if len(loudness_db) > 0 else 0.0
        loudness_db = loudness_db - peak
    else:
        # Standard RMS in dB
        rms = librosa.feature.rms(y=audio, frame_length=n_fft, hop_length=hop_length, center=True)[0]
        loudness_db = librosa.amplitude_to_db(rms, ref=np.max, top_db=80.0)

    # Clamp to [-80.0, 0.0]
    loudness_db = np.clip(loudness_db, -80.0, 0.0)

    # Enforce exact target_frames length (400 frames)
    if len(loudness_db) < target_frames:
        pad_width = target_frames - len(loudness_db)
        loudness_db = np.pad(loudness_db, (0, pad_width), mode="edge")
    elif len(loudness_db) > target_frames:
        loudness_db = loudness_db[:target_frames]

    return loudness_db.reshape(target_frames, 1).astype(np.float32)
