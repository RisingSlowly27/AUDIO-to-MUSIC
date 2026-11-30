"""
Audio loading and preprocessing module.
Handles multi-format audio loading (.wav, .mp3, .ogg, etc.), mono conversion,
resampling to 16kHz, and trimming leading/trailing silence.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
import librosa
import soundfile as sf


@dataclass
class PreprocessResult:
    """Structured container for preprocessed audio data and metadata."""
    audio: np.ndarray             # Preprocessed mono audio signal (-1.0 to 1.0)
    sample_rate: int              # Target sample rate (Hz), default 16000
    duration_sec: float           # Duration of preprocessed audio in seconds
    original_sr: int              # Original sample rate of the input file
    original_duration_sec: float  # Original duration before silence trimming
    trim_start_sec: float         # Start time of trimmed segment in original audio
    trim_end_sec: float           # End time of trimmed segment in original audio
    file_path: Path               # Resolved path of source file


def load_and_preprocess_audio(
    audio_path: Union[str, Path],
    target_sr: int = 16000,
    top_db: float = 30.0,
    frame_length: int = 2048,
    hop_length: int = 512,
    normalize: bool = True,
) -> PreprocessResult:
    """
    Load an audio file, convert to mono, resample to target_sr (16kHz),
    and trim leading/trailing silence.

    Parameters
    ----------
    audio_path : str or Path
        Path to the input audio file (.wav, .mp3, .ogg, .flac, etc.).
    target_sr : int, optional
        Target sample rate in Hz. Default is 16000 (16 kHz).
    top_db : float, optional
        The threshold (in decibels) below reference to consider as silence.
        Default is 30.0 dB.
    frame_length : int, optional
        The number of samples per analysis frame for silence detection.
    hop_length : int, optional
        The number of samples between analysis frames for silence detection.
    normalize : bool, optional
        Whether to peak-normalize the audio to [-0.95, 0.95]. Default is True.

    Returns
    -------
    PreprocessResult
        Container holding preprocessed audio array and metadata.
    """
    path = Path(audio_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # Inspect original sample rate and duration without full resampled load first
    try:
        orig_info = sf.info(str(path))
        orig_sr = orig_info.samplerate
        orig_duration = orig_info.duration
    except Exception:
        # Fallback if soundfile info fails (e.g. for certain mp3/ogg streams)
        orig_sr = target_sr
        orig_duration = 0.0

    # librosa.load converts to mono by default (averaging channels) and resamples to target_sr
    y, sr = librosa.load(str(path), sr=target_sr, mono=True)
    if orig_duration == 0.0:
        orig_duration = float(len(y)) / float(sr)

    # Trim leading and trailing silence
    # librosa.effects.trim returns (trimmed_y, (start_idx, end_idx))
    y_trimmed, index = librosa.effects.trim(
        y,
        top_db=top_db,
        frame_length=frame_length,
        hop_length=hop_length,
    )

    # In rare cases of complete silence, y_trimmed could be empty; fallback to short silence
    if len(y_trimmed) == 0:
        y_trimmed = y
        start_sample, end_sample = 0, len(y)
    else:
        start_sample, end_sample = int(index[0]), int(index[1])

    trim_start_sec = float(start_sample) / float(sr)
    trim_end_sec = float(end_sample) / float(sr)

    # Peak normalization to prevent clipping and provide consistent dynamic range
    if normalize:
        peak = np.max(np.abs(y_trimmed))
        if peak > 1e-6:
            y_trimmed = (y_trimmed / peak) * 0.95

    duration_sec = float(len(y_trimmed)) / float(sr)

    return PreprocessResult(
        audio=y_trimmed.astype(np.float32),
        sample_rate=sr,
        duration_sec=duration_sec,
        original_sr=orig_sr,
        original_duration_sec=orig_duration,
        trim_start_sec=trim_start_sec,
        trim_end_sec=trim_end_sec,
        file_path=path,
    )


def save_audio(
    output_path: Union[str, Path],
    audio: np.ndarray,
    sample_rate: int = 16000,
    subtype: str = "PCM_16",
) -> Path:
    """
    Save audio waveform to a WAV file.

    Parameters
    ----------
    output_path : str or Path
        Target file path.
    audio : np.ndarray
        Audio signal array (-1.0 to 1.0).
    sample_rate : int, optional
        Sampling rate. Default is 16000.
    subtype : str, optional
        PCM subtype for soundfile. Default is 'PCM_16'.

    Returns
    -------
    Path
        Resolved saved path.
    """
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Clip to avoid numeric overflow
    clipped = np.clip(audio, -1.0, 1.0)
    sf.write(str(out), clipped, sample_rate, subtype=subtype)
    return out
