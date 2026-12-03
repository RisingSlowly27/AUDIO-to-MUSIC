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


def _decode_audio_with_pyav(path: Path, target_sr: int) -> Tuple[np.ndarray, int, int, float]:
    """Decode arbitrary audio/container formats (.aac, .m4a, .opus, .mp4, .wma, etc.) via PyAV."""
    import av

    chunks = []
    orig_sr = target_sr
    orig_duration = 0.0

    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in file: {path.name}")

        stream = audio_streams[0]
        orig_sr = int(stream.rate or target_sr)
        if stream.duration is not None and stream.time_base is not None:
            orig_duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            orig_duration = float(container.duration) / 1_000_000.0

        resampler = av.audio.resampler.AudioResampler(
            format="flt",
            layout="mono",
            rate=target_sr,
        )

        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                chunks.append(out_frame.to_ndarray().reshape(-1))

        # Flush buffered samples
        for out_frame in resampler.resample(None):
            chunks.append(out_frame.to_ndarray().reshape(-1))

    if not chunks:
        raise ValueError(f"Decoded 0 audio samples from: {path.name}")

    y = np.concatenate(chunks).astype(np.float32)
    if orig_duration <= 0.0:
        orig_duration = float(len(y)) / float(target_sr)
    return y, target_sr, orig_sr, orig_duration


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

    # Inspect original sample rate & decode via soundfile/librosa, falling back to PyAV for .aac/.m4a/.opus/.mp4/etc.
    try:
        orig_info = sf.info(str(path))
        orig_sr = orig_info.samplerate
        orig_duration = orig_info.duration
        y, sr = librosa.load(str(path), sr=target_sr, mono=True)
    except Exception:
        y, sr, orig_sr, orig_duration = _decode_audio_with_pyav(path, target_sr)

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
