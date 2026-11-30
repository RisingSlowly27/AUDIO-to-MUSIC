"""
Verification audio synthesizer module.
Generates an audio waveform (sine or triangle) driven strictly by extracted
pitch (f0) and loudness contours, enabling by-ear auditory verification
of voice tracking fidelity.
"""

from pathlib import Path
from typing import Optional, Union
import numpy as np
import soundfile as sf
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

from .extract_features import AudioFeatures


def synthesize_verification_tone(
    features: AudioFeatures,
    sr: int = 16000,
    waveform: str = "triangle",
    total_duration_sec: Optional[float] = None,
    envelope_smoothing_ms: float = 8.0,
    volume_scale: float = 0.85,
) -> np.ndarray:
    """
    Synthesize an audio signal driven strictly by extracted f0 and loudness.

    Features:
    - Continuous phase accumulation to eliminate clicks and phase tears.
    - Smooth linear interpolation from frame rate (~100 fps) to audio rate (16 kHz).
    - Smooth voiced/unvoiced transitions with attack/release envelopes.
    - Sine or triangle waveform generation.

    Parameters
    ----------
    features : AudioFeatures
        Extracted time-series features.
    sr : int, optional
        Target sample rate. Default 16000.
    waveform : str, optional
        'triangle' (default, warm and clear) or 'sine' (pure tone).
    total_duration_sec : float, optional
        Total audio duration. If None, derived from features metadata.
    envelope_smoothing_ms : float, optional
        Smoothing window in ms for amplitude envelope transitions.
    volume_scale : float, optional
        Overall output amplitude gain [0.0 - 1.0]. Default 0.85.

    Returns
    -------
    np.ndarray
        Synthesized audio array in [-1.0, 1.0].
    """
    times = features.times
    n_frames = len(times)

    if n_frames == 0:
        return np.zeros(0, dtype=np.float32)

    # Determine total sample count
    if total_duration_sec is None:
        total_duration_sec = features.metadata.get("duration_seconds", float(times[-1]))
    n_samples = int(np.round(total_duration_sec * sr))
    if n_samples <= 0:
        n_samples = int(np.round(times[-1] * sr))

    sample_times = np.arange(n_samples) / float(sr)

    # Extract f0 and voicing mask
    f0 = np.copy(features.f0_smoothed)
    # Fallback to f0_raw if smoothed is completely NaN
    if np.all(np.isnan(f0)) and not np.all(np.isnan(features.f0_raw)):
        f0 = np.copy(features.f0_raw)

    is_voiced = features.is_voiced & (~np.isnan(f0)) & (f0 > 0)

    # If no voiced frames exist, return quiet silence
    if not np.any(is_voiced):
        return np.zeros(n_samples, dtype=np.float32)

    # For smooth interpolation of f0 across frames, fill unvoiced frames with nearest valid pitch
    f0_interp_source = np.copy(f0)
    valid_indices = np.where(is_voiced)[0]
    valid_times = times[valid_indices]
    valid_pitches = f0[valid_indices]

    # Interpolate f0 onto continuous sample times (using 1D linear interpolation with nearest boundary clamp)
    f0_interpolator = interp1d(
        valid_times,
        valid_pitches,
        kind="linear" if len(valid_times) > 1 else "nearest",
        bounds_error=False,
        fill_value=(valid_pitches[0], valid_pitches[-1]),
    )
    sample_f0 = f0_interpolator(sample_times)
    # Ensure no zero/negative frequency
    sample_f0 = np.clip(sample_f0, 20.0, sr / 2.0 - 100.0)

    # Calculate instantaneous phase via cumulative trapezoidal/forward integration
    # phase[n] = 2 * pi * sum(f0[i] / sr)
    phase = 2.0 * np.pi * np.cumsum(sample_f0) / float(sr)

    # Generate basic oscillator waveform
    waveform = waveform.lower().strip()
    if waveform == "sine":
        raw_osc = np.sin(phase)
    elif waveform == "triangle":
        # 2 / pi * arcsin(sin(phase)) produces a band-friendly symmetric triangle wave
        raw_osc = (2.0 / np.pi) * np.arcsin(np.sin(phase))
    else:
        # Default to triangle
        raw_osc = (2.0 / np.pi) * np.arcsin(np.sin(phase))

    # Construct frame-level amplitude curve
    # Use RMS energy weighted by voicing flag
    rms_weights = np.copy(features.rms)
    # Zero out unvoiced frames
    rms_weights[~is_voiced] = 0.0

    # Interpolate amplitude envelope to audio rate
    rms_interpolator = interp1d(
        times,
        rms_weights,
        kind="linear" if len(times) > 1 else "nearest",
        bounds_error=False,
        fill_value=0.0,
    )
    sample_env = rms_interpolator(sample_times)
    sample_env = np.clip(sample_env, 0.0, None)

    # Apply Gaussian smoothing to amplitude envelope to prevent popping/clicks at onsets/offsets
    smooth_sigma_samples = (envelope_smoothing_ms / 1000.0) * sr
    if smooth_sigma_samples > 1.0:
        sample_env = gaussian_filter1d(sample_env, sigma=smooth_sigma_samples, mode="constant", cval=0.0)

    # Peak-normalize envelope to [0.0, 1.0]
    max_env = np.max(sample_env)
    if max_env > 1e-6:
        sample_env = sample_env / max_env

    # Synthesize tone
    synth = raw_osc * sample_env * volume_scale

    return synth.astype(np.float32)


def save_synthesized_audio(
    output_path: Union[str, Path],
    audio: np.ndarray,
    sr: int = 16000,
) -> Path:
    """Save synthesized verification audio to a WAV file."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    sf.write(str(out), clipped, sr, subtype="PCM_16")
    return out
