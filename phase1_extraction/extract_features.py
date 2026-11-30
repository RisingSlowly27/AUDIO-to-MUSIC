"""
Audio feature extraction module.
Uses librosa.pyin for pitch tracking and librosa.feature.rms for loudness dynamics.
Improves pitch contour stability with octave jump correction and median filtering,
and exports structured features to CSV and JSON formats.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import numpy as np
import pandas as pd
import librosa
from scipy.ndimage import median_filter


@dataclass
class AudioFeatures:
    """Container for time-series audio features and metadata."""
    times: np.ndarray             # Time in seconds for each frame
    f0_raw: np.ndarray            # Raw fundamental frequency in Hz (NaN for unvoiced)
    f0_smoothed: np.ndarray       # Smoothed f0 in Hz (NaN for unvoiced)
    is_voiced: np.ndarray         # Boolean array indicating voiced frames
    voicing_prob: np.ndarray      # Voicing probability confidence [0.0 - 1.0]
    rms: np.ndarray               # Root Mean Square energy per frame
    loudness_db: np.ndarray       # Loudness in decibels (relative to peak)
    midi_notes: np.ndarray        # Fractional MIDI note numbers (NaN for unvoiced)
    note_names: List[str]         # Musical note names (e.g., 'C4', 'A#3', or '' if unvoiced)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert extracted features to a pandas DataFrame."""
        return pd.DataFrame({
            "timestamp_s": np.round(self.times, 4),
            "f0_raw_hz": np.where(np.isnan(self.f0_raw), None, np.round(self.f0_raw, 2)),
            "f0_smoothed_hz": np.where(np.isnan(self.f0_smoothed), None, np.round(self.f0_smoothed, 2)),
            "midi_note": np.where(np.isnan(self.midi_notes), None, np.round(self.midi_notes, 2)),
            "note_name": self.note_names,
            "voicing_prob": np.round(self.voicing_prob, 4),
            "is_voiced": self.is_voiced.astype(bool),
            "loudness_db": np.round(self.loudness_db, 2),
            "rms": np.round(self.rms, 6),
        })

    def to_dict(self) -> Dict[str, Any]:
        """Convert features and metadata into a JSON-serializable dictionary."""
        df = self.to_dataframe()
        records = df.to_dict(orient="records")
        return {
            "metadata": self.metadata,
            "frame_count": len(self.times),
            "frames": records,
        }

    def export_csv(self, file_path: Union[str, Path]) -> Path:
        """Export features table to CSV format."""
        out = Path(file_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(str(out), index=False)
        return out

    def export_json(self, file_path: Union[str, Path], indent: int = 2) -> Path:
        """Export structured features to JSON format."""
        out = Path(file_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=indent, default=float)
        return out


def smooth_pitch_contour(
    f0: np.ndarray,
    is_voiced: np.ndarray,
    voicing_prob: np.ndarray,
    min_prob_threshold: float = 0.35,
    max_gap_interpolation_frames: int = 3,
    median_kernel_size: int = 3,
    octave_tolerance_semitones: float = 1.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Smooth out pitch tracking glitches, octave jumps, and isolated dropouts
    without losing legitimate note transitions.

    Pipeline:
    1. Filter out low-confidence voiced frames and single-frame isolated noise bursts.
    2. Fill short unvoiced gaps (micro-dropouts <= 3 frames, ~30ms) between similar pitches.
    3. Detect and correct temporary octave jumps (octave doubling/halving).
    4. Apply edge-preserving median filtering on voiced segments to remove impulse glitches.

    Parameters
    ----------
    f0 : np.ndarray
        Raw f0 array from pitch tracker (Hz), containing NaN for unvoiced frames.
    is_voiced : np.ndarray
        Boolean array for voiced frames.
    voicing_prob : np.ndarray
        Voicing probability array.
    min_prob_threshold : float
        Minimum probability to consider a frame truly voiced.
    max_gap_interpolation_frames : int
        Maximum consecutive unvoiced frames inside a voiced segment to interpolate.
    median_kernel_size : int
        Kernel size for median filtering (must be odd).
    octave_tolerance_semitones : float
        Tolerance window around 12 semitones to identify octave errors.

    Returns
    -------
    f0_smoothed : np.ndarray
        Smoothed fundamental frequencies (Hz) with NaNs for unvoiced frames.
    is_voiced_updated : np.ndarray
        Refined boolean voicing flags.
    """
    n_frames = len(f0)
    f0_work = np.copy(f0)
    voiced_mask = np.copy(is_voiced)

    # 1. Enforce minimum probability threshold
    voiced_mask[voicing_prob < min_prob_threshold] = False
    f0_work[~voiced_mask] = np.nan

    # Suppress isolated single voiced frames (likely breath/clicks)
    for i in range(1, n_frames - 1):
        if voiced_mask[i] and not voiced_mask[i - 1] and not voiced_mask[i + 1]:
            voiced_mask[i] = False
            f0_work[i] = np.nan

    # 2. Bridge small micro-dropouts (e.g. 1-3 unvoiced frames within continuous voicing)
    i = 0
    while i < n_frames:
        if not voiced_mask[i]:
            gap_start = i
            while i < n_frames and not voiced_mask[i]:
                i += 1
            gap_end = i
            gap_len = gap_end - gap_start

            # Check if bordered by valid voiced frames
            if gap_start > 0 and gap_end < n_frames and gap_len <= max_gap_interpolation_frames:
                left_f0 = f0_work[gap_start - 1]
                right_f0 = f0_work[gap_end]
                if not np.isnan(left_f0) and not np.isnan(right_f0):
                    # Check pitch difference across gap (within 5 semitones)
                    diff_semitones = abs(12.0 * np.log2(right_f0 / left_f0))
                    if diff_semitones <= 5.0:
                        interp_f0 = np.linspace(left_f0, right_f0, gap_len + 2)[1:-1]
                        f0_work[gap_start:gap_end] = interp_f0
                        voiced_mask[gap_start:gap_end] = True
        else:
            i += 1

    # 3. Detect and correct octave jump glitches (octave doubling/halving for 1-2 frames)
    # Convert voiced f0 to fractional semitones relative to A4 (440 Hz)
    for i in range(1, n_frames - 1):
        if voiced_mask[i - 1] and voiced_mask[i] and voiced_mask[i + 1]:
            prev_f = f0_work[i - 1]
            curr_f = f0_work[i]
            next_f = f0_work[i + 1]

            if curr_f > 0 and prev_f > 0 and next_f > 0:
                jump_left = 12.0 * np.log2(curr_f / prev_f)
                jump_right = 12.0 * np.log2(next_f / curr_f)
                neighbor_diff = abs(12.0 * np.log2(next_f / prev_f))

                # If neighbors are close to each other (<= 3 semitones)
                # but current frame jumped by approx +12 semitones (octave doubling)
                if neighbor_diff <= 3.0:
                    if abs(jump_left - 12.0) <= octave_tolerance_semitones and abs(jump_right + 12.0) <= octave_tolerance_semitones:
                        f0_work[i] = curr_f * 0.5
                    elif abs(jump_left + 12.0) <= octave_tolerance_semitones and abs(jump_right - 12.0) <= octave_tolerance_semitones:
                        f0_work[i] = curr_f * 2.0

    # Also handle 2-frame octave jumps
    for i in range(1, n_frames - 2):
        if voiced_mask[i - 1] and voiced_mask[i] and voiced_mask[i + 1] and voiced_mask[i + 2]:
            prev_f = f0_work[i - 1]
            c1_f = f0_work[i]
            c2_f = f0_work[i + 1]
            next_f = f0_work[i + 2]

            if min(prev_f, c1_f, c2_f, next_f) > 0:
                neighbor_diff = abs(12.0 * np.log2(next_f / prev_f))
                mid_diff = abs(12.0 * np.log2(c2_f / c1_f))
                if neighbor_diff <= 3.0 and mid_diff <= 2.0:
                    jump1 = 12.0 * np.log2(c1_f / prev_f)
                    if abs(jump1 - 12.0) <= octave_tolerance_semitones:
                        f0_work[i] = c1_f * 0.5
                        f0_work[i + 1] = c2_f * 0.5
                    elif abs(jump1 + 12.0) <= octave_tolerance_semitones:
                        f0_work[i] = c1_f * 2.0
                        f0_work[i + 1] = c2_f * 2.0

    # 4. Edge-preserving median filtering along contiguous voiced segments
    # Median filter removes impulse glitches while preserving sharp note step transitions!
    f0_smoothed = np.copy(f0_work)
    if median_kernel_size > 1 and median_kernel_size % 2 == 1:
        # Find contiguous voiced islands
        idx = 0
        while idx < n_frames:
            if voiced_mask[idx]:
                start_v = idx
                while idx < n_frames and voiced_mask[idx]:
                    idx += 1
                end_v = idx
                seg_len = end_v - start_v
                if seg_len >= median_kernel_size:
                    segment = f0_work[start_v:end_v]
                    filtered = median_filter(segment, size=median_kernel_size, mode="nearest")
                    f0_smoothed[start_v:end_v] = filtered
            else:
                idx += 1

    f0_smoothed[~voiced_mask] = np.nan
    return f0_smoothed, voiced_mask


def extract_audio_features(
    audio: np.ndarray,
    sr: int = 16000,
    hop_length: int = 160,      # 10 ms at 16 kHz
    frame_length: int = 2048,
    fmin: float = 65.0,          # ~C2
    fmax: float = 1100.0,        # ~C6
    smooth_pitch: bool = True,
    median_kernel_size: int = 3,
    audio_path: Optional[Union[str, Path]] = None,
) -> AudioFeatures:
    """
    Extract frame-by-frame fundamental frequency, voicing probability,
    MIDI note equivalents, and loudness (RMS & dB) from an audio signal.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal at sample rate `sr`.
    sr : int, optional
        Sample rate. Default 16000.
    hop_length : int, optional
        Hop length in samples. Default 160 (10ms frame step at 16kHz).
    frame_length : int, optional
        Analysis frame length in samples. Default 2048.
    fmin : float, optional
        Minimum detectable frequency in Hz. Default 65.0 (~C2).
    fmax : float, optional
        Maximum detectable frequency in Hz. Default 1100.0 (~C6).
    smooth_pitch : bool, optional
        Whether to apply octave jump and glitch filtering. Default True.
    median_kernel_size : int, optional
        Median filter size for pitch smoothing. Default 3.
    audio_path : str or Path, optional
        Optional path for provenance metadata.

    Returns
    -------
    AudioFeatures
        Extracted features container.
    """
    # 1. Pitch Tracking using librosa.pyin
    f0_raw, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
        fill_na=np.nan,
    )

    # 2. Loudness Extraction using librosa.feature.rms
    rms_raw = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length,
    )[0]

    # Align array lengths if pyin and rms differ slightly in frame count
    min_len = min(len(f0_raw), len(rms_raw), len(voiced_probs))
    f0_raw = f0_raw[:min_len]
    voiced_flag = voiced_flag[:min_len]
    voiced_probs = voiced_probs[:min_len]
    rms = rms_raw[:min_len]

    # Calculate frame timestamps (in seconds)
    times = librosa.times_like(f0_raw, sr=sr, hop_length=hop_length)

    # Convert RMS to relative loudness in dB (clamped at -80 dB)
    loudness_db = librosa.amplitude_to_db(rms, ref=np.max, top_db=80.0)

    # 3. Pitch Smoothing & Glitch Elimination
    if smooth_pitch:
        f0_smoothed, is_voiced = smooth_pitch_contour(
            f0_raw,
            voiced_flag,
            voiced_probs,
            median_kernel_size=median_kernel_size,
        )
    else:
        f0_smoothed = np.copy(f0_raw)
        is_voiced = np.copy(voiced_flag)

    # 4. MIDI Note Calculation & Note Names
    # Convert Hz to MIDI notes
    midi_notes = np.full(min_len, np.nan, dtype=np.float64)
    note_names: List[str] = [""] * min_len

    valid_pitch_mask = is_voiced & (~np.isnan(f0_smoothed)) & (f0_smoothed > 0)
    if np.any(valid_pitch_mask):
        valid_f0 = f0_smoothed[valid_pitch_mask]
        valid_midi = librosa.hz_to_midi(valid_f0)
        midi_notes[valid_pitch_mask] = valid_midi

        for idx, m in zip(np.where(valid_pitch_mask)[0], valid_midi):
            round_midi = int(round(float(m)))
            # Clamp to standard MIDI note range [0, 127]
            round_midi = max(0, min(127, round_midi))
            note_names[idx] = librosa.midi_to_note(round_midi, unicode=False)

    metadata = {
        "audio_file": str(audio_path) if audio_path else "in_memory",
        "sample_rate": sr,
        "hop_length": hop_length,
        "frame_length": frame_length,
        "duration_seconds": float(len(audio)) / float(sr),
        "frame_count": min_len,
        "fmin_hz": fmin,
        "fmax_hz": fmax,
        "voiced_frames_count": int(np.sum(is_voiced)),
        "voicing_percentage": float(np.sum(is_voiced)) / float(min_len) * 100.0 if min_len > 0 else 0.0,
    }

    return AudioFeatures(
        times=times,
        f0_raw=f0_raw,
        f0_smoothed=f0_smoothed,
        is_voiced=is_voiced,
        voicing_prob=voiced_probs,
        rms=rms,
        loudness_db=loudness_db,
        midi_notes=midi_notes,
        note_names=note_names,
        metadata=metadata,
    )


def export_features_to_csv(features: AudioFeatures, output_path: Union[str, Path]) -> Path:
    """Helper function to export AudioFeatures to CSV."""
    return features.export_csv(output_path)


def export_features_to_json(features: AudioFeatures, output_path: Union[str, Path]) -> Path:
    """Helper function to export AudioFeatures to JSON."""
    return features.export_json(output_path)
