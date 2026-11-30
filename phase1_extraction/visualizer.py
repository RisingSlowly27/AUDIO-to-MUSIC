"""
Audio feature visualization module.
Generates multi-panel verification dashboards displaying raw waveform,
extracted and smoothed pitch contour with musical note names, and loudness curves.
"""

from pathlib import Path
from typing import Optional, Union
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import librosa

from .extract_features import AudioFeatures


def plot_verification_dashboard(
    audio: np.ndarray,
    sr: int,
    features: AudioFeatures,
    output_path: Union[str, Path],
    title: Optional[str] = None,
    dpi: int = 300,
) -> Path:
    """
    Generate a 3-panel verification figure:
      Panel 1: Raw preprocessed waveform.
      Panel 2: Extracted & smoothed pitch contour with dual y-axes (Hz & Note names).
      Panel 3: Loudness curve (dB) and voicing confidence over time.

    Parameters
    ----------
    audio : np.ndarray
        Audio signal array.
    sr : int
        Sampling rate in Hz.
    features : AudioFeatures
        Extracted features container.
    output_path : str or Path
        Target image file path (.png).
    title : str, optional
        Custom title for the dashboard.
    dpi : int, optional
        Image resolution. Default is 300.

    Returns
    -------
    Path
        Resolved saved image path.
    """
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    # Audio time axis
    time_audio = np.arange(len(audio)) / float(sr)
    times_f = features.times

    # Create figure with 3 subplots sharing x-axis
    fig, (ax_wave, ax_pitch, ax_loud) = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(12, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.6, 1.1], "hspace": 0.15},
    )

    # -------------------------------------------------------------
    # Panel 1: Waveform
    # -------------------------------------------------------------
    ax_wave.plot(time_audio, audio, color="#2b5c8f", lw=0.8, alpha=0.9, label="Waveform (16 kHz)")
    ax_wave.set_ylabel("Amplitude", fontsize=10, fontweight="bold")
    ax_wave.set_ylim(-1.05, 1.05)
    ax_wave.grid(True, linestyle="--", alpha=0.4)
    ax_wave.legend(loc="upper right", framealpha=0.8, fontsize=9)
    ax_wave.set_title(
        title or f"Feature Extraction & Verification Dashboard | {features.metadata.get('audio_file', 'Audio')}",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    # -------------------------------------------------------------
    # Panel 2: Pitch Contour (f0 in Hz & Musical Note Names)
    # -------------------------------------------------------------
    f0_raw = features.f0_raw
    f0_smooth = features.f0_smoothed
    voiced = features.is_voiced

    # Plot raw pitch as scatter / faint line
    valid_raw_idx = (~np.isnan(f0_raw)) & (f0_raw > 0)
    if np.any(valid_raw_idx):
        ax_pitch.scatter(
            times_f[valid_raw_idx],
            f0_raw[valid_raw_idx],
            color="#e74c3c",
            s=8,
            alpha=0.45,
            label="Raw f0 (pYIN)",
            zorder=3,
        )

    # Plot smoothed pitch as solid vibrant line
    valid_smooth_idx = voiced & (~np.isnan(f0_smooth)) & (f0_smooth > 0)
    if np.any(valid_smooth_idx):
        # Break line across unvoiced segments so it doesn't draw spurious connecting lines
        masked_f0 = np.where(valid_smooth_idx, f0_smooth, np.nan)
        ax_pitch.plot(
            times_f,
            masked_f0,
            color="#16a085",
            lw=2.2,
            label="Smoothed f0 (Octave Glitch Filtered)",
            zorder=4,
        )

    ax_pitch.set_ylabel("Frequency (Hz)", fontsize=10, fontweight="bold")
    ax_pitch.grid(True, which="both", linestyle="--", alpha=0.4)

    # Compute sensible pitch y-limits
    all_valid_pitches = []
    if np.any(valid_raw_idx):
        all_valid_pitches.extend(f0_raw[valid_raw_idx])
    if np.any(valid_smooth_idx):
        all_valid_pitches.extend(f0_smooth[valid_smooth_idx])

    if len(all_valid_pitches) > 0:
        p_min = max(40.0, np.percentile(all_valid_pitches, 1) * 0.85)
        p_max = min(1500.0, np.percentile(all_valid_pitches, 99) * 1.15)
        # Ensure reasonable spread
        if p_max <= p_min * 1.2:
            p_min = p_min * 0.8
            p_max = p_max * 1.25
        ax_pitch.set_ylim(p_min, p_max)
    else:
        p_min, p_max = 65.0, 880.0
        ax_pitch.set_ylim(p_min, p_max)

    # Dual axis for Musical Note Names
    ax_note = ax_pitch.twinx()
    ax_note.set_ylim(ax_pitch.get_ylim())

    # Generate note ticks within the visible frequency range
    min_midi = int(np.floor(librosa.hz_to_midi(p_min)))
    max_midi = int(np.ceil(librosa.hz_to_midi(p_max)))

    # Select major musical intervals (natural notes or semitones depending on range)
    midi_span = max_midi - min_midi
    if midi_span <= 14:
        step = 1  # Every semitone
    elif midi_span <= 28:
        step = 2  # Whole tones
    else:
        step = 3  # Minor thirds

    tick_midis = list(range(min_midi, max_midi + 1, step))
    tick_hzs = [float(librosa.midi_to_hz(m)) for m in tick_midis]
    tick_labels = [librosa.midi_to_note(m, unicode=False) for m in tick_midis]

    # Filter ticks within p_min and p_max
    valid_ticks = [(hz, lbl) for hz, lbl in zip(tick_hzs, tick_labels) if p_min <= hz <= p_max]
    if valid_ticks:
        ax_note.set_yticks([vt[0] for vt in valid_ticks])
        ax_note.set_yticklabels([vt[1] for vt in valid_ticks], fontsize=9)
    ax_note.set_ylabel("Musical Note", fontsize=10, fontweight="bold", color="#7f8c8d")

    ax_pitch.legend(loc="upper right", framealpha=0.8, fontsize=9)

    # -------------------------------------------------------------
    # Panel 3: Loudness (dB) & Voicing Probability
    # -------------------------------------------------------------
    loudness = features.loudness_db
    prob = features.voicing_prob

    # Plot loudness curve
    ax_loud.plot(times_f, loudness, color="#d35400", lw=1.8, label="Loudness (dB)")
    ax_loud.set_ylabel("Loudness (dB)", fontsize=10, fontweight="bold", color="#d35400")
    ax_loud.set_ylim(-70.0, 5.0)
    ax_loud.grid(True, linestyle="--", alpha=0.4)

    # Twin axis for voicing probability
    ax_prob = ax_loud.twinx()
    ax_prob.plot(times_f, prob, color="#8e44ad", lw=1.2, linestyle=":", alpha=0.75, label="Voicing Prob.")
    ax_prob.axhline(0.5, color="#8e44ad", linestyle="--", lw=0.8, alpha=0.4)
    ax_prob.set_ylabel("Voicing Prob.", fontsize=10, fontweight="bold", color="#8e44ad")
    ax_prob.set_ylim(-0.05, 1.05)

    # Highlight voiced frames as light green background shading
    for start_t, end_t in _find_voiced_intervals(times_f, features.is_voiced):
        ax_loud.axvspan(start_t, end_t, color="#2ecc71", alpha=0.12)
        ax_pitch.axvspan(start_t, end_t, color="#2ecc71", alpha=0.08)

    # Combine legends for panel 3
    lines_1, labels_1 = ax_loud.get_legend_handles_labels()
    lines_2, labels_2 = ax_prob.get_legend_handles_labels()
    ax_loud.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right", framealpha=0.8, fontsize=9)

    # Shared X-axis configuration
    ax_loud.set_xlabel("Time (seconds)", fontsize=11, fontweight="bold")
    ax_loud.set_xlim(0, max(time_audio[-1] if len(time_audio) > 0 else 1.0, times_f[-1] if len(times_f) > 0 else 1.0))
    ax_loud.xaxis.set_major_locator(ticker.MaxNLocator(nbins=12))

    fig.subplots_adjust(top=0.94, bottom=0.08, left=0.08, right=0.92, hspace=0.18)
    plt.savefig(str(out), dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return out


def _find_voiced_intervals(times: np.ndarray, is_voiced: np.ndarray):
    """Identify contiguous time intervals where is_voiced is True."""
    intervals = []
    n = len(is_voiced)
    i = 0
    while i < n:
        if is_voiced[i]:
            start_idx = i
            while i < n and is_voiced[i]:
                i += 1
            end_idx = i - 1
            intervals.append((times[start_idx], times[end_idx]))
        else:
            i += 1
    return intervals
