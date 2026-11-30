#!/usr/bin/env python3
"""
Voice-to-Musical-Instrument Inference Pipeline.
Converts human vocal humming or singing into a realistic solo musical instrument performance
(e.g. Violin, Flute, Cello) using a trained DDSP neural synthesizer checkpoint.

Usage:
    python phase2_ddsp/infer.py --input sample_humming.wav --checkpoint checkpoints/violin/best_model.pt --octave_shift 1 --output violin_humming.wav
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Union

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import soundfile as sf
import torch

from phase1_extraction.preprocess import load_and_preprocess_audio
from phase1_extraction.extract_features import extract_audio_features
from phase2_ddsp.dataset import compute_ml_normalized_features
from phase2_ddsp.model import DDSPModel


def convert_voice_to_instrument(
    input_audio_path: Union[str, Path],
    checkpoint_path: Union[str, Path],
    output_audio_path: Union[str, Path],
    octave_shift: int = 0,
    device_override: str = "auto",
    volume_scale: float = 0.95,
    harmonic_only: bool = True,
    is_plucked: bool = False,
) -> Path:
    """
    Run voice-to-instrument conversion.

    Parameters
    ----------
    input_audio_path : str or Path
        Input human vocal humming/singing audio (.wav, .mp3, etc.).
    checkpoint_path : str or Path
        Trained DDSP model checkpoint (best_model.pt).
    output_audio_path : str or Path
        Target destination for synthesized instrument audio (.wav).
    octave_shift : int, optional
        Transpose pitch by N octaves (+1 = +12 semitones, +2 = +24 semitones).
    device_override : str, optional
        Compute device ('auto', 'cuda', 'cpu').
    volume_scale : float, optional
        Peak amplitude normalization scale (default 0.95).

    Returns
    -------
    Path
        Resolved saved output audio path.
    """
    start_time = time.time()
    in_path = Path(input_audio_path).resolve()
    ckpt_path = Path(checkpoint_path).resolve()
    out_path = Path(output_audio_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.is_file():
        raise FileNotFoundError(f"Input audio file not found: {in_path}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    # Device configuration
    if device_override == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_override)

    print("=" * 70)
    print("VOICE-TO-INSTRUMENT DDSP SYNTHESIS INFERENCE")
    print("=" * 70)
    print(f"[*] Input Vocal File : {in_path.name}")
    print(f"[*] Model Checkpoint : {ckpt_path.name}")
    print(f"[*] Octave Shift     : {octave_shift:+d} octaves ({octave_shift * 12:+d} semitones)")
    print(f"[*] Output Target    : {out_path.name}")
    print(f"[*] Inference Device : {device}")
    print("-" * 70)

    # 1. Load and Preprocess Vocal Audio (16 kHz mono, trim silence)
    print("[1/4] Preprocessing input vocal audio (16 kHz, mono)...")
    preprocessed = load_and_preprocess_audio(in_path, target_sr=16000, top_db=30.0)
    sr = preprocessed.sample_rate
    audio_len = len(preprocessed.audio)
    duration_sec = audio_len / sr
    print(f"      -> Duration: {duration_sec:.2f} seconds ({audio_len:,} samples)")

    # 2. Extract Features using Phase 1 Pipeline
    print("[2/4] Extracting pitch contour (pYIN) and loudness envelope...")
    features = extract_audio_features(
        audio=preprocessed.audio,
        sr=sr,
        audio_path=in_path,
    )
    n_frames = len(features.times)
    print(f"      -> Extracted {n_frames} frames ({features.metadata['voicing_percentage']:.1f}% voiced)")

    # 3. Apply Octave Shift and ML Normalizations
    print("[3/4] Conditioning features and applying octave shift...")
    f0_hz = np.copy(features.f0_smoothed)
    # Zero out unvoiced
    f0_hz[~features.is_voiced | np.isnan(f0_hz)] = 0.0

    # Apply octave shift on voiced frames: f_new = f * 2^(octave_shift)
    if octave_shift != 0:
        multiplier = 2.0 ** float(octave_shift)
        f0_hz = f0_hz * multiplier

    # ML Normalization
    f0_clean, f0_norm, loud_db, loud_norm, _ = compute_ml_normalized_features(
        f0_hz=f0_hz,
        voicing_prob=features.voicing_prob,
        loudness_db=features.loudness_db,
        target_frames=n_frames,
    )

    # Convert to PyTorch tensors with batch dimension (1, T, C)
    f0_hz_tensor = torch.from_numpy(f0_clean).unsqueeze(0).to(device)         # (1, T, 1)
    f0_norm_tensor = torch.from_numpy(f0_norm).unsqueeze(0).to(device)       # (1, T, 1)
    loud_norm_tensor = torch.from_numpy(loud_norm).unsqueeze(0).to(device)   # (1, T, 1)

    # 4. Load DDSP Model and Synthesize
    print("[4/4] Running DDSP neural synthesizer...")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})

    model = DDSPModel(
        sample_rate=sr,
        n_harmonics=config.get("n_harmonics", 60),
        n_noise_bands=config.get("n_noise_bands", 65),
        gru_hidden=config.get("gru_hidden", 512),
        embedding_dim=config.get("embedding_dim", 128),
    ).to(device)

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    with torch.no_grad():
        synth_audio_tensor, controls = model(
            f0_hz=f0_hz_tensor,
            f0_norm=f0_norm_tensor,
            loudness_norm=loud_norm_tensor,
            audio_length=audio_len,
        )

    if is_plucked:
        # Acoustic Guitar / Plucked String Engine:
        # 1. Extract harmonic tone and filtered noise component (pick attack & body resonance)
        harm_raw = controls["harmonic_audio"][0].cpu().numpy()
        noise_raw = controls["noise_audio"][0].cpu().numpy()

        # 2. Detect note onsets from the source input audio
        import librosa
        onsets = librosa.onset.onset_detect(
            y=preprocessed.audio,
            sr=sr,
            hop_length=160,
            backtrack=True,
            wait=int(0.12 * sr / 160),
            delta=0.20,
        )

        n_samples = len(preprocessed.audio)
        pluck_env = np.ones(n_samples, dtype=np.float32) * 0.15  # Baseline sustain floor

        for ons_frame in onsets:
            ons_sample = min(n_samples - 1, int(ons_frame * 160))
            decay_samples = int(sr * 0.42)  # 420ms natural plucked string decay
            end = min(n_samples, ons_sample + decay_samples)
            if end > ons_sample:
                t = np.linspace(0.0, 1.0, end - ons_sample)
                decay_curve = np.exp(-3.5 * t).astype(np.float32)
                pluck_env[ons_sample:end] = np.maximum(pluck_env[ons_sample:end], decay_curve)

        # 3. Dynamic Pluck Synthesis:
        # Combine harmonic body resonance shaped by pluck decay + transient pick attack
        synth_audio = (harm_raw * (0.20 + 0.80 * pluck_env)) + (noise_raw * (0.40 + 1.60 * pluck_env))
    elif harmonic_only:
        synth_audio = controls["harmonic_audio"][0].cpu().numpy()
    else:
        synth_audio = synth_audio_tensor[0].cpu().numpy()

    # Peak normalization
    max_peak = float(np.max(np.abs(synth_audio)))
    if max_peak > 1e-6:
        synth_audio = (synth_audio / max_peak) * volume_scale

    # Save to WAV
    sf.write(str(out_path), synth_audio.astype(np.float32), sr, subtype="PCM_16")

    elapsed = time.time() - start_time
    print("-" * 70)
    print("SYNTHESIS COMPLETE!")
    print(f"[*] Rendered Audio : {out_path}")
    print(f"[*] Processing Time: {elapsed:.2f} seconds (Real-time factor: {elapsed / duration_sec:.2f}x)")
    print("=" * 70)

    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2B: Voice-to-Instrument DDSP Inference Pipeline."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to input human humming or singing audio (.wav, .mp3, .ogg).",
    )
    parser.add_argument(
        "--checkpoint",
        "-c",
        type=str,
        required=True,
        help="Path to trained DDSP model checkpoint (best_model.pt).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="synthesized_instrument.wav",
        help="Output path for the generated musical instrument audio (.wav).",
    )
    parser.add_argument(
        "--octave_shift",
        type=int,
        default=0,
        help="Octave transposition (+1 for 1 octave up, +2 for 2 octaves up).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device (auto/cuda/cpu).",
    )

    args = parser.parse_args()

    try:
        convert_voice_to_instrument(
            input_audio_path=args.input,
            checkpoint_path=args.checkpoint,
            output_audio_path=args.output,
            octave_shift=args.octave_shift,
            device_override=args.device,
        )
    except Exception as e:
        print(f"\n[!] Inference error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
