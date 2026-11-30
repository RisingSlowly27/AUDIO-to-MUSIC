#!/usr/bin/env python3
"""
Verification testing script for Phase 1 Audio Feature Extraction.
Usage:
    python verify_extraction.py --input sample.wav
"""

import argparse
import sys
from pathlib import Path

# Add project root to path for direct invocation
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import numpy as np

from phase1_extraction.preprocess import load_and_preprocess_audio, save_audio
from phase1_extraction.extract_features import (
    extract_audio_features,
    export_features_to_csv,
    export_features_to_json,
)
from phase1_extraction.synthesizer import (
    synthesize_verification_tone,
    save_synthesized_audio,
)
from phase1_extraction.visualizer import plot_verification_dashboard


def run_verification(
    input_audio_path: str,
    output_dir: str = "output",
    synth_waveform: str = "triangle",
    fmin: float = 65.0,
    fmax: float = 1100.0,
    top_db: float = 30.0,
    dpi: int = 300,
    export_csv: bool = True,
    export_json: bool = True,
) -> dict:
    """
    Execute full Phase 1 extraction and verification pipeline:
    1. Preprocess audio (load, mono, 16kHz, trim silence).
    2. Extract f0 (pyin), RMS loudness, MIDI note mappings, and apply pitch smoothing.
    3. Export time-series features to CSV and JSON.
    4. Synthesize verification audio (.wav) driven by extracted contours.
    5. Render and save multi-panel visual dashboard (.png).
    """
    input_path = Path(input_audio_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input audio file not found: {input_path}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem

    print("=" * 70)
    print("VOICE-TO-MUSICAL-INSTRUMENT CONVERTER | PHASE 1 EXTRACTION")
    print("=" * 70)
    print(f"[*] Input File     : {input_path}")
    print(f"[*] Output Dir     : {out_dir}")
    print(f"[*] Synth Waveform : {synth_waveform}")
    print(f"[*] Target SR      : 16,000 Hz (16 kHz)")
    print(f"[*] Frequency Range: {fmin:.1f} Hz - {fmax:.1f} Hz")
    print("-" * 70)

    # Step 1: Preprocess Audio
    print("[1/5] Loading and preprocessing audio (mono, 16kHz, trimming silence)...")
    preprocessed = load_and_preprocess_audio(
        input_path,
        target_sr=16000,
        top_db=top_db,
    )
    preprocessed_wav_path = out_dir / f"{stem}_preprocessed_16k.wav"
    save_audio(preprocessed_wav_path, preprocessed.audio, sample_rate=preprocessed.sample_rate)
    print(f"      -> Trimmed duration: {preprocessed.duration_sec:.2f}s "
          f"(Original: {preprocessed.original_duration_sec:.2f}s)")
    print(f"      -> Saved preprocessed audio to: {preprocessed_wav_path.name}")

    # Step 2: Feature Extraction
    print("[2/5] Extracting pitch contour (pYIN), loudness (RMS/dB), and MIDI notes...")
    features = extract_audio_features(
        audio=preprocessed.audio,
        sr=preprocessed.sample_rate,
        fmin=fmin,
        fmax=fmax,
        audio_path=input_path,
    )
    voiced_count = features.metadata["voiced_frames_count"]
    total_frames = features.metadata["frame_count"]
    voicing_pct = features.metadata["voicing_percentage"]
    print(f"      -> Analyzed {total_frames} frames ({voicing_pct:.1f}% voiced, {voiced_count} frames)")

    # Pitch range summary
    voiced_pitches = [
        float(p) for p in features.f0_smoothed[features.is_voiced]
        if not np.isnan(p) and p > 0
    ]
    if len(voiced_pitches) > 0:
        min_hz, max_hz = min(voiced_pitches), max(voiced_pitches)
        import librosa
        lowest_note = librosa.midi_to_note(int(round(librosa.hz_to_midi(min_hz))), unicode=False)
        highest_note = librosa.midi_to_note(int(round(librosa.hz_to_midi(max_hz))), unicode=False)
        print(f"      -> Pitch Range: {min_hz:.1f} Hz ({lowest_note}) to {max_hz:.1f} Hz ({highest_note})")

    # Step 3: Export Features
    results = {
        "preprocessed_audio": preprocessed_wav_path,
    }
    print("[3/5] Exporting time-series features...")
    if export_csv:
        csv_path = out_dir / f"{stem}_features.csv"
        export_features_to_csv(features, csv_path)
        results["features_csv"] = csv_path
        print(f"      -> CSV Exported : {csv_path.name}")

    if export_json:
        json_path = out_dir / f"{stem}_features.json"
        export_features_to_json(features, json_path)
        results["features_json"] = json_path
        print(f"      -> JSON Exported: {json_path.name}")

    # Step 4: Synthesize Verification Audio
    print(f"[4/5] Synthesizing verification audio using {synth_waveform} oscillator...")
    synth_audio = synthesize_verification_tone(
        features=features,
        sr=preprocessed.sample_rate,
        waveform=synth_waveform,
        total_duration_sec=preprocessed.duration_sec,
    )
    synth_wav_path = out_dir / f"{stem}_verification_synth.wav"
    save_synthesized_audio(synth_wav_path, synth_audio, sr=preprocessed.sample_rate)
    results["verification_audio"] = synth_wav_path
    print(f"      -> Verification WAV: {synth_wav_path.name}")

    # Step 5: Render Multi-Panel Visual Dashboard
    print("[5/5] Generating multi-panel verification plot (waveform, pitch, loudness)...")
    plot_path = out_dir / f"{stem}_verification_plot.png"
    plot_verification_dashboard(
        audio=preprocessed.audio,
        sr=preprocessed.sample_rate,
        features=features,
        output_path=plot_path,
        title=f"Verification Dashboard: {input_path.name} ({voicing_pct:.1f}% Voiced)",
        dpi=dpi,
    )
    results["verification_plot"] = plot_path
    print(f"      -> Plot Saved      : {plot_path.name}")

    print("-" * 70)
    print("SUCCESS! Verification assets created:")
    for key, path in results.items():
        print(f"  • {key:<20}: {path}")
    print("=" * 70)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: Audio Feature Extraction and Verification Pipeline for Voice-to-Instrument."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to input audio file (.wav, .mp3, .ogg, etc.).",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="output",
        help="Directory to store extracted features, plot, and verification audio (default: ./output).",
    )
    parser.add_argument(
        "--synth-wave",
        type=str,
        default="triangle",
        choices=["triangle", "sine"],
        help="Oscillator waveform for verification audio synthesis (default: triangle).",
    )
    parser.add_argument(
        "--fmin",
        type=float,
        default=65.0,
        help="Minimum detectable fundamental frequency in Hz (default: 65.0, ~C2).",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=1100.0,
        help="Maximum detectable fundamental frequency in Hz (default: 1100.0, ~C6).",
    )
    parser.add_argument(
        "--top-db",
        type=float,
        default=30.0,
        help="Threshold (in dB below peak) for trimming leading/trailing silence (default: 30.0).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution in DPI for the output plot (default: 300).",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Disable CSV feature export.",
    )
    parser.add_argument(
        "--no-json",
        action="store_true",
        help="Disable JSON feature export.",
    )

    args = parser.parse_args()

    try:
        run_verification(
            input_audio_path=args.input,
            output_dir=args.output_dir,
            synth_waveform=args.synth_wave,
            fmin=args.fmin,
            fmax=args.fmax,
            top_db=args.top_db,
            dpi=args.dpi,
            export_csv=not args.no_csv,
            export_json=not args.no_json,
        )
    except Exception as e:
        print(f"\n[ERROR] Pipeline failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
