#!/usr/bin/env python3
"""
Phase 2A DDSP Dataset Preparation Pipeline.
Converts solo instrument audio files into precomputed PyTorch .pt training chunks
with synchronized f0, loudness, and normalized features.

Usage:
    python prepare_dataset.py --input_dir data/raw/violin --output_dir data/processed/violin --augment
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import librosa

from phase1_extraction.extract_features import smooth_pitch_contour
from phase2_ddsp.audio_utils import (
    load_and_normalize_audio,
    slice_audio_chunks,
    augment_pitch_shift,
    compute_loudness_db,
)
from phase2_ddsp.dataset import (
    AudioChunk,
    compute_ml_normalized_features,
    save_sharded_dataset,
    verify_processed_dataset,
)


def extract_stream_features(
    audio_stream: np.ndarray,
    sr: int = 16000,
    hop_length: int = 160,
    frame_length: int = 2048,
    fmin: float = 65.0,
    fmax: float = 2000.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract continuous pitch (f0), voicing probabilities, and A-weighted loudness
    across an entire audio stream, ensuring seamless musical phrasing.
    """
    # 1. Continuous Pitch Tracking using librosa.pyin
    f0_raw, voiced_flag, voiced_probs = librosa.pyin(
        audio_stream,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
        fill_na=np.nan,
    )

    # Smooth pitch glitches and octave jumps (Phase 1 algorithm)
    f0_smoothed, is_voiced = smooth_pitch_contour(
        f0_raw,
        voiced_flag,
        voiced_probs,
        median_kernel_size=3,
    )

    # 2. Continuous A-weighted Loudness Extraction at 100 Hz
    loudness_db = compute_loudness_db(
        audio=audio_stream,
        sr=sr,
        n_fft=frame_length,
        hop_length=hop_length,
        target_frames=len(f0_raw),
        use_a_weighting=True,
    )

    # Replace NaNs in smoothed f0 with 0.0 for unvoiced
    f0_clean = np.where(np.isnan(f0_smoothed) | (~is_voiced), 0.0, f0_smoothed)

    return f0_clean.astype(np.float32), voiced_probs.astype(np.float32), loudness_db.astype(np.float32)


def slice_and_package_chunks(
    audio_stream: np.ndarray,
    f0_stream: np.ndarray,
    prob_stream: np.ndarray,
    loudness_stream: np.ndarray,
    source_name: str,
    pitch_shift: float = 0.0,
    sr: int = 16000,
    chunk_sec: float = 4.0,
    hop_sec: float = 2.0,
    min_voicing: float = 0.5,
    min_loudness_db: float = -60.0,
) -> Tuple[List[AudioChunk], int, int]:
    """
    Slice continuous audio and synchronized feature streams into 4.0s / 2.0s overlapping chunks.
    Applies quality threshold filtering.
    """
    chunk_samples = int(round(chunk_sec * sr))       # 64,000 samples
    hop_samples = int(round(hop_sec * sr))           # 32,000 samples
    frames_per_chunk = int(round(chunk_sec * 100))   # 400 frames
    frames_hop = int(round(hop_sec * 100))           # 200 frames

    valid_chunks: List[AudioChunk] = []
    total_slices = 0
    discarded = 0

    total_samples = len(audio_stream)
    total_frames = len(f0_stream)

    c_idx = 0
    for s_start in range(0, total_samples - chunk_samples + 1, hop_samples):
        total_slices += 1
        s_end = s_start + chunk_samples
        f_start = int(round(s_start / 160))
        f_end = f_start + frames_per_chunk

        if f_end > total_frames:
            pad_len = f_end - total_frames
            c_f0 = np.pad(f0_stream[f_start:], (0, pad_len), mode="constant")
            c_prob = np.pad(prob_stream[f_start:], (0, pad_len), mode="constant")
            c_loud = np.pad(loudness_stream[f_start:], ((0, pad_len), (0, 0)), mode="edge")
        else:
            c_f0 = f0_stream[f_start:f_end]
            c_prob = prob_stream[f_start:f_end]
            c_loud = loudness_stream[f_start:f_end]

        c_audio = audio_stream[s_start:s_end].astype(np.float32)

        # Quality Filtering
        mean_voicing = float(np.mean(c_prob))
        mean_loudness = float(np.mean(c_loud))

        if mean_voicing < min_voicing or mean_loudness < min_loudness_db:
            discarded += 1
            c_idx += 1
            continue

        # ML Normalization
        f0_hz_arr, f0_norm_arr, loud_db_arr, loud_norm_arr, prob_arr = compute_ml_normalized_features(
            f0_hz=c_f0,
            voicing_prob=c_prob,
            loudness_db=c_loud,
            target_frames=frames_per_chunk,
        )

        chunk = AudioChunk(
            audio=c_audio,
            f0_hz=f0_hz_arr,
            f0_norm=f0_norm_arr,
            loudness_db=loud_db_arr,
            loudness_norm=loud_norm_arr,
            voicing_prob=prob_arr,
            source_file=source_name,
            chunk_index=c_idx,
            pitch_shift=pitch_shift,
        )
        valid_chunks.append(chunk)
        c_idx += 1

    return valid_chunks, total_slices, discarded


def run_dataset_preparation(
    input_dir: str,
    output_dir: str,
    augment: bool = False,
    chunk_sec: float = 4.0,
    hop_sec: float = 2.0,
    shard_size: int = 256,
    fmin: float = 65.0,
    fmax: float = 2000.0,
    min_voicing: float = 0.5,
    min_loudness_db: float = -60.0,
    verify: bool = True,
) -> Path:
    """
    Main dataset preparation pipeline.
    """
    start_time = time.time()
    in_path = Path(input_dir).resolve()
    out_path = Path(output_dir).resolve()

    if not in_path.is_dir():
        raise FileNotFoundError(f"Input directory not found: {in_path}")

    # Discover audio files (.wav, .mp3, .flac, .ogg, .m4a)
    supported_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    audio_files = [
        f for f in in_path.rglob("*")
        if f.is_file() and f.suffix.lower() in supported_exts
    ]
    audio_files.sort(key=lambda p: p.name)

    print("=" * 70)
    print("PHASE 2A: DDSP SOLO INSTRUMENT DATASET PREPARATION")
    print("=" * 70)
    print(f"[*] Input Directory  : {in_path}")
    print(f"[*] Output Directory : {out_path}")
    print(f"[*] Found Audio Files: {len(audio_files)} files")
    print(f"[*] Window & Hop     : {chunk_sec:.1f}s window (64k samples), {hop_sec:.1f}s hop (50% overlap)")
    print(f"[*] Augmentations    : {'Yes (-2 and +2 semitones)' if augment else 'None (Original only)'}")
    print(f"[*] Filter Thresholds: min_voicing >= {min_voicing:.2f}, min_loudness >= {min_loudness_db:.1f} dB")
    print("-" * 70)

    if not audio_files:
        raise ValueError(f"No supported audio files ({supported_exts}) found in {in_path}")

    all_valid_chunks: List[AudioChunk] = []
    total_raw_chunks = 0
    total_discarded = 0

    sr = 16000

    for f_idx, audio_file in enumerate(audio_files, 1):
        f_start_t = time.time()
        print(f"[{f_idx:02d}/{len(audio_files):02d}] {audio_file.name:<38} ... ", end="", flush=True)

        # 1. Load & Peak-Normalize Audio
        audio, _ = load_and_normalize_audio(audio_file, target_sr=sr)
        dur = len(audio) / sr

        # Prepare list of (shift_semitones, audio_stream)
        audio_variants = [(0.0, audio)]
        if augment:
            shifts = augment_pitch_shift(audio, sr=sr, n_steps=(-2.0, 2.0))
            audio_variants.extend(shifts)

        file_chunks_kept = 0
        file_chunks_total = 0

        for shift_val, audio_stream in audio_variants:
            # Extract continuous features once for the full audio stream
            f0_stream, prob_stream, loud_stream = extract_stream_features(
                audio_stream,
                sr=sr,
                hop_length=160,
                frame_length=2048,
                fmin=fmin,
                fmax=fmax,
            )

            # Slice into synchronized 4.0s chunks
            chunks, n_slices, n_disc = slice_and_package_chunks(
                audio_stream=audio_stream,
                f0_stream=f0_stream,
                prob_stream=prob_stream,
                loudness_stream=loud_stream,
                source_name=audio_file.name,
                pitch_shift=shift_val,
                sr=sr,
                chunk_sec=chunk_sec,
                hop_sec=hop_sec,
                min_voicing=min_voicing,
                min_loudness_db=min_loudness_db,
            )

            all_valid_chunks.extend(chunks)
            file_chunks_kept += len(chunks)
            file_chunks_total += n_slices
            total_raw_chunks += n_slices
            total_discarded += n_disc

        f_elapsed = time.time() - f_start_t
        print(f"kept {file_chunks_kept:3d}/{file_chunks_total:3d} chunks ({dur:.1f}s, {f_elapsed:.1f}s)")

    print("-" * 70)
    print(f"[*] Total Extraction Completed in {time.time() - start_time:.2f}s")
    print(f"[*] Total Slices Evaluated : {total_raw_chunks}")
    print(f"[*] Discarded (Silent/Noise): {total_discarded}")
    print(f"[*] Valid Chunks Retained  : {len(all_valid_chunks)}")

    if not all_valid_chunks:
        raise RuntimeError("No valid audio chunks met the quality criteria! Check audio levels or filter thresholds.")

    # Save to sharded .pt files
    print("[*] Serializing dataset into sharded PyTorch .pt files...")
    save_sharded_dataset(
        chunks=all_valid_chunks,
        output_dir=out_path,
        shard_size=shard_size,
        metadata_extra={
            "instrument": in_path.name,
            "augmented": augment,
            "fmin_hz": fmin,
            "fmax_hz": fmax,
            "min_voicing": min_voicing,
            "min_loudness_db": min_loudness_db,
            "input_files": [f.name for f in audio_files],
        },
    )
    print(f"[+] Dataset saved to: {out_path}")

    # Run verification check
    if verify:
        verify_processed_dataset(out_path)

    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2A: Prepare sharded PyTorch training dataset for DDSP instrument synthesis."
    )
    parser.add_argument(
        "--input_dir",
        "-i",
        type=str,
        required=True,
        help="Path to folder containing raw solo instrument audio recordings.",
    )
    parser.add_argument(
        "--output_dir",
        "-o",
        type=str,
        required=True,
        help="Target folder to save sharded .pt files and metadata.json.",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Enable pitch-shift data augmentation (-2 and +2 semitones).",
    )
    parser.add_argument(
        "--chunk_sec",
        type=float,
        default=4.0,
        help="Window duration in seconds (default: 4.0s).",
    )
    parser.add_argument(
        "--hop_sec",
        type=float,
        default=2.0,
        help="Hop duration in seconds (default: 2.0s).",
    )
    parser.add_argument(
        "--shard_size",
        type=int,
        default=256,
        help="Maximum chunks per .pt shard (default: 256).",
    )
    parser.add_argument(
        "--fmin",
        type=float,
        default=65.0,
        help="Minimum detectable pitch in Hz (default: 65.0).",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=2000.0,
        help="Maximum detectable pitch in Hz (default: 2000.0).",
    )
    parser.add_argument(
        "--min_voicing",
        type=float,
        default=0.5,
        help="Discard chunks with mean voicing confidence below this (default: 0.5).",
    )
    parser.add_argument(
        "--min_loudness_db",
        type=float,
        default=-60.0,
        help="Discard chunks with mean loudness below this dB (default: -60.0).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Run verification check on saved dataset (default: True).",
    )
    parser.add_argument(
        "--verify_only",
        action="store_true",
        help="Skip extraction and only run verification on existing output_dir.",
    )

    args = parser.parse_args()

    if args.verify_only:
        success = verify_processed_dataset(args.output_dir)
        sys.exit(0 if success else 1)

    try:
        run_dataset_preparation(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            augment=args.augment,
            chunk_sec=args.chunk_sec,
            hop_sec=args.hop_sec,
            shard_size=args.shard_size,
            fmin=args.fmin,
            fmax=args.fmax,
            min_voicing=args.min_voicing,
            min_loudness_db=args.min_loudness_db,
            verify=args.verify,
        )
    except Exception as e:
        print(f"\n[!] Pipeline error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
