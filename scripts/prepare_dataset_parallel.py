#!/usr/bin/env python3
"""
High-performance parallel dataset preparation for DDSP instrument synthesis.
Uses multiprocessing to process multiple audio tracks concurrently across all CPU cores.
"""

import argparse
import concurrent.futures
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from phase2_ddsp.audio_utils import (
    load_and_normalize_audio,
    augment_pitch_shift,
)
from phase2_ddsp.dataset import (
    AudioChunk,
    save_sharded_dataset,
    verify_processed_dataset,
)
from phase2_ddsp.prepare_dataset import (
    extract_stream_features,
    slice_and_package_chunks,
)


def process_single_audio_file(args):
    (
        audio_file,
        augment,
        sr,
        chunk_sec,
        hop_sec,
        fmin,
        fmax,
        min_voicing,
        min_loudness_db,
    ) = args

    t0 = time.time()
    audio, _ = load_and_normalize_audio(audio_file, target_sr=sr)
    dur = len(audio) / sr

    variants = [(0.0, audio)]
    if augment:
        shifts = augment_pitch_shift(audio, sr=sr, n_steps=(-2.0, 2.0))
        variants.extend(shifts)

    file_chunks = []
    file_slices = 0
    file_disc = 0

    for shift_val, audio_stream in variants:
        f0_s, prob_s, loud_s = extract_stream_features(
            audio_stream,
            sr=sr,
            hop_length=160,
            frame_length=2048,
            fmin=fmin,
            fmax=fmax,
        )
        chunks, n_sl, n_dc = slice_and_package_chunks(
            audio_stream=audio_stream,
            f0_stream=f0_s,
            prob_stream=prob_s,
            loudness_stream=loud_s,
            source_name=audio_file.name,
            pitch_shift=shift_val,
            sr=sr,
            chunk_sec=chunk_sec,
            hop_sec=hop_sec,
            min_voicing=min_voicing,
            min_loudness_db=min_loudness_db,
        )
        file_chunks.extend(chunks)
        file_slices += n_sl
        file_disc += n_dc

    elapsed = time.time() - t0
    return file_chunks, file_slices, file_disc, audio_file.name, dur, elapsed


def run_parallel_preparation(
    input_dir: str,
    output_dir: str,
    augment: bool = True,
    chunk_sec: float = 4.0,
    hop_sec: float = 2.0,
    shard_size: int = 256,
    fmin: float = 65.0,
    fmax: float = 2000.0,
    min_voicing: float = 0.5,
    min_loudness_db: float = -60.0,
    max_workers: int = 8,
):
    in_path = Path(input_dir).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    supported_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    audio_files = sorted([f for f in in_path.rglob("*") if f.is_file() and f.suffix.lower() in supported_exts], key=lambda p: p.name)

    print("=" * 70)
    print("PARALLEL DDSP DATASET PREPARATION (MULTI-CORE ACCELERATED)")
    print("=" * 70)
    print(f"[*] Input Directory  : {in_path}")
    print(f"[*] Output Directory : {out_path}")
    print(f"[*] Total Files      : {len(audio_files)} audio files")
    print(f"[*] Worker Threads   : {max_workers} parallel CPU processes")
    print(f"[*] Pitch Augment    : {'Yes (-2 and +2 semitones)' if augment else 'None'}")
    print("-" * 70)

    work_items = [
        (
            f,
            augment,
            16000,
            chunk_sec,
            hop_sec,
            fmin,
            fmax,
            min_voicing,
            min_loudness_db,
        )
        for f in audio_files
    ]

    all_chunks: List[AudioChunk] = []
    total_slices = 0
    total_disc = 0
    t_start = time.time()
    completed_files = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_audio_file, item): item[0].name for item in work_items}
        for future in concurrent.futures.as_completed(futures):
            fname = futures[future]
            try:
                chunks, n_sl, n_dc, name, dur, elapsed = future.result()
                all_chunks.extend(chunks)
                total_slices += n_sl
                total_disc += n_dc
                completed_files += 1
                percent = (completed_files / len(audio_files)) * 100
                print(f"[{completed_files:03d}/{len(audio_files):03d} | {percent:5.1f}%] {name:<35} -> kept {len(chunks):2d}/{n_sl:2d} chunks ({elapsed:.1f}s)")
            except Exception as e:
                print(f"[!] Error processing {fname}: {e}")

    print("-" * 70)
    total_time = time.time() - t_start
    print(f"[+] Multi-core Extraction Completed in: {total_time:.1f}s ({total_time / 60:.2f} mins)")
    print(f"[*] Total Slices Evaluated : {total_slices}")
    print(f"[*] Discarded (Silent/Low) : {total_disc}")
    print(f"[*] Valid Chunks Retained  : {len(all_chunks)}")

    if not all_chunks:
        raise RuntimeError("No valid chunks extracted! Check quality filters.")

    print("\n[*] Serializing into PyTorch .pt shards...")
    save_sharded_dataset(chunks=all_chunks, output_dir=out_path, shard_size=shard_size)
    print("\n[*] Running tensor verification check...")
    verify_processed_dataset(out_path)
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", "-i", default="data/raw/guitar/acoustic")
    parser.add_argument("--output_dir", "-o", default="data/processed/guitar")
    parser.add_argument("--workers", "-w", type=int, default=8)
    parser.add_argument("--augment", action="store_true", default=True)
    args = parser.parse_args()

    run_parallel_preparation(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        augment=args.augment,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
