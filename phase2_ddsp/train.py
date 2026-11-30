#!/usr/bin/env python3
"""
DDSP Neural Synthesizer Training Pipeline.
Trains harmonic + filtered noise synthesizers using Multi-Scale Spectral Loss.
Supports CUDA GPUs (Kaggle T4/P100, local RTX) and CPU fallback.

Usage:
    python phase2_ddsp/train.py --data_dir data/processed/violin --save_dir checkpoints/violin --epochs 100
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import soundfile as sf
import numpy as np
import torch
from torch.utils.data import DataLoader

from phase2_ddsp.dataset import DDSPDataset
from phase2_ddsp.loss import MultiScaleSpectralLoss
from phase2_ddsp.model import DDSPModel


def train(
    data_dir: str,
    save_dir: str,
    epochs: int = 100,
    batch_size: int = 16,
    lr: float = 1e-3,
    lr_decay: float = 0.98,
    sample_every: int = 10,
    n_harmonics: int = 60,
    n_noise_bands: int = 65,
    gru_hidden: int = 512,
    num_workers: int = 0,
    device_override: str = "auto",
    resume: Optional[str] = None,
):
    """Execute complete DDSP neural synthesizer training pipeline."""
    start_time = time.time()
    data_path = Path(data_dir).resolve()
    save_path = Path(save_dir).resolve()
    save_path.mkdir(parents=True, exist_ok=True)

    samples_dir = save_path / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. Device Configuration
    if device_override == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_override)

    print("=" * 70)
    print("PHASE 2B: DDSP NEURAL SYNTHESIZER TRAINING")
    print("=" * 70)
    print(f"[*] Training Device : {device}")
    if device.type == "cuda":
        print(f"[*] GPU Name        : {torch.cuda.get_device_name(0)}")
        print(f"[*] GPU Memory Total: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"[*] Data Directory  : {data_path}")
    print(f"[*] Save Directory  : {save_path}")
    print(f"[*] Batch Size      : {batch_size}")
    print(f"[*] Epochs          : {epochs}")
    print(f"[*] Initial LR      : {lr} (exponential decay gamma={lr_decay})")
    print("-" * 70)

    # 2. Dataset and DataLoader
    dataset = DDSPDataset(data_path)
    print(f"[*] Total Dataset Chunks: {len(dataset)}")
    if len(dataset) == 0:
        raise ValueError("Dataset contains 0 chunks. Run prepare_dataset.py first!")

    # Adjust batch size if dataset is smaller
    effective_batch = min(batch_size, len(dataset))
    loader = DataLoader(
        dataset,
        batch_size=effective_batch,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(dataset) >= effective_batch * 2),
    )

    # 3. Model & Loss Initialization
    model = DDSPModel(
        sample_rate=16000,
        n_harmonics=n_harmonics,
        n_noise_bands=n_noise_bands,
        gru_hidden=gru_hidden,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[*] Model Parameters: {total_params:,} trainable parameters")

    criterion = MultiScaleSpectralLoss(
        fft_sizes=[2048, 1024, 512, 256, 128, 64],
        alpha_linear=1.0,
        alpha_log=1.0,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

    # Training state
    start_epoch = 1
    best_loss = float("inf")
    history = []

    if resume and Path(resume).exists():
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_loss = ckpt.get("loss", float("inf"))
        hist_file = save_path / "train_history.json"
        if hist_file.exists():
            with open(hist_file, "r", encoding="utf-8") as f:
                history = json.load(f)
        print(f"[*] Resumed checkpoint from {resume} at epoch {start_epoch} (best loss so far: {best_loss:.4f})")

    # 4. Training Loop
    print("-" * 70)
    print("Starting Training...")
    print("-" * 70)

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()
        model.train()
        total_epoch_loss = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(loader):
            audio_target = batch["audio"].to(device)
            f0_hz = batch["f0_hz"].to(device)
            f0_norm = batch["f0_norm"].to(device)
            loudness_norm = batch["loudness_norm"].to(device)

            optimizer.zero_grad()

            pred_audio, _ = model(
                f0_hz=f0_hz,
                f0_norm=f0_norm,
                loudness_norm=loudness_norm,
                audio_length=audio_target.shape[-1],
            )

            loss, loss_breakdown = criterion(pred_audio, audio_target)
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_epoch_loss += loss.item()
            n_batches += 1

        avg_loss = total_epoch_loss / max(1, n_batches)
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        epoch_time = time.time() - epoch_start
        history.append({
            "epoch": epoch,
            "loss": round(avg_loss, 4),
            "lr": round(current_lr, 6),
            "time_sec": round(epoch_time, 2),
        })

        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss

        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] | "
            f"Loss: {avg_loss:8.4f} | "
            f"LR: {current_lr:.6f} | "
            f"Time: {epoch_time:5.1f}s"
            + (" [* BEST]" if is_best else "")
        )

        # Save Latest Checkpoint
        latest_ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "loss": avg_loss,
            "config": {
                "n_harmonics": n_harmonics,
                "n_noise_bands": n_noise_bands,
                "gru_hidden": gru_hidden,
                "embedding_dim": 128,
                "sample_rate": 16000,
            },
        }
        torch.save(latest_ckpt, save_path / "latest_checkpoint.pt")

        # Save Best Model
        if is_best:
            torch.save(latest_ckpt, save_path / "best_model.pt")

        # Export sample reconstructed audio periodically
        if (epoch % sample_every == 0) or (epoch == 1):
            model.eval()
            with torch.no_grad():
                sample_pred, _ = model(
                    f0_hz=f0_hz[:1],
                    f0_norm=f0_norm[:1],
                    loudness_norm=loudness_norm[:1],
                    audio_length=audio_target.shape[-1],
                )
                pred_wav = sample_pred[0].cpu().numpy()
                target_wav = audio_target[0].cpu().numpy()

                # Normalize audio
                pred_wav = pred_wav / max(1e-6, np.max(np.abs(pred_wav))) * 0.95
                target_wav = target_wav / max(1e-6, np.max(np.abs(target_wav))) * 0.95

                sf.write(str(samples_dir / f"recon_epoch_{epoch:03d}.wav"), pred_wav, 16000)
                sf.write(str(samples_dir / f"target_epoch_{epoch:03d}.wav"), target_wav, 16000)
            print(f"      -> Exported audio sample to: samples/recon_epoch_{epoch:03d}.wav")

    # Save training history
    with open(save_path / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    total_time = time.time() - start_time
    print("-" * 70)
    print("TRAINING COMPLETE!")
    print(f"[*] Total Duration : {total_time / 60:.2f} minutes")
    print(f"[*] Best Loss      : {best_loss:.4f}")
    print(f"[*] Checkpoints    : {save_path / 'best_model.pt'}")
    print("=" * 70)

    return save_path / "best_model.pt"


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2B: Train PyTorch DDSP Neural Synthesizer."
    )
    parser.add_argument(
        "--data_dir",
        "-d",
        type=str,
        default="data/processed/violin",
        help="Path to processed training dataset directory (default: data/processed/violin).",
    )
    parser.add_argument(
        "--save_dir",
        "-s",
        type=str,
        default="checkpoints/violin",
        help="Directory to save model checkpoints and audio samples (default: checkpoints/violin).",
    )
    parser.add_argument(
        "--epochs",
        "-e",
        type=int,
        default=100,
        help="Number of training epochs (default: 100).",
    )
    parser.add_argument(
        "--batch_size",
        "-b",
        type=int,
        default=16,
        help="Batch size for training (default: 16).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Initial learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--sample_every",
        type=int,
        default=10,
        help="Export sample reconstructed audio every N epochs (default: 10).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device (auto/cuda/cpu).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader worker subprocesses (default: 0).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from.",
    )

    args = parser.parse_args()

    try:
        train(
            data_dir=args.data_dir,
            save_dir=args.save_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            sample_every=args.sample_every,
            device_override=args.device,
            num_workers=args.num_workers,
            resume=args.resume,
        )
    except Exception as e:
        print(f"\n[!] Training error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
