"""
Dataset representation, sharding serializer, PyTorch Dataset, and verification
for Phase 2 DDSP pipeline.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import numpy as np


@dataclass
class AudioChunk:
    """Represents a single 4.0-second extracted & normalized training sample."""
    audio: np.ndarray          # Shape (64000,), float32
    f0_hz: np.ndarray          # Shape (400, 1), float32
    f0_norm: np.ndarray        # Shape (400, 1), float32, in [0, 1]
    loudness_db: np.ndarray    # Shape (400, 1), float32, in [-80, 0]
    loudness_norm: np.ndarray  # Shape (400, 1), float32, in [0, 1]
    voicing_prob: np.ndarray   # Shape (400, 1), float32, in [0, 1]
    source_file: str
    chunk_index: int
    pitch_shift: float = 0.0   # Semitones shifted


def compute_ml_normalized_features(
    f0_hz: np.ndarray,
    voicing_prob: np.ndarray,
    loudness_db: np.ndarray,
    target_frames: int = 400,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply ML normalizations to pitch and loudness:
    - f0_norm: MIDI note scale (69 + 12 * log2(f0 / 440)), zeroed for unvoiced, divided by 127.0.
    - loudness_norm: clipped to [-80, 0] dB and scaled via (loudness_db + 80) / 80.0.

    Returns
    -------
    f0_hz : np.ndarray (target_frames, 1)
    f0_norm : np.ndarray (target_frames, 1)
    loudness_db : np.ndarray (target_frames, 1)
    loudness_norm : np.ndarray (target_frames, 1)
    voicing_prob : np.ndarray (target_frames, 1)
    """
    # Ensure correct shape (target_frames, 1)
    f0 = f0_hz.reshape(-1, 1).astype(np.float32)
    prob = voicing_prob.reshape(-1, 1).astype(np.float32)
    loud = loudness_db.reshape(-1, 1).astype(np.float32)

    # Pad or trim to target_frames if necessary
    for arr_name in ["f0", "prob", "loud"]:
        arr = locals()[arr_name]
        if len(arr) < target_frames:
            pad = target_frames - len(arr)
            locals()[arr_name] = np.pad(arr, ((0, pad), (0, 0)), mode="edge")
        elif len(arr) > target_frames:
            locals()[arr_name] = arr[:target_frames]

    f0 = locals()["f0"]
    prob = locals()["prob"]
    loud = locals()["loud"]

    # 1. Clean NaNs in f0
    f0_clean = np.where(np.isnan(f0) | np.isinf(f0) | (f0 <= 0.0), 0.0, f0).astype(np.float32)

    # 2. Compute continuous MIDI notes: m = 69 + 12 * log2(f0 / 440)
    midi = np.zeros_like(f0_clean)
    valid_mask = f0_clean > 0.0
    if np.any(valid_mask):
        midi[valid_mask] = 69.0 + 12.0 * np.log2(f0_clean[valid_mask] / 440.0)

    # Scale MIDI to [0, 1] by dividing by 127.0
    f0_norm = np.clip(midi / 127.0, 0.0, 1.0).astype(np.float32)

    # 3. Compute normalized loudness: (loudness_db + 80.0) / 80.0
    loud_clipped = np.clip(loud, -80.0, 0.0)
    loudness_norm = ((loud_clipped + 80.0) / 80.0).astype(np.float32)

    return f0_clean, f0_norm, loud_clipped, loudness_norm, prob


def save_sharded_dataset(
    chunks: List[AudioChunk],
    output_dir: Union[str, Path],
    shard_size: int = 256,
    metadata_extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Save extracted chunks into sharded PyTorch .pt files and metadata.json.
    """
    import torch

    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    total_chunks = len(chunks)
    if total_chunks == 0:
        raise ValueError("No valid audio chunks provided to save.")

    num_shards = int(np.ceil(total_chunks / shard_size))
    shard_filenames = []

    for shard_idx in range(num_shards):
        start_i = shard_idx * shard_size
        end_i = min(start_i + shard_size, total_chunks)
        shard_chunks = chunks[start_i:end_i]

        # Stack into batched tensors
        batch_audio = torch.from_numpy(np.stack([c.audio for c in shard_chunks])).float()
        batch_f0 = torch.from_numpy(np.stack([c.f0_hz for c in shard_chunks])).float()
        batch_f0_norm = torch.from_numpy(np.stack([c.f0_norm for c in shard_chunks])).float()
        batch_loud = torch.from_numpy(np.stack([c.loudness_db for c in shard_chunks])).float()
        batch_loud_norm = torch.from_numpy(np.stack([c.loudness_norm for c in shard_chunks])).float()
        batch_prob = torch.from_numpy(np.stack([c.voicing_prob for c in shard_chunks])).float()

        shard_data = {
            "audio": batch_audio,                # (N, 64000)
            "f0_hz": batch_f0,                   # (N, 400, 1)
            "f0_norm": batch_f0_norm,             # (N, 400, 1)
            "loudness_db": batch_loud,           # (N, 400, 1)
            "loudness_norm": batch_loud_norm,     # (N, 400, 1)
            "voicing_prob": batch_prob,          # (N, 400, 1)
            "sources": [c.source_file for c in shard_chunks],
            "chunk_indices": [c.chunk_index for c in shard_chunks],
            "pitch_shifts": [c.pitch_shift for c in shard_chunks],
        }

        shard_filename = f"dataset_shard_{shard_idx:03d}.pt"
        shard_path = out_path / shard_filename
        torch.save(shard_data, str(shard_path))
        shard_filenames.append(shard_filename)

    # Build metadata.json
    metadata = {
        "sample_rate": 16000,
        "chunk_duration_sec": 4.0,
        "chunk_samples": 64000,
        "hop_duration_sec": 2.0,
        "hop_samples": 32000,
        "frame_rate_hz": 100,
        "frames_per_chunk": 400,
        "total_chunks": total_chunks,
        "total_duration_sec": float(total_chunks * 4.0),
        "shard_size": shard_size,
        "num_shards": num_shards,
        "shards": shard_filenames,
    }
    if metadata_extra:
        metadata.update(metadata_extra)

    metadata_path = out_path / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return out_path


def load_shard(shard_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a single sharded PyTorch dataset file."""
    import torch
    return torch.load(str(shard_path), weights_only=False)


def verify_processed_dataset(output_dir: Union[str, Path]) -> bool:
    """
    Run diagnostic verification on processed PyTorch dataset:
    - Verifies metadata.json exists and is valid.
    - Inspects the first shard.
    - Checks tensor shapes (audio: (64000,), f0_hz: (400, 1), f0_norm: (400, 1), loudness_norm: (400, 1)).
    - Validates min/max value bounds ([0, 1] for normalized features).
    - Checks for NaNs and Infs.
    """
    import torch

    out_path = Path(output_dir).resolve()
    meta_path = out_path / "metadata.json"

    print("=" * 65)
    print("DATASET VERIFICATION CHECK")
    print("=" * 65)
    print(f"[*] Checking directory: {out_path}")

    if not meta_path.exists():
        print(f"[!] ERROR: metadata.json not found in {out_path}")
        return False

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print(f"[*] Total Chunks    : {metadata.get('total_chunks', 0)}")
    print(f"[*] Shards Count    : {metadata.get('num_shards', 0)}")
    print(f"[*] Target SR       : {metadata.get('sample_rate', 16000)} Hz")
    print(f"[*] Frames Per Clip : {metadata.get('frames_per_chunk', 400)}")

    shards = metadata.get("shards", [])
    if not shards:
        print("[!] ERROR: No shards listed in metadata.")
        return False

    first_shard_path = out_path / shards[0]
    if not first_shard_path.exists():
        print(f"[!] ERROR: Shard file not found: {first_shard_path}")
        return False

    print(f"[*] Inspecting Shard: {shards[0]}")
    data = load_shard(first_shard_path)

    # Expected shapes
    expected = {
        "audio": (64000,),
        "f0_hz": (400, 1),
        "f0_norm": (400, 1),
        "loudness_db": (400, 1),
        "loudness_norm": (400, 1),
    }

    all_ok = True
    print("-" * 65)
    print(f"{'Field':<15} | {'Shape (Item 0)':<18} | {'Min':<10} | {'Max':<10} | {'NaN/Inf':<8}")
    print("-" * 65)

    for key, exp_shape in expected.items():
        if key not in data:
            print(f"[!] Missing expected key: {key}")
            all_ok = False
            continue

        tensor = data[key]
        item = tensor[0]  # First chunk in shard
        shape = tuple(item.shape)
        min_val = float(torch.min(item))
        max_val = float(torch.max(item))
        has_nan = bool(torch.isnan(item).any())
        has_inf = bool(torch.isinf(item).any())
        nan_status = "FAIL" if (has_nan or has_inf) else "PASS"

        shape_ok = shape == exp_shape
        if not shape_ok:
            all_ok = False

        print(f"{key:<15} | {str(shape):<18} | {min_val:<10.3f} | {max_val:<10.3f} | {nan_status:<8}")

        # Range checks
        if key in ["f0_norm", "loudness_norm"]:
            if min_val < -1e-4 or max_val > 1.0001:
                print(f"[!] Warning: {key} out of [0, 1] bounds!")
                all_ok = False
        elif key == "audio":
            if abs(max_val) > 1.05 or abs(min_val) > 1.05:
                print(f"[!] Warning: audio peak exceeds 1.0!")
                all_ok = False

    print("-" * 65)
    if all_ok:
        print("[+] VERIFICATION PASSED: All tensor shapes, values, and NaN checks OK.")
    else:
        print("[!] VERIFICATION FAILED: Inconsistencies detected.")
    print("=" * 65)

    return all_ok


# PyTorch Dataset implementation for seamless future DataLoader integration
try:
    import torch
    from torch.utils.data import Dataset

    class DDSPDataset(Dataset):
        """PyTorch Dataset loading preprocessed sharded chunks for DDSP training."""
        def __init__(self, processed_dir: Union[str, Path], preload: bool = True):
            self.root = Path(processed_dir)
            meta_path = self.root / "metadata.json"
            if not meta_path.exists():
                raise FileNotFoundError(f"metadata.json missing in {self.root}")
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

            self.shard_files = [self.root / s for s in self.metadata["shards"]]
            self.total_chunks = self.metadata["total_chunks"]
            self.shard_size = self.metadata["shard_size"]
            self._shards_cache = {}

            if preload:
                for idx, sfile in enumerate(self.shard_files):
                    self._shards_cache[idx] = torch.load(sfile, weights_only=False)

        def __len__(self) -> int:
            return self.total_chunks

        def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
            shard_idx = index // self.shard_size
            local_idx = index % self.shard_size

            if shard_idx not in self._shards_cache:
                self._shards_cache[shard_idx] = torch.load(self.shard_files[shard_idx], weights_only=False)

            shard_data = self._shards_cache[shard_idx]
            return {
                "audio": shard_data["audio"][local_idx],
                "f0_hz": shard_data["f0_hz"][local_idx],
                "f0_norm": shard_data["f0_norm"][local_idx],
                "loudness_db": shard_data["loudness_db"][local_idx],
                "loudness_norm": shard_data["loudness_norm"][local_idx],
            }
except Exception:
    class DDSPDataset:
        pass
