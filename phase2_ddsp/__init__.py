"""
Phase 2 DDSP: Dataset preparation, neural synthesizer model, multi-scale spectral loss,
and voice-to-instrument inference pipeline.
"""

from .audio_utils import (
    load_and_normalize_audio,
    slice_audio_chunks,
    augment_pitch_shift,
    compute_loudness_db,
)
from .dataset import (
    AudioChunk,
    compute_ml_normalized_features,
    save_sharded_dataset,
    load_shard,
    DDSPDataset,
    verify_processed_dataset,
)
from .model import (
    DDSPModel,
    DDSPDecoder,
    HarmonicAdditiveSynthesizer,
    FilteredNoiseSynthesizer,
    exp_sigmoid,
)
from .loss import MultiScaleSpectralLoss
from .train import train
from .infer import convert_voice_to_instrument

__all__ = [
    "load_and_normalize_audio",
    "slice_audio_chunks",
    "augment_pitch_shift",
    "compute_loudness_db",
    "AudioChunk",
    "compute_ml_normalized_features",
    "save_sharded_dataset",
    "load_shard",
    "DDSPDataset",
    "verify_processed_dataset",
    "DDSPModel",
    "DDSPDecoder",
    "HarmonicAdditiveSynthesizer",
    "FilteredNoiseSynthesizer",
    "exp_sigmoid",
    "MultiScaleSpectralLoss",
    "train",
    "convert_voice_to_instrument",
]
