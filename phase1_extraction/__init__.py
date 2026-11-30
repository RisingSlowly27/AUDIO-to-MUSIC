"""
Phase 1 Extraction: Audio feature extraction and verification pipeline
for Voice-to-Musical-Instrument Converter.
"""

from .preprocess import load_and_preprocess_audio, save_audio, PreprocessResult
from .extract_features import (
    AudioFeatures,
    extract_audio_features,
    smooth_pitch_contour,
    export_features_to_csv,
    export_features_to_json,
)
from .synthesizer import synthesize_verification_tone
from .visualizer import plot_verification_dashboard

__all__ = [
    "load_and_preprocess_audio",
    "save_audio",
    "PreprocessResult",
    "AudioFeatures",
    "extract_audio_features",
    "smooth_pitch_contour",
    "export_features_to_csv",
    "export_features_to_json",
    "synthesize_verification_tone",
    "plot_verification_dashboard",
]
