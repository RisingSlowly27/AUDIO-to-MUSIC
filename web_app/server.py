"""
FastAPI web server for Voice-to-Musical-Instrument Converter (Phase 1).
Provides REST endpoints for recording audio, running feature extraction,
synthesizing verification tones, and rendering visualizations.
"""

import base64
import os
import sys
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import numpy as np
import soundfile as sf
import librosa

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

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

app = FastAPI(title="Voice-to-Musical-Instrument Converter | Studio")

# CORS middleware for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUT_WEB_DIR = PROJECT_ROOT / "output" / "web"
OUTPUT_WEB_DIR.mkdir(parents=True, exist_ok=True)

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)


class AnalyzeRequest(BaseModel):
    audio_base64: str
    filename: Optional[str] = "recording.wav"
    synth_wave: Optional[str] = "violin"
    octave_shift: Optional[int] = 0
    fmin: Optional[float] = 65.0
    fmax: Optional[float] = 1100.0
    top_db: Optional[float] = 30.0


def process_audio_file(
    input_file: Path,
    session_id: str,
    synth_wave: str = "violin",
    octave_shift: int = 0,
    fmin: float = 65.0,
    fmax: float = 1100.0,
    top_db: float = 30.0,
) -> dict:
    """Core audio processing runner."""
    # 1. Preprocess audio
    preprocessed = load_and_preprocess_audio(
        input_file,
        target_sr=16000,
        top_db=top_db,
    )
    prep_wav_path = OUTPUT_WEB_DIR / f"{session_id}_preprocessed.wav"
    save_audio(prep_wav_path, preprocessed.audio, sample_rate=preprocessed.sample_rate)

    # 2. Extract features
    features = extract_audio_features(
        audio=preprocessed.audio,
        sr=preprocessed.sample_rate,
        fmin=fmin,
        fmax=fmax,
        audio_path=input_file,
    )

    # 3. Create pitch-shifted feature contour for synthesis, metrics, and visualization
    import copy
    synth_features = copy.deepcopy(features)
    if octave_shift != 0:
        multiplier = 2.0 ** float(octave_shift)
        synth_features.f0_smoothed = np.where(
            synth_features.is_voiced & (synth_features.f0_smoothed > 0),
            synth_features.f0_smoothed * multiplier,
            0.0,
        )
        synth_features.f0_raw = np.where(
            synth_features.is_voiced & (synth_features.f0_raw > 0),
            synth_features.f0_raw * multiplier,
            0.0,
        )

    # 4. Export CSV and JSON
    csv_path = OUTPUT_WEB_DIR / f"{session_id}_features.csv"
    export_features_to_csv(synth_features, csv_path)

    json_path = OUTPUT_WEB_DIR / f"{session_id}_features.json"
    export_features_to_json(synth_features, json_path)

    # 5. Synthesize output audio (DDSP Neural Synthesizer or Verification Tone)
    synth_wav_path = OUTPUT_WEB_DIR / f"{session_id}_synth.wav"
    violin_ckpt = PROJECT_ROOT / "checkpoints" / "violin" / "best_model.pt"
    flute_ckpt = PROJECT_ROOT / "checkpoints" / "flute" / "best_model.pt"
    trumpet_ckpt = PROJECT_ROOT / "checkpoints" / "trumpet" / "best_model.pt"
    guitar_ckpt = PROJECT_ROOT / "checkpoints" / "guitar" / "best_model.pt"

    if synth_wave in ["violin", "ddsp_violin", "violin_ddsp"] and violin_ckpt.exists():
        from phase2_ddsp.infer import convert_voice_to_instrument
        convert_voice_to_instrument(
            input_audio_path=prep_wav_path,
            checkpoint_path=violin_ckpt,
            output_audio_path=synth_wav_path,
            octave_shift=octave_shift,
            device_override="cpu",
            harmonic_only=True,
        )
    elif synth_wave in ["flute", "ddsp_flute", "flute_ddsp"] and flute_ckpt.exists():
        from phase2_ddsp.infer import convert_voice_to_instrument
        convert_voice_to_instrument(
            input_audio_path=prep_wav_path,
            checkpoint_path=flute_ckpt,
            output_audio_path=synth_wav_path,
            octave_shift=octave_shift,
            device_override="cpu",
            harmonic_only=True,
        )
    elif synth_wave in ["trumpet", "ddsp_trumpet", "trumpet_ddsp"] and trumpet_ckpt.exists():
        from phase2_ddsp.infer import convert_voice_to_instrument
        convert_voice_to_instrument(
            input_audio_path=prep_wav_path,
            checkpoint_path=trumpet_ckpt,
            output_audio_path=synth_wav_path,
            octave_shift=octave_shift,
            device_override="cpu",
            harmonic_only=True,
        )
    elif synth_wave in ["guitar", "ddsp_guitar", "guitar_ddsp", "acoustic_guitar"] and guitar_ckpt.exists():
        from phase2_ddsp.infer import convert_voice_to_instrument
        convert_voice_to_instrument(
            input_audio_path=prep_wav_path,
            checkpoint_path=guitar_ckpt,
            output_audio_path=synth_wav_path,
            octave_shift=octave_shift,
            device_override="cpu",
            harmonic_only=False,
            is_plucked=True,
        )
    else:
        synth_audio = synthesize_verification_tone(
            features=synth_features,
            sr=preprocessed.sample_rate,
            waveform=synth_wave if synth_wave in ["triangle", "sine", "square", "sawtooth"] else "triangle",
            total_duration_sec=preprocessed.duration_sec,
        )
        save_synthesized_audio(synth_wav_path, synth_audio, sr=preprocessed.sample_rate)

    # 6. Generate plot reflecting transposed pitch
    shift_label = f" ({octave_shift:+d} Oct)" if octave_shift != 0 else ""
    plot_path = OUTPUT_WEB_DIR / f"{session_id}_plot.png"
    plot_verification_dashboard(
        audio=preprocessed.audio,
        sr=preprocessed.sample_rate,
        features=synth_features,
        output_path=plot_path,
        title=f"Dashboard: {input_file.name} [{synth_wave.title()}{shift_label}] ({features.metadata['voicing_percentage']:.1f}% Voiced)",
        dpi=200,
    )

    # Metrics computation on transposed pitch
    voiced_pitches = [
        float(p) for p in synth_features.f0_smoothed[synth_features.is_voiced]
        if not np.isnan(p) and p > 0
    ]
    if len(voiced_pitches) > 0:
        min_hz = float(np.min(voiced_pitches))
        max_hz = float(np.max(voiced_pitches))
        lowest_note = librosa.midi_to_note(int(round(librosa.hz_to_midi(min_hz))), unicode=False)
        highest_note = librosa.midi_to_note(int(round(librosa.hz_to_midi(max_hz))), unicode=False)
    else:
        min_hz, max_hz = 0.0, 0.0
        lowest_note, highest_note = "N/A", "N/A"

    return {
        "status": "success",
        "session_id": session_id,
        "metrics": {
            "duration_sec": round(preprocessed.duration_sec, 2),
            "original_duration_sec": round(preprocessed.original_duration_sec, 2),
            "voiced_percentage": round(features.metadata["voicing_percentage"], 1),
            "voiced_frames": features.metadata["voiced_frames_count"],
            "total_frames": features.metadata["frame_count"],
            "min_pitch_hz": round(min_hz, 1),
            "max_pitch_hz": round(max_hz, 1),
            "lowest_note": lowest_note,
            "highest_note": highest_note,
        },
        "urls": {
            "preprocessed_audio": f"/api/files/{prep_wav_path.name}",
            "synth_audio": f"/api/files/{synth_wav_path.name}",
            "plot_image": f"/api/files/{plot_path.name}",
            "features_csv": f"/api/files/{csv_path.name}",
            "features_json": f"/api/files/{json_path.name}",
        },
    }


@app.get("/", response_class=HTMLResponse)
async def get_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return index_file.read_text(encoding="utf-8")


@app.post("/api/analyze")
async def analyze_audio(req: AnalyzeRequest):
    """Receive base64 audio from browser microphone or upload and run extraction pipeline."""
    try:
        session_id = uuid.uuid4().hex[:10]
        # Clean header data if base64 data-url format (data:audio/wav;base64,...)
        raw_b64 = req.audio_base64
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]

        audio_bytes = base64.b64decode(raw_b64)
        if len(audio_bytes) < 100:
            raise HTTPException(status_code=400, detail="Audio file too short or empty.")

        ext = Path(req.filename or "recording.wav").suffix or ".wav"
        input_path = OUTPUT_WEB_DIR / f"{session_id}_input{ext}"
        input_path.write_bytes(audio_bytes)

        res = process_audio_file(
            input_file=input_path,
            session_id=session_id,
            synth_wave=req.synth_wave or "violin",
            octave_shift=req.octave_shift or 0,
            fmin=req.fmin or 65.0,
            fmax=req.fmax or 1100.0,
            top_db=req.top_db or 30.0,
        )
        return res
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/sample")
async def analyze_sample(synth_wave: str = "violin", octave_shift: int = 0):
    """Run analysis on pre-existing sample_humming.wav for instant 1-click testing."""
    sample_path = PROJECT_ROOT / "sample_humming.wav"
    if not sample_path.exists():
        from create_synthetic_sample import generate_humming_sample
        generate_humming_sample(str(sample_path))

    session_id = f"sample_{uuid.uuid4().hex[:6]}"
    return process_audio_file(
        input_file=sample_path,
        session_id=session_id,
        synth_wave=synth_wave,
        octave_shift=octave_shift,
    )


class RegenerateRequest(BaseModel):
    session_id: str
    synth_wave: Optional[str] = "violin"
    octave_shift: Optional[int] = 0
    fmin: Optional[float] = 65.0
    fmax: Optional[float] = 1100.0
    top_db: Optional[float] = 30.0


@app.post("/api/regenerate")
async def regenerate_audio(req: RegenerateRequest):
    """Re-synthesize audio for the current session with updated parameters without re-uploading."""
    try:
        matches = list(OUTPUT_WEB_DIR.glob(f"{req.session_id}_input.*"))
        if matches:
            input_file = matches[0]
        else:
            prep_file = OUTPUT_WEB_DIR / f"{req.session_id}_preprocessed.wav"
            if prep_file.exists():
                input_file = prep_file
            else:
                sample_file = PROJECT_ROOT / "sample_humming.wav"
                if sample_file.exists():
                    input_file = sample_file
                else:
                    raise HTTPException(status_code=404, detail="Session audio not found. Please record or upload again.")

        return process_audio_file(
            input_file=input_file,
            session_id=req.session_id,
            synth_wave=req.synth_wave or "violin",
            octave_shift=req.octave_shift or 0,
            fmin=req.fmin or 65.0,
            fmax=req.fmax or 1100.0,
            top_db=req.top_db or 30.0,
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/files/{filename}")
async def get_output_file(filename: str):
    """Serve generated plots, audio files, and data tables."""
    # Sanitize filename
    safe_name = os.path.basename(filename)
    file_path = OUTPUT_WEB_DIR / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    ext = file_path.suffix.lower()
    media_types = {
        ".wav": "audio/wav",
        ".png": "image/png",
        ".csv": "text/csv",
        ".json": "application/json",
    }
    return FileResponse(file_path, media_type=media_types.get(ext, "application/octet-stream"))


# Mount static assets directory
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def run(host: str = "127.0.0.1", port: int = 8000):
    import uvicorn
    uvicorn.run("web_app.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run()
