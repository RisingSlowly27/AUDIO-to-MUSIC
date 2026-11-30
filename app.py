#!/usr/bin/env python3
"""
Web App launcher for Voice-to-Musical-Instrument Converter.
Usage:
    python app.py
"""

import uvicorn
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    print("=" * 70)
    print("VOICE-TO-MUSICAL-INSTRUMENT STUDIO | PHASE 1")
    print("Starting local server at http://127.0.0.1:8000 ...")
    print("Open your browser and navigate to: http://localhost:8000")
    print("=" * 70)
    uvicorn.run("web_app.server:app", host="127.0.0.1", port=8000, reload=False)
