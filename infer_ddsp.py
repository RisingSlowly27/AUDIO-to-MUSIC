#!/usr/bin/env python3
"""
CLI entrypoint to run Voice-to-Instrument DDSP synthesis inference.
Usage:
    python infer_ddsp.py --input sample_humming.wav --checkpoint checkpoints/violin/best_model.pt --octave_shift 1 --output violin_humming.wav
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase2_ddsp.infer import main

if __name__ == "__main__":
    main()
