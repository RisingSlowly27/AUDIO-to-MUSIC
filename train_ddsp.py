#!/usr/bin/env python3
"""
CLI entrypoint to train DDSP Neural Synthesizer.
Usage:
    python train_ddsp.py --data_dir data/processed/violin --save_dir checkpoints/violin --epochs 100
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase2_ddsp.train import main

if __name__ == "__main__":
    main()
