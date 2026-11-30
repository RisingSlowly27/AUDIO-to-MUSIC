#!/usr/bin/env python3
"""
CLI Entrypoint for Phase 2A DDSP Dataset Preparation.
Usage:
    python prepare_dataset.py --input_dir data/raw/violin --output_dir data/processed/violin --augment
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase2_ddsp.prepare_dataset import main

if __name__ == "__main__":
    main()
