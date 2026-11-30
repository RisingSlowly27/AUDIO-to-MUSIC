"""
Module entrypoint for verify_extraction.
Re-exports run_verification and main from root verify_extraction.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from verify_extraction import run_verification, main

if __name__ == "__main__":
    main()
