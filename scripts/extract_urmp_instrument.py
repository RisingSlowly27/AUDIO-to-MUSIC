#!/usr/bin/env python3
"""
URMP Solo Instrument Stem Extractor.
Extracts ONLY isolated solo instrument stems (AuSep_*.wav) for a target instrument
directly from compressed URMP archive(s) (e.g. .tar.gz, .zip, .tar, .tgz) without
unpacking unrelated videos, ensemble mixes (AuMix_*), or other instruments.

Usage:
    python scripts/extract_urmp_instrument.py --instrument violin
    python scripts/extract_urmp_instrument.py --instrument flute --archive_path data/Dataset.tar.gz
"""

import argparse
import os
import re
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import soundfile as sf

# Standard URMP Instrument Code Dictionary
INSTRUMENT_CODES: Dict[str, str] = {
    "violin": "vn",
    "flute": "fl",
    "trumpet": "tpt",
    "tpt": "tpt",
    "tp": "tpt",
    "saxophone": "sax",
    "sax": "sax",
    "cello": "vc",
    "clarinet": "cl",
    "oboe": "ob",
    "bassoon": "bn",
    "horn": "hn",
    "french_horn": "hn",
    "trombone": "tbn",
    "tuba": "tba",
    "viola": "va",
    "double_bass": "db",
    "bass": "db",
}


def find_archive_in_data(data_dir: Path) -> Optional[Path]:
    """Search for supported compressed dataset archives in the data directory."""
    supported_patterns = [
        "Dataset.tar.gz",
        "*.tar.gz",
        "*.tgz",
        "*.tar",
        "*.zip",
        "*.tar.bz2",
    ]
    for pattern in supported_patterns:
        matches = list(data_dir.glob(pattern))
        if matches:
            # Sort by file size descending (prefer main dataset archive)
            matches.sort(key=lambda p: p.stat().st_size, reverse=True)
            return matches[0]
    return None


def is_target_solo_stem(
    entry_path: str,
    instrument_code: str,
) -> bool:
    """
    Strict filter for isolated single-instrument audio stems:
    - Basename must start with 'AuSep_' and end with '.wav'
    - Strictly ignore 'AuMix_' ensemble mixes, .mid, .mp4, .txt
    - Strictly ignore macOS resource forks ('__MACOSX', '._*')
    - Must contain the instrument code token (e.g. '_vn_')
    """
    clean_path = entry_path.replace("\\", "/")
    parts = clean_path.split("/")
    basename = parts[-1]

    # Ignore macOS hidden metadata and resource forks
    if "__MACOSX" in clean_path or basename.startswith("._") or basename.startswith("."):
        return False

    # Must be .wav file
    if not basename.lower().endswith(".wav"):
        return False

    # Must start with AuSep_ (isolated stem) - ignore AuMix_
    if not basename.startswith("AuSep_"):
        return False

    # Check for instrument code in filename (e.g. "_vn_")
    # In URMP: AuSep_<track>_<inst>_<piece_id>_<title>.wav
    code = instrument_code.lower().strip()
    code_token = f"_{code}_"

    if code_token in basename.lower():
        return True

    # Secondary check: token split by '_'
    tokens = [t.lower() for t in basename.replace(".wav", "").split("_")]
    if code in tokens:
        return True

    return False


def clean_synthetic_files(target_dir: Path):
    """Remove any leftover synthetic test audio files before extracting real files."""
    if not target_dir.exists():
        return

    synthetic_patterns = [
        "violin_etude_*.wav",
        "violin_cantabile_*.wav",
        "sample_*.wav",
        "synthetic_*.wav",
        "test_*.wav",
    ]
    removed_count = 0
    for pattern in synthetic_patterns:
        for f in target_dir.glob(pattern):
            try:
                f.unlink()
                removed_count += 1
            except Exception as e:
                print(f"[!] Warning: Could not remove {f.name}: {e}")

    if removed_count > 0:
        print(f"[*] Cleaned {removed_count} leftover synthetic test file(s) from {target_dir}")


def extract_from_tar(
    archive_path: Path,
    output_dir: Path,
    instrument_code: str,
) -> List[Tuple[Path, float]]:
    """
    Stream and extract matching solo stems from a tar/tar.gz archive.
    Uses 'r|*' streaming to avoid loading or decompressing unrelated 12GB files.
    """
    extracted_files: List[Tuple[Path, float]] = []

    # Choose streaming compression mode
    mode = "r|gz" if archive_path.suffix.lower() in [".gz", ".tgz"] else "r|*"
    print(f"[*] Opening archive in streaming mode ({mode}): {archive_path.name} ...")

    with tarfile.open(str(archive_path), mode) as tar:
        for member in tar:
            if not member.isfile():
                continue

            if is_target_solo_stem(member.name, instrument_code):
                basename = Path(member.name).name
                dest_path = output_dir / basename

                # If collision occurs, prefix with parent piece folder
                if dest_path.exists():
                    parent_part = Path(member.name).parent.name
                    dest_path = output_dir / f"{parent_part}_{basename}"

                # Stream member contents directly to destination file
                f_in = tar.extractfile(member)
                if f_in is not None:
                    with open(dest_path, "wb") as f_out:
                        shutil.copyfileobj(f_in, f_out)

                    # Compute duration
                    try:
                        info = sf.info(str(dest_path))
                        dur = float(info.duration)
                    except Exception:
                        dur = 0.0

                    extracted_files.append((dest_path, dur))
                    print(f"    [+] Extracted: {dest_path.name:<40} ({dur:.1f}s | {member.size / 1024 / 1024:.2f} MB)")

    return extracted_files


def extract_from_zip(
    archive_path: Path,
    output_dir: Path,
    instrument_code: str,
) -> List[Tuple[Path, float]]:
    """Extract matching solo stems from a zip archive."""
    extracted_files: List[Tuple[Path, float]] = []
    print(f"[*] Opening zip archive: {archive_path.name} ...")

    with zipfile.ZipFile(str(archive_path), "r") as zf:
        for member_name in zf.namelist():
            if is_target_solo_stem(member_name, instrument_code):
                basename = Path(member_name).name
                dest_path = output_dir / basename

                if dest_path.exists():
                    parent_part = Path(member_name).parent.name
                    dest_path = output_dir / f"{parent_part}_{basename}"

                with zf.open(member_name) as f_in, open(dest_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)

                try:
                    info = sf.info(str(dest_path))
                    dur = float(info.duration)
                except Exception:
                    dur = 0.0

                extracted_files.append((dest_path, dur))
                print(f"    [+] Extracted: {dest_path.name:<40} ({dur:.1f}s)")

    return extracted_files


def run_extraction(
    instrument_name: str,
    instrument_code: Optional[str] = None,
    archive_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    clean: bool = True,
) -> List[Tuple[Path, float]]:
    """Main extraction routine."""
    start_time = time.time()
    inst_name = instrument_name.lower().strip()

    # Resolve instrument code
    code = instrument_code.lower().strip() if instrument_code else INSTRUMENT_CODES.get(inst_name)
    if not code:
        raise ValueError(
            f"Unknown instrument '{instrument_name}'. Available standard instruments: "
            f"{', '.join(INSTRUMENT_CODES.keys())} or specify --code explicitly."
        )

    # Locate archive
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    if archive_path:
        arch = Path(archive_path).resolve()
        if not arch.is_file():
            raise FileNotFoundError(f"Specified archive not found: {arch}")
    else:
        arch = find_archive_in_data(data_dir)
        if not arch:
            raise FileNotFoundError(
                f"No compressed archive (.tar.gz, .zip, etc.) found in {data_dir}"
            )

    # Resolve output directory
    if output_dir:
        out_dir = Path(output_dir).resolve()
    else:
        out_dir = data_dir / "raw" / inst_name

    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("URMP SOLO INSTRUMENT STEM EXTRACTOR")
    print("=" * 70)
    print(f"[*] Target Instrument: {inst_name.capitalize()} (code: '{code}')")
    print(f"[*] Archive Source   : {arch} ({arch.stat().st_size / 1024 / 1024 / 1024:.2f} GB)")
    print(f"[*] Destination Dir  : {out_dir}")
    print("-" * 70)

    # Clean leftover test files if requested
    if clean:
        clean_synthetic_files(out_dir)

    # Perform selective extraction
    arch_name = arch.name.lower()
    if arch_name.endswith(".zip"):
        extracted = extract_from_zip(arch, out_dir, code)
    else:
        # Handles .tar.gz, .tgz, .tar, .tar.bz2
        extracted = extract_from_tar(arch, out_dir, code)

    elapsed = time.time() - start_time
    total_sec = sum(dur for _, dur in extracted)
    total_min = total_sec / 60.0

    print("-" * 70)
    print("EXTRACTION SUMMARY")
    print("-" * 70)
    print(f"[*] Total Files Extracted  : {len(extracted)} files")
    print(f"[*] Total Audio Duration   : {total_sec:.1f} seconds ({total_min:.2f} minutes)")
    if extracted:
        avg_dur = total_sec / len(extracted)
        print(f"[*] Average Track Duration : {avg_dur:.1f} seconds")
    print(f"[*] Extraction Time Elapsed: {elapsed:.2f} seconds")
    print(f"[*] Target Directory       : {out_dir}")
    print("=" * 70)

    return extracted


def main():
    parser = argparse.ArgumentParser(
        description="Extract only solo instrument stems (AuSep_*.wav) from URMP archive."
    )
    parser.add_argument(
        "--instrument",
        "-i",
        type=str,
        default="violin",
        help="Target instrument name (e.g. violin, flute, trumpet, cello, sax). Default: violin.",
    )
    parser.add_argument(
        "--code",
        "-c",
        type=str,
        default=None,
        help="Optional explicit URMP instrument code (e.g. vn, fl, tp, vc, sax).",
    )
    parser.add_argument(
        "--archive_path",
        "-a",
        type=str,
        default=None,
        help="Path to compressed archive (default: auto-detected in data/).",
    )
    parser.add_argument(
        "--output_dir",
        "-o",
        type=str,
        default=None,
        help="Output directory (default: data/raw/<instrument>/).",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not remove existing synthetic test files in target directory.",
    )

    args = parser.parse_args()

    try:
        extracted = run_extraction(
            instrument_name=args.instrument,
            instrument_code=args.code,
            archive_path=args.archive_path,
            output_dir=args.output_dir,
            clean=not args.no_clean,
        )
        if not extracted:
            print(f"[!] Warning: No matching stems found for instrument code.")
            sys.exit(1)
    except Exception as e:
        print(f"\n[!] Error during extraction: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
