#!/usr/bin/env python3
"""
Guitar Dataset Downloader and Extractor.
Fetches the open-access GuitarSet solo acoustic guitar recordings from Zenodo
(or extracts from a local folder/zip) directly into data/raw/guitar/.
"""

import argparse
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ZENODO_GUITARSET_MIC_URL = (
    "https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1"
)


def download_progress_hook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100.0, downloaded * 100.0 / total_size)
        mb_down = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        sys.stdout.write(f"\rDownloading GuitarSet: {mb_down:.1f} / {mb_total:.1f} MB ({percent:.1f}%)")
        sys.stdout.flush()


def setup_guitar_dataset(
    output_dir: Path,
    source_zip: Path = None,
    filter_solo_only: bool = True,
    max_files: int = None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = source_zip

    if zip_path is None or not zip_path.exists():
        zip_path = Path("data/audio_mono-mic.zip")
        if not zip_path.exists():
            print("=" * 65)
            print("DOWNLOADING GUITARSET (SOLO ACOUSTIC GUITAR)")
            print(f"URL: {ZENODO_GUITARSET_MIC_URL}")
            print(f"Destination: {zip_path}")
            print("=" * 65)
            urllib.request.urlretrieve(
                ZENODO_GUITARSET_MIC_URL,
                str(zip_path),
                reporthook=download_progress_hook,
            )
            print("\n[+] Download completed!")

    print(f"\n[*] Inspecting and extracting solo guitar tracks from: {zip_path}")
    extracted_count = 0
    total_sec = 0.0

    with zipfile.ZipFile(str(zip_path), "r") as z:
        members = z.namelist()
        # Filter for solo microphone wavs
        if filter_solo_only:
            candidates = [m for m in members if m.endswith(".wav") and "_solo" in m and not m.startswith("._")]
        else:
            candidates = [m for m in members if m.endswith(".wav") and not m.startswith("._")]

        candidates.sort()
        if max_files:
            candidates = candidates[:max_files]

        print(f"[*] Found {len(candidates)} solo acoustic guitar recordings to extract.")
        for member_name in candidates:
            filename = Path(member_name).name
            dest_file = output_dir / filename
            with z.open(member_name) as source, open(dest_file, "wb") as target:
                shutil.copyfileobj(source, target)
            extracted_count += 1

    print("-" * 65)
    print(f"[+] Successfully extracted {extracted_count} guitar audio files into: {output_dir}")
    print("=" * 65)
    return extracted_count


def main():
    parser = argparse.ArgumentParser(description="Download & prepare GuitarSet solo audio.")
    parser.add_argument("--output_dir", "-o", default="data/raw/guitar", help="Destination folder")
    parser.add_argument("--zip_path", "-z", default=None, help="Local zip file path if already downloaded")
    parser.add_argument("--all_stems", action="store_true", help="Extract all accompaniment + solo files")
    parser.add_argument("--max_files", type=int, default=None, help="Limit number of extracted files")
    args = parser.parse_args()

    setup_guitar_dataset(
        output_dir=Path(args.output_dir),
        source_zip=Path(args.zip_path) if args.zip_path else None,
        filter_solo_only=not args.all_stems,
        max_files=args.max_files,
    )


if __name__ == "__main__":
    main()
