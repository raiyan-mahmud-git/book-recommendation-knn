"""Download and extract the Book-Crossings dataset into data/."""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = "https://cdn.freecodecamp.org/project-data/books/book-crossings.zip"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EXPECTED_FILES = ("BX-Books.csv", "BX-Book-Ratings.csv", "BX-Users.csv")


def download_book_crossings(data_dir: Path = DEFAULT_DATA_DIR, force: bool = False) -> Path:
    """Download and unzip the Book-Crossings dataset into ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "book-crossings.zip"

    already_extracted = all((data_dir / name).exists() for name in EXPECTED_FILES)
    if already_extracted and not force:
        print(f"Dataset already exists in {data_dir}. Use --force to re-download.")
        return data_dir

    print(f"Downloading {DATASET_URL} -> {zip_path} ...")
    req = urllib.request.Request(
        DATASET_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; bookrec-downloader/1.0)"},
    )
    with urllib.request.urlopen(req) as resp, zip_path.open("wb") as out:
        out.write(resp.read())

    print(f"Extracting {zip_path} -> {data_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)

    print("Done.")
    return data_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Book-Crossings dataset.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Target directory for dataset files (default: data/).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing files.",
    )
    args = parser.parse_args()
    download_book_crossings(data_dir=args.data_dir, force=args.force)


if __name__ == "__main__":
    main()
