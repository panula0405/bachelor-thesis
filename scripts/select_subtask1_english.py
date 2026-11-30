#!/usr/bin/env python3
"""Copy English Subtask 1 files from the original releases.

Defaults to a preview. Pass --copy to create the selected dataset.
Uses only the Python standard library; original files are never modified.
"""

import argparse
from pathlib import Path
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ST1_FILES = (
    "subtask-1-annotations.txt",
    "subtask-1-annotations-with-paragraphs.txt",
    "subtask-1-annotations.json",
    "subtask-1-annotations.zip",
    "subtask-1-annotations_json.zip",
    "subtask-1-participant.txt",
)


def select_files(source):
    selected = set()
    for release in sorted(source.iterdir()):
        if not release.is_dir():
            continue
        english_folders = sorted(
            path for path in release.rglob("EN") if path.is_dir()
        )
        if not english_folders:
            print(f"Skipping {release.name}: no EN folder")
            continue
        for english in english_folders:
            selected.update(
                path for path in (english / "raw-documents").rglob("*.txt")
                if path.is_file()
            )
            selected.update(
                path for path in (english / "annotations-st1").rglob("*")
                if path.is_file() and path.name != ".DS_Store"
            )
            for name in ST1_FILES:
                path = english / name
                if path.is_file():
                    selected.add(path)

    readme = source / "1_initial-training-data/subtask1/README_ST1.md"
    if readme.is_file():
        selected.add(readme)
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=PROJECT_ROOT / "data/original",
        help="Original release directory (default: project data/original)",
    )
    parser.add_argument(
        "--destination", type=Path,
        default=PROJECT_ROOT / "data/subtask1_english",
        help="New output directory (must not already exist)",
    )
    parser.add_argument(
        "--copy", action="store_true",
        help="Copy the files; without this flag, only print a preview",
    )
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()
    if not source.is_dir():
        parser.error(f"Source is not a directory: {source}")
    if destination == source or source in destination.parents:
        parser.error("Destination must be outside the original source directory")
    if destination.exists():
        parser.error(f"Destination already exists: {destination}")

    selected = select_files(source)
    if not selected:
        parser.error("No matching files found")
    for path in selected:
        print(path.relative_to(source))
    print(f"\nSelected {len(selected)} files. Destination: {destination}")

    if not args.copy:
        print("Preview only. Pass --copy to copy these files.")
        return

    destination.mkdir(parents=True, exist_ok=False)
    for path in selected:
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    print(f"Copied {len(selected)} files.")


if __name__ == "__main__":
    main()
