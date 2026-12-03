#!/usr/bin/env python3
"""Recover the CURRENT base-image split without modifying any dataset images.

First uses the historical data/metadata_base.csv if it still exists and agrees
with the already-built source dataset. Otherwise reconstructs metadata/base_split.csv
from the existing data/fire_accessibility_source/images/{train,val,test}/base_*.

The reconstructed file documents the CURRENT split, not independently the
historical split. Never re-randomizes images or edits labels/model weights.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
from collections import Counter
from pathlib import Path

SPLITS = ("train", "val", "test")
EXPECTED = {"train": 123, "val": 26, "test": 27}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
BASE_RE = re.compile(r"^base_\d+$", flags=re.IGNORECASE)
SYN_RE = re.compile(r"^(base_\d+)_S\d+$", flags=re.IGNORECASE)


def current_source_rows(root: Path) -> list[dict[str, str]]:
    parent = root / "data/fire_accessibility_source/images"
    rows = []
    for split in SPLITS:
        folder = parent / split
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing source images: {folder}")
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and BASE_RE.fullmatch(path.stem):
                rows.append({"base_id": path.stem.lower(), "file_name": path.name, "split": split})
    counts = Counter(row["split"] for row in rows)
    if dict(counts) != EXPECTED:
        raise RuntimeError(f"Base counts {dict(counts)} do not match expected {EXPECTED}; no file written")
    base_ids = [r["base_id"] for r in rows]
    if len(base_ids) != len(set(base_ids)):
        raise RuntimeError("Duplicate base ID across source splits; no file written")
    return rows


def get_historical_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"base_id", "file_name", "split"} <= set(reader.fieldnames or []):
            raise RuntimeError(f"Invalid historical CSV columns in {path}")
        return list(reader)


def same_splits(rows_a: list[dict], rows_b: list[dict]) -> bool:
    return {(r["base_id"].lower(), r["split"].lower()) for r in rows_a} == {
        (r["base_id"].lower(), r["split"].lower()) for r in rows_b
    }


def check_synthetic_parents(root: Path, rows: list[dict]) -> tuple[list[str], int]:
    mapping = {r["base_id"]: r["split"] for r in rows}
    folder = root / "data/fire_accessibility_source/images/train"
    syn = sorted(p for p in folder.iterdir() if p.is_file() and SYN_RE.fullmatch(p.stem))
    findings = []
    for path in syn:
        base_id = SYN_RE.fullmatch(path.stem).group(1).lower()
        origin = mapping.get(base_id)
        if origin is None:
            findings.append(f"UNKNOWN: {path.name} -> {base_id} is absent from base split")
        elif origin != "train":
            findings.append(f"LEAKAGE: {path.name} (train) is derived from {base_id} ({origin})")
    return findings, len(syn)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    original = root / "data/metadata_base.csv"
    destination = root / "metadata/base_split.csv"
    current_rows = current_source_rows(root)

    print("Current base images:", len(current_rows), EXPECTED)
    if destination.exists():
        print("Already exists; no changes:", destination)
        return

    if original.exists():
        historical_rows = get_historical_rows(original)
        if not same_splits(historical_rows, current_rows):
            raise RuntimeError("Historical data/metadata_base.csv disagrees with current source split. Stop and investigate; no file written.")
        mode = "historical_original_copy"
    else:
        mode = "reconstructed_from_current_source"

    issues, n = check_synthetic_parents(root, current_rows)
    print(f"Synthetic images in train: {n}")
    if issues:
        print(f"Synthetic parent findings: {len(issues)}")
        for issue in issues:
            print("  ", issue)
    else:
        print("Synthetic parents: all traced to base train split")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if original.exists():
        shutil.copy2(original, destination)
    else:
        # Provenance is explicit: this file does NOT claim historical independence.
        with destination.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["base_id", "file_name", "split", "provenance"])
            writer.writeheader()
            for row in current_rows:
                writer.writerow({**row, "provenance": mode})
    print("Saved:", destination)
    print("Provenance:", mode)
    if mode == "reconstructed_from_current_source":
        print("NOTE: This records CURRENT source split, not independently proven original historical split.")
    print("Next: python scripts/diagnostics/audit_dataset_integrity.py --root .")


if __name__ == "__main__":
    main()
