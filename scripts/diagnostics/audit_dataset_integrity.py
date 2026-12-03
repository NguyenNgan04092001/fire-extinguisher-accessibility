#!/usr/bin/env python3
"""Read-only provenance/split audit for fire-extinguisher-accessibility.

Run from repository root:
    python scripts/diagnostics/audit_dataset_integrity.py --root .

Creates reports in results/diagnostics/dataset_audit/ and NEVER changes data,
labels, original manifests, split assignments or model weights.

Checks exact duplicates and known source-base families, NOT scene identity or
perceptual near-duplicates. Those require a manual source/scene manifest.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SYNTH_RE = re.compile(r"^(base_\d+)_S\d+$", re.I)
BASE_RE = re.compile(r"^(base_\d+)$", re.I)
AUG_RE = re.compile(r"^(.*)_aug\d+$", re.I)
EXPECTED = {"base": 176, "synthetic": 53, "supplementary": 14, "v3": 28}


def csv_rows(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS) if folder.is_dir() else []


def strip_augmentation(stem: str):
    match = AUG_RE.fullmatch(stem)
    return match.group(1) if match else stem


def classify(stem: str):
    stem = strip_augmentation(stem)
    if SYNTH_RE.fullmatch(stem):
        return "synthetic"
    if BASE_RE.fullmatch(stem):
        return "base"
    if stem.startswith("real_"):
        return "supplementary"
    if stem.startswith("v3_"):
        return "v3"
    return "unknown"


def parent_id(stem: str):
    stem = strip_augmentation(stem)
    match = re.match(r"^(base_\d+)(?:_S\d+)?$", stem, re.I)
    if match:
        return match.group(1).lower()
    return stem.lower()


def digest(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def add(issues: list, severity: str, code: str, detail: str, evidence: str = ""):
    issues.append(dict(severity=severity, code=code, detail=detail, evidence=evidence))


def scan_split_dataset(root: Path, issues: list, *, dataset_name: str):
    records = []
    if not root.exists():
        add(issues, "INFO", "DATASET_NOT_LOCAL", f"Cannot inspect {dataset_name}: directory missing", str(root))
        return records
    for split in SPLITS:
        folder = root / "images" / split
        label_folder = root / "labels" / split
        image_set = images(folder)
        stems = {p.stem for p in image_set}
        labels = {p.stem for p in label_folder.glob("*.txt")} if label_folder.is_dir() else set()
        if not folder.is_dir():
            add(issues, "ERROR", "MISSING_IMAGE_SPLIT", f"{dataset_name}: missing {split} images", str(folder))
        if not label_folder.is_dir():
            add(issues, "ERROR", "MISSING_LABEL_SPLIT", f"{dataset_name}: missing {split} labels", str(label_folder))
        for stem in sorted(stems - labels):
            add(issues, "ERROR", "LABEL_MISSING", f"{dataset_name}/{split}: no label for {stem}")
        for stem in sorted(labels - stems):
            add(issues, "WARNING", "IMAGE_MISSING", f"{dataset_name}/{split}: label without image {stem}")
        for p in image_set:
            records.append({"dataset": dataset_name, "split": split, "file": p.name,
                            "path": str(p), "component": classify(p.stem),
                            "parent_id": parent_id(p.stem), "stem": p.stem,
                            "is_augmented": bool(AUG_RE.fullmatch(p.stem))})
    return records


def known_base_splits(root: Path, base: list, issues: list):
    mapping = defaultdict(set)
    for rec in base:
        if rec["component"] == "base":
            mapping[rec["parent_id"]].add(rec["split"])
    for csv_name in ("metadata/base_split.csv", "data/metadata_base.csv"):
        path = root / csv_name
        if not path.exists():
            continue
        for row in csv_rows(path):
            k = (row.get("base_id") or Path(row.get("file_name", "")).stem).strip().lower()
            split = row.get("split", "").strip().lower()
            if not k or split not in SPLITS:
                add(issues, "WARNING", "BAD_BASE_MANIFEST_ROW", f"Bad base manifest row: {row}", csv_name)
                continue
            mapping[k].add(split)
    for base_id, splits in mapping.items():
        if len(splits) > 1:
            add(issues, "CRITICAL", "BASE_SPLIT_CONFLICT", f"Base {base_id} maps to several splits: {sorted(splits)}")
    return mapping


def audit_family_leakage(records, issues, dataset_name):
    groups = defaultdict(lambda: defaultdict(list))
    for rec in records:
        # Same base photo, with any synthetic or augmentation, must remain one split.
        if rec["component"] in {"base", "synthetic"}:
            groups[rec["parent_id"]][rec["split"]].append(rec["file"])
    for base, by_split in groups.items():
        if len(by_split) > 1:
            files = "; ".join(f"{s}: {', '.join(v[:3])}" for s, v in sorted(by_split.items()))
            add(issues, "CRITICAL", "SOURCE_FAMILY_SPLIT_LEAKAGE",
                f"{dataset_name}: derivatives of {base} appear in {sorted(by_split)}", files)
    return len(groups)


def audit_exact_duplicates(records, issues, dataset_name, *, do_hash=True):
    if not do_hash:
        return
    hashes = defaultdict(lambda: defaultdict(list))
    for rec in records:
        p = Path(rec["path"])
        try:
            hashes[digest(p)][rec["split"]].append(rec["file"])
        except OSError as exc:
            add(issues, "WARNING", "HASH_FAILED", str(exc), str(p))
    for sha, by_split in hashes.items():
        if len(by_split) > 1:
            files = "; ".join(f"{s}: {', '.join(v[:4])}" for s, v in sorted(by_split.items()))
            add(issues, "CRITICAL", "EXACT_DUPLICATE_CROSS_SPLIT",
                f"{dataset_name}: identical image bytes in multiple splits (SHA256={sha[:12]})", files)


def audit_syn_parent(root, source, base_splits, issues):
    syn = [r for r in source if r["component"] == "synthetic"]
    if not syn:
        # If source output is absent, infer intended allocation from tracked labels and builder code.
        for p in sorted((root / "annotations/cvat_synthetic/labels/train").glob("*.txt")):
            syn.append({"file": p.name, "split": "train", "parent_id": parent_id(p.stem)})
        if syn:
            add(issues, "INFO", "INFERRED_SYN_SPLIT", "Source dataset absent: synthetic split inferred as train from build_source_dataset.py and tracked labels")
    if not syn:
        add(issues, "WARNING", "SYN_NOT_FOUND", "No synthetic images/labels found to check parent split")
    for rec in syn:
        parent = rec["parent_id"]
        if not BASE_RE.fullmatch(parent):
            add(issues, "WARNING", "SYN_PARENT_UNKNOWN", f"Cannot identify base parent for {rec['file']}")
            continue
        psplits = base_splits.get(parent)
        if not psplits:
            add(issues, "WARNING", "SYN_PARENT_SPLIT_UNKNOWN", f"Missing base split for {rec['file']} -> {parent}")
        elif rec["split"] not in psplits:
            add(issues, "CRITICAL", "SYN_BASE_SPLIT_LEAKAGE",
                f"Synthetic {rec['file']} is in {rec['split']} but its source {parent} is in {sorted(psplits)}")
    return len(syn)


def audit_augmented(source, augmented, issues):
    if not augmented:
        return
    source_names = {r["stem"]: r["split"] for r in source}
    for r in augmented:
        original = strip_augmentation(r["stem"])
        if r["is_augmented"] and r["split"] != "train":
            add(issues, "CRITICAL", "AUGMENTED_IN_EVAL", f"Augmented file in {r['split']}: {r['file']}")
        if source_names and original in source_names and source_names[original] != r["split"]:
            add(issues, "CRITICAL", "AUG_SOURCE_SPLIT_LEAKAGE",
                f"Augmented {r['file']} in {r['split']} but original {original} in {source_names[original]}")
        elif source_names and original not in source_names:
            add(issues, "WARNING", "AUG_PARENT_MISSING", f"Augmented {r['file']} cannot be traced into source dataset")


def audit_manifests(root, source, issues):
    actual = {(r["component"], r["stem"]): r["split"] for r in source}
    checks = [("metadata/real_extension_v3.csv", "v3"),
              ("metadata/additional_real_split.csv", "supplementary")]
    for name, comp in checks:
        rows = csv_rows(root / name)
        if not rows:
            add(issues, "WARNING", "MANIFEST_MISSING", f"No rows for {name}")
            continue
        for row in rows:
            stem = Path(row.get("file_name", "")).stem
            intended = row.get("split", "")
            if intended not in SPLITS:
                add(issues, "ERROR", "BAD_MANIFEST_SPLIT", f"{name}: {stem} split={intended}")
            if source and (comp, stem) not in actual:
                add(issues, "ERROR", "MANIFEST_IMAGE_MISSING", f"{name}: {stem} not present in source dataset")
            if (comp, stem) in actual and actual[(comp, stem)] != intended:
                add(issues, "CRITICAL", "MANIFEST_SPLIT_CONFLICT", f"{name}: {stem} intended {intended}, actual {actual[(comp, stem)]}")


def audit_classification(root, issues):
    qr = csv_rows(root / "results/final/qr_synthetic_instances.csv")
    gt = csv_rows(root / "results/final/accessibility_gt.csv")
    report = {"qr_instances": len(qr), "gt_instances": len(gt)}
    if not qr or not gt:
        add(issues, "WARNING", "CLASSIFICATION_CSV_MISSING", "Cannot confirm 61 samples from results/final CSVs")
        return report
    k1 = [(r.get("image"), r.get("instance_id")) for r in qr]
    k2 = [(r.get("image"), r.get("instance_id")) for r in gt]
    if len(k1) != len(set(k1)) or len(k2) != len(set(k2)):
        add(issues, "CRITICAL", "CLASSIFICATION_DUPLICATE_IDS", "Duplicate (image, instance_id) in QR or GT")
    if set(k1) != set(k2):
        add(issues, "ERROR", "CLASSIFICATION_JOIN_MISMATCH",
            f"QR-only {len(set(k1)-set(k2))}, GT-only {len(set(k2)-set(k1))}")
    families = defaultdict(set)
    for r in qr:
        families[r.get("base") or parent_id(Path(r["image"]).stem)].add(r["image"])
    repeated = {k: len(v) for k, v in families.items() if len(v) > 1}
    if repeated:
        add(issues, "WARNING", "CLASSIFICATION_BASE_REPEATS",
            f"Distinct synthetic images share base family: {str(list(repeated.items())[:5])}")
    report.update({"unique_images": len(set(r["image"] for r in qr)),
                   "unique_base_families": len(families),
                   "label_distribution": dict(Counter(r.get("accessibility_gt", "") for r in gt))})
    return report


def count_categories(records):
    summary = {s: dict(Counter(r["component"] for r in records if r["split"] == s)) for s in SPLITS}
    return {"total": len(records), "splits": summary, "components": dict(Counter(r["component"] for r in records))}


def save_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root")
    parser.add_argument("--output", type=Path, default=Path("results/diagnostics/dataset_audit"))
    parser.add_argument("--no-hash", action="store_true", help="Skip byte-level duplicate check")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    issues = []

    base = scan_split_dataset(root / "data/base_yolo", issues, dataset_name="base_yolo")
    source = scan_split_dataset(root / "data/fire_accessibility_source", issues, dataset_name="source")
    augmented = scan_split_dataset(root / "data/fire_accessibility_augmented", issues, dataset_name="augmented")

    base_splits = known_base_splits(root, base, issues)
    n_syn = audit_syn_parent(root, source, base_splits, issues)
    audit_family_leakage(source, issues, "source")
    audit_family_leakage(augmented, issues, "augmented")
    audit_augmented(source, augmented, issues)
    audit_manifests(root, source, issues)
    audit_exact_duplicates(source, issues, "source", do_hash=not args.no_hash)
    # Avoid hashing 1102 augmented images by default; family/parent split is the main check.
    classification = audit_classification(root, issues)

    summary = {"base": count_categories(base), "source": count_categories(source),
               "augmented": count_categories(augmented), "synthetic_checked": n_syn,
               "classification": classification}
    if source:
        for comp, wanted in EXPECTED.items():
            observed = summary["source"]["components"].get(comp, 0)
            if observed != wanted:
                add(issues, "WARNING", "COMPONENT_COUNT_MISMATCH",
                    f"source {comp}: {observed}, expected {wanted}")
        if summary["source"]["total"] != 271:
            add(issues, "WARNING", "SOURCE_TOTAL_MISMATCH",
                f"source count {summary['source']['total']} (expected 271)")
    if augmented and len(augmented) != 1177:
        add(issues, "WARNING", "AUG_TOTAL_MISMATCH",
            f"augmented count {len(augmented)} (expected 1177)")
    if not base_splits:
        add(issues, "WARNING", "BASE_SPLIT_UNVERIFIED",
            "No base split data. Copy historical data/metadata_base.csv (do not regenerate) or restore data/base_yolo")
    add(issues, "INFO", "SCENE_LEAKAGE_UNCHECKED",
        "Exact hashes and base IDs cannot prove different filenames show the same scene; manual scene_id audit is needed")

    counts = dict(Counter(x["severity"] for x in issues))
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "issues.csv", issues, ["severity", "code", "detail", "evidence"])
    save_csv(output / "source_manifest.csv", source,
             ["dataset", "split", "file", "path", "component", "parent_id", "stem", "is_augmented"])
    (output / "summary.json").write_text(json.dumps({"summary": summary, "issue_counts": counts},
                                                  indent=2, ensure_ascii=False), encoding="utf-8")
    print("P0 DATASET INTEGRITY AUDIT")
    print("Source images:", len(source), "(expected 271)")
    print("Augmented images:", len(augmented), "(expected 1177)")
    print("Synthetic entries checked:", n_syn)
    print("Classification:", classification)
    print("Issues:", counts)
    print("Reports saved at:", output)
    print("WARNING: only observed and documented source families were checked; same-scene photographs need manual review.")
    for issue in issues:
        if issue["severity"] == "CRITICAL":
            print("[CRITICAL]", issue["detail"])


if __name__ == "__main__":
    main()
