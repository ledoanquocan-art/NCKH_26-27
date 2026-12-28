"""Source-level split and manifest generation with output video verification."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Any

from dataset_osn import OSNDegradationSimulator, VIDEO_EXTENSIONS
from preprocessing import probe_video_metadata

MANIFEST_FIELDS = [
    "source_video_id",
    "identity_id",
    "label",
    "label_name",
    "split",
    "variant_id",
    "condition_name",
    "split_tag",
    "codec",
    "crf",
    "width",
    "height",
    "fps",
    "duration",
    "frame_count",
    "transformations",
    "num_encoding_hops",
    "random_seed",
    "file_path",
    "source_path",
    "source_dataset",
]


def extract_source_group_id(file_path: Path, dataset_type: str = "generic") -> tuple[str, str]:
    """
    Extract (source_video_id, identity_id) so all variants and forged derivatives of
    the same source person/video stay in the same train/val/test split.
    """
    stem = file_path.stem
    kind = dataset_type.lower()

    if kind == "faceforensics":
        # FaceForensics++ videos use `XXX` (real) or `XXX_YYY` (manipulated target_source)
        match = re.match(r"^(\d{3})(?:_(\d{3}))?", stem)
        if match:
            target_id = match.group(1)
            return target_id, target_id

    if kind == "celebdf":
        # Celeb-DF often uses `idX_0001` or `idX_idY_0001`
        match = re.match(r"^(id\d+)", stem)
        if match:
            return stem, match.group(1)

    return stem, stem


def discover_source_videos(
    root_dir: str | Path,
    dataset_type: str = "generic",
    source_dataset_name: str | None = None,
) -> list[dict[str, Any]]:
    """Scan `root_dir/real/*` and `root_dir/fake/*` for source videos."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Source directory not found: {root}")

    dataset_label = source_dataset_name or dataset_type
    records: list[dict[str, Any]] = []

    for label_dir, label_val, label_name in [("real", 0, "REAL"), ("fake", 1, "FAKE")]:
        class_dir = root / label_dir
        if not class_dir.exists():
            continue
        for item in sorted(class_dir.rglob("*")):
            if item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS:
                source_id, identity_id = extract_source_group_id(item, dataset_type=dataset_type)
                records.append(
                    {
                        "source_video_id": source_id,
                        "identity_id": identity_id,
                        "label": label_val,
                        "label_name": label_name,
                        "source_path": str(item.resolve()),
                        "source_dataset": dataset_label,
                    }
                )

    if not records:
        raise ValueError(f"No video files found under {root}/real or {root}/fake")
    return records


def assign_group_splits(
    records: list[dict[str, Any]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    group_by: str = "identity_id",
) -> dict[str, str]:
    """
    Assign each unique group (`identity_id` or `source_video_id`) to train/val/test
    before generating degraded variants, guaranteeing zero cross-split leakage.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-5:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    group_labels: dict[str, set[int]] = {}
    for rec in records:
        gid = str(rec[group_by])
        group_labels.setdefault(gid, set()).add(int(rec["label"]))

    # Stratify groups by dominant label when groups are pure
    buckets: dict[int, list[str]] = {0: [], 1: [], 2: []}
    for gid in sorted(group_labels.keys()):
        labels = group_labels[gid]
        bucket_key = next(iter(labels)) if len(labels) == 1 else 2
        buckets[bucket_key].append(gid)

    rng = random.Random(seed)
    group_to_split: dict[str, str] = {}

    for bucket_gids in buckets.values():
        if not bucket_gids:
            continue
        rng.shuffle(bucket_gids)
        n = len(bucket_gids)
        if n == 1:
            group_to_split[bucket_gids[0]] = "train"
            continue

        n_train = max(1, int(round(n * train_ratio)))
        n_val = int(round(n * val_ratio))
        if val_ratio > 0 and n >= 3 and n_val == 0:
            n_val = 1
        if test_ratio > 0 and n >= 2 and (n - n_train - n_val) <= 0:
            if n_train > 1:
                n_train -= 1
            elif n_val > 1:
                n_val -= 1

        for idx, gid in enumerate(bucket_gids):
            if idx < n_train:
                group_to_split[gid] = "train"
            elif idx < n_train + n_val:
                group_to_split[gid] = "val"
            else:
                group_to_split[gid] = "test"

    verify_no_split_leakage(records, group_to_split, group_by=group_by)
    return group_to_split


def verify_no_split_leakage(
    records: list[dict[str, Any]],
    group_to_split: dict[str, str],
    group_by: str = "identity_id",
) -> None:
    """Assert that train, val, and test share zero source/identity IDs."""
    split_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for rec in records:
        gid = str(rec[group_by])
        split_name = group_to_split[gid]
        split_groups[split_name].add(gid)

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = split_groups[a] & split_groups[b]
        if overlap:
            raise AssertionError(f"Data leakage detected between {a} and {b} for {group_by}: {sorted(overlap)[:5]}")


def build_manifest(
    root_dir: str | Path,
    output_dir: str | Path,
    dataset_type: str = "generic",
    source_dataset_name: str | None = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    conditions: list[dict[str, Any]] | None = None,
    apply_conditions_to_splits: tuple[str, ...] = ("val", "test"),
    generate_variants: bool = False,
) -> dict[str, Path]:
    """
    Create source-grouped train/val/test splits and optionally materialize degraded
    evaluation variants, probing each output video and saving manifest.csv / manifest.json.
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    records = discover_source_videos(
        root_dir=root_dir,
        dataset_type=dataset_type,
        source_dataset_name=source_dataset_name,
    )
    group_to_split = assign_group_splits(
        records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        group_by="identity_id",
    )

    simulator = OSNDegradationSimulator()
    cond_list = conditions or [
        {"name": "reference", "split_tag": "reference", "crf": 0, "scale": 1.0, "fps": None, "num_hops": 0}
    ]

    manifest_rows: list[dict[str, Any]] = []
    for rec in records:
        gid = str(rec["identity_id"])
        split_name = group_to_split[gid]
        src_path = Path(rec["source_path"])
        src_meta = probe_video_metadata(src_path)

        active_conditions = (
            cond_list
            if (generate_variants and split_name in apply_conditions_to_splits)
            else [{"name": "reference", "split_tag": "reference", "crf": 0, "scale": 1.0, "fps": None, "num_hops": 0}]
        )

        for cond in active_conditions:
            cond_name = cond["name"]
            crf = int(cond.get("crf", 0))
            scale = float(cond.get("scale", 1.0))
            target_fps = cond.get("fps")
            num_hops = int(cond.get("num_hops", 0))
            variant_id = f"{src_path.stem}__{cond_name}"

            if generate_variants and split_name in apply_conditions_to_splits and cond_name != "reference":
                dst_path = out_root / "variants" / split_name / cond_name / rec["label_name"].lower() / f"{variant_id}.mp4"
                out_meta = simulator.degrade_video_file(
                    src_path=src_path,
                    dst_path=dst_path,
                    crf=crf,
                    scale=scale,
                    target_fps=target_fps,
                    num_hops=num_hops,
                )
                file_path_str = str(dst_path.resolve())
                transforms_desc = f"h264(crf={crf}),scale={scale},fps={target_fps},hops={num_hops}"
            else:
                out_meta = src_meta
                file_path_str = str(src_path.resolve())
                transforms_desc = "reference"

            manifest_rows.append(
                {
                    "source_video_id": rec["source_video_id"],
                    "identity_id": rec["identity_id"],
                    "label": rec["label"],
                    "label_name": rec["label_name"],
                    "split": split_name,
                    "variant_id": variant_id,
                    "condition_name": cond_name,
                    "split_tag": cond.get("split_tag", "reference"),
                    "codec": out_meta["codec"],
                    "crf": crf,
                    "width": out_meta["width"],
                    "height": out_meta["height"],
                    "fps": round(float(out_meta["fps"]), 3),
                    "duration": round(float(out_meta["duration"]), 3),
                    "frame_count": out_meta["frame_count"],
                    "transformations": transforms_desc,
                    "num_encoding_hops": num_hops,
                    "random_seed": seed,
                    "file_path": file_path_str,
                    "source_path": str(src_path.resolve()),
                    "source_dataset": rec["source_dataset"],
                }
            )

    # Final cross-split leakage guard on generated manifest rows
    split_ids: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for row in manifest_rows:
        split_ids[row["split"]].add(str(row["identity_id"]))
    assert split_ids["train"].isdisjoint(split_ids["val"])
    assert split_ids["train"].isdisjoint(split_ids["test"])
    assert split_ids["val"].isdisjoint(split_ids["test"])

    csv_path = out_root / "manifest.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    json_path = out_root / "manifest.json"
    json_path.write_text(json.dumps(manifest_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {"csv": csv_path, "json": json_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Split source videos without leakage and generate OSN manifest.")
    parser.add_argument("--root-dir", required=True, help="Root folder containing real/ and fake/ video subfolders.")
    parser.add_argument("--output-dir", required=True, help="Directory to write manifest.csv, manifest.json, and variants.")
    parser.add_argument("--dataset-type", default="generic", choices=["generic", "faceforensics", "celebdf"])
    parser.add_argument("--config", default=None, help="Optional config JSON providing eval.conditions.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--generate-variants", action="store_true", help="Materialize degraded eval variants on disk.")
    args = parser.parse_args()

    conditions = None
    if args.config is not None:
        from repro_utils import load_config

        cfg = load_config(args.config)
        conditions = cfg.get("eval", {}).get("conditions")

    out = build_manifest(
        root_dir=args.root_dir,
        output_dir=args.output_dir,
        dataset_type=args.dataset_type,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        conditions=conditions,
        generate_variants=args.generate_variants,
    )
    print(f"Manifest saved: {out['csv']} and {out['json']}")


if __name__ == "__main__":
    main()
