"""Video-level evaluation metrics, compute profiling, and degradation matrix benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from dataset_osn import DeepfakeVideoDataset
from model import OSNRobustDeepfakeViT
from repro_utils import load_config, save_run_metadata, seed_worker, set_seed


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """
    Safely compute Equal Error Rate (EER) where FPR == FNR on the ROC curve.
    Avoids brentq ValueError on small or degenerate datasets via direct linear crossing.
    """
    if len(np.unique(y_true)) < 2:
        return 0.5

    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr
    diff = fpr - fnr

    exact_idx = np.where(np.isclose(diff, 0.0))[0]
    if len(exact_idx) > 0:
        return float(fpr[exact_idx[0]])

    # Locate sign change where diff goes from <= 0 to > 0 (FPR rises above FNR)
    sign_changes = np.where(diff[:-1] * diff[1:] <= 0)[0]
    if len(sign_changes) > 0:
        idx = int(sign_changes[0])
        d0, d1 = float(diff[idx]), float(diff[idx + 1])
        denom = d0 - d1
        if abs(denom) > 1e-12:
            alpha = d0 / denom
            eer = float(fpr[idx] + alpha * (fpr[idx + 1] - fpr[idx]))
            return float(np.clip(eer, 0.0, 1.0))

    min_idx = int(np.argmin(np.abs(diff)))
    return float(0.5 * (fpr[min_idx] + fnr[min_idx]))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute video-level binary classification metrics and per-class error rates."""
    y_true_int = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob_arr >= float(threshold)).astype(int)

    has_two_classes = len(np.unique(y_true_int)) > 1
    auc = float(roc_auc_score(y_true_int, y_prob_arr)) if has_two_classes else 0.5
    eer = compute_eer(y_true_int, y_prob_arr) if has_two_classes else 0.5
    acc = float(accuracy_score(y_true_int, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true_int, y_pred)) if has_two_classes else acc
    f1 = float(f1_score(y_true_int, y_pred, zero_division=0))
    precision = float(precision_score(y_true_int, y_pred, zero_division=0))
    recall = float(recall_score(y_true_int, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true_int, y_pred, labels=[0, 1]).ravel()
    real_total = int(tn + fp)
    fake_total = int(fn + tp)

    return {
        "auc": auc,
        "eer": eer,
        "acc": acc,
        "balanced_acc": bal_acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "real_to_fake_error": float(fp / real_total) if real_total > 0 else 0.0,
        "fake_to_real_error": float(fn / fake_total) if fake_total > 0 else 0.0,
        "num_samples": int(len(y_true_int)),
    }


@torch.no_grad()
def evaluate_model(
    model: OSNRobustDeepfakeViT,
    dataloader: DataLoader,
    device: str = "cuda",
    threshold: float = 0.5,
    warmup_batches: int = 1,
) -> dict[str, Any]:
    """Evaluate a model at video level and profile inference latency and peak VRAM."""
    model.eval()
    all_labels: list[float] = []
    all_probs: list[float] = []
    all_sp_probs: list[float] = []

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    timed_seconds = 0.0
    timed_videos = 0

    for batch_idx, batch in enumerate(dataloader):
        deg_video = batch["deg_video"].to(device, non_blocking=True)
        labels = batch["label"].numpy().flatten()

        should_time = (batch_idx >= warmup_batches) or (len(dataloader) <= warmup_batches)
        if should_time:
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

        outputs = model(deg_video)

        if should_time:
            if use_cuda:
                torch.cuda.synchronize()
            timed_seconds += time.perf_counter() - t0
            timed_videos += int(deg_video.size(0))

        probs = torch.sigmoid(outputs["logit"]).detach().cpu().numpy().flatten()
        sp_key = "spatial_mean_logit" if "spatial_mean_logit" in outputs else "spatial_logit"
        sp_probs = torch.sigmoid(outputs[sp_key]).detach().cpu().numpy().flatten()

        all_labels.extend(labels.tolist())
        all_probs.extend(probs.tolist())
        all_sp_probs.extend(sp_probs.tolist())

    main_metrics = compute_classification_metrics(
        np.array(all_labels),
        np.array(all_probs),
        threshold=threshold,
    )
    sp_metrics = compute_classification_metrics(
        np.array(all_labels),
        np.array(all_sp_probs),
        threshold=threshold,
    )

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if use_cuda else 0.0
    ms_per_video = float((timed_seconds / timed_videos) * 1000.0) if timed_videos > 0 else 0.0
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        **main_metrics,
        "baseline_spatial_auc": sp_metrics["auc"],
        "baseline_spatial_balanced_acc": sp_metrics["balanced_acc"],
        "baseline_spatial_f1": sp_metrics["f1"],
        "ms_per_video": ms_per_video,
        "peak_vram_mb": peak_vram_mb,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
    }


def _build_eval_dataloader(
    cfg: dict[str, Any],
    condition: dict[str, Any],
    split: str = "test",
) -> DataLoader:
    data_cfg = cfg["data"]
    eval_cfg = cfg["eval"]
    osn_cfg = cfg["osn"]

    manifest_path = data_cfg.get("manifest_path")
    target_dir = data_cfg.get(f"{split}_dir") or data_cfg.get("test_dir") or data_cfg.get("val_dir")

    cond_name = condition["name"]
    crf = condition.get("crf", 0)
    scale = condition.get("scale", 1.0)
    fps = condition.get("fps")
    num_hops = condition.get("num_hops", 1 if crf else 0)

    if manifest_path is not None:
        # Check if manifest already materialized this exact condition; fallback to reference + on-the-fly sim
        ds = DeepfakeVideoDataset(
            manifest_path=manifest_path,
            split=split,
            condition_name=cond_name,
            num_frames=data_cfg["num_frames"],
            sampling_mode=data_cfg["sampling_mode"],
            auto_crop_face=data_cfg["auto_crop_face"],
            face_margin=data_cfg["face_margin"],
            is_train=False,
            apply_osn_sim=False,
            include_raw=False,
            osn_config=osn_cfg,
            seed=cfg["seed"],
        )
        if len(ds) == 0:
            ds = DeepfakeVideoDataset(
                manifest_path=manifest_path,
                split=split,
                condition_name="reference",
                num_frames=data_cfg["num_frames"],
                sampling_mode=data_cfg["sampling_mode"],
                auto_crop_face=data_cfg["auto_crop_face"],
                face_margin=data_cfg["face_margin"],
                is_train=False,
                apply_osn_sim=False,
                include_raw=False,
                eval_crf=crf,
                eval_scale=scale,
                eval_fps=fps,
                eval_num_hops=num_hops,
                osn_config=osn_cfg,
                seed=cfg["seed"],
            )
    elif target_dir is not None:
        ds = DeepfakeVideoDataset(
            root_dir=target_dir,
            num_frames=data_cfg["num_frames"],
            sampling_mode=data_cfg["sampling_mode"],
            auto_crop_face=data_cfg["auto_crop_face"],
            face_margin=data_cfg["face_margin"],
            is_train=False,
            apply_osn_sim=False,
            include_raw=False,
            eval_crf=crf,
            eval_scale=scale,
            eval_fps=fps,
            eval_num_hops=num_hops,
            osn_config=osn_cfg,
            seed=cfg["seed"],
        )
    else:
        raise ValueError("Config must provide either data.manifest_path or data.<split>_dir for evaluation.")

    num_workers = int(eval_cfg.get("num_workers", 0))
    return DataLoader(
        ds,
        batch_size=int(eval_cfg.get("batch_size", 2)),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )


def run_degradation_benchmark(
    model: OSNRobustDeepfakeViT,
    cfg: dict[str, Any],
    device: str = "cuda",
    split: str = "test",
    output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """
    Evaluate model across the full matrix of reference, seen, and unseen conditions,
    computing Delta_AUC = AUC_reference - AUC_degraded and compute cost.
    """
    eval_cfg = cfg["eval"]
    conditions = eval_cfg.get("conditions", [])
    threshold = float(eval_cfg.get("threshold", 0.5))
    warmup_batches = int(eval_cfg.get("warmup_batches", 1))

    rows: list[dict[str, Any]] = []
    ref_auc: float | None = None
    ref_spatial_auc: float | None = None

    for cond in conditions:
        loader = _build_eval_dataloader(cfg, cond, split=split)
        if len(loader.dataset) == 0:
            continue
        metrics = evaluate_model(
            model,
            loader,
            device=device,
            threshold=threshold,
            warmup_batches=warmup_batches,
        )
        if cond["name"] == "reference" or ref_auc is None:
            if cond["name"] == "reference":
                ref_auc = metrics["auc"]
                ref_spatial_auc = metrics["baseline_spatial_auc"]

        row = {
            "experiment_mode": cfg["experiment_mode"],
            "condition_name": cond["name"],
            "split_tag": cond.get("split_tag", "unknown"),
            "crf": cond.get("crf", 0),
            "scale": cond.get("scale", 1.0),
            "fps": cond.get("fps"),
            "num_hops": cond.get("num_hops", 0),
            **metrics,
        }
        rows.append(row)

    if rows:
        if ref_auc is None:
            ref_auc = rows[0]["auc"]
            ref_spatial_auc = rows[0]["baseline_spatial_auc"]
        for row in rows:
            row["delta_auc"] = float(ref_auc - row["auc"])
            row["baseline_spatial_delta_auc"] = float((ref_spatial_auc or 0.0) - row["baseline_spatial_auc"])

    print("\n" + "=" * 112)
    print(
        f"{'Condition':<32} | {'Tag':<18} | {'AUC (%)':>8} | {'ΔAUC':>7} | "
        f"{'BalAcc':>7} | {'F1':>7} | {'EER':>7} | {'ms/vid':>7}"
    )
    print("-" * 112)
    for r in rows:
        print(
            f"{r['condition_name']:<32} | {r['split_tag']:<18} | "
            f"{r['auc']*100:>8.2f} | {r['delta_auc']*100:>+7.2f} | "
            f"{r['balanced_acc']*100:>7.2f} | {r['f1']*100:>7.2f} | "
            f"{r['eer']*100:>7.2f} | {r['ms_per_video']:>7.1f}"
        )
    print("=" * 112)

    if output_dir is not None and rows:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        save_run_metadata(out_path, cfg, extra={"split": split, "num_conditions": len(rows)})

        json_file = out_path / "benchmark_results.json"
        json_file.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        csv_file = out_path / "benchmark_results.csv"
        with csv_file.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows


def run_crf_degradation_benchmark(
    model: OSNRobustDeepfakeViT,
    test_dir: str,
    device: str = "cuda",
    num_frames: int = 8,
    sampling_mode: str = "contiguous",
    auto_crop_face: bool = True,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper for evaluating CRF levels with proper CRF=0 reference."""
    from copy import deepcopy
    from repro_utils import DEFAULT_CONFIG

    cfg = deepcopy(DEFAULT_CONFIG)
    cfg["data"]["test_dir"] = test_dir
    cfg["data"]["num_frames"] = num_frames
    cfg["data"]["sampling_mode"] = sampling_mode
    cfg["data"]["auto_crop_face"] = auto_crop_face
    cfg["eval"]["conditions"] = [
        {"name": "reference", "split_tag": "reference", "crf": 0, "scale": 1.0, "fps": None, "num_hops": 0},
        {"name": "crf_23", "split_tag": "seen", "crf": 23, "scale": 0.75, "fps": None, "num_hops": 1},
        {"name": "crf_30", "split_tag": "seen", "crf": 30, "scale": 0.75, "fps": None, "num_hops": 1},
        {"name": "crf_35", "split_tag": "seen", "crf": 35, "scale": 0.75, "fps": None, "num_hops": 1},
        {"name": "crf_40", "split_tag": "unseen_severity", "crf": 40, "scale": 0.75, "fps": None, "num_hops": 1},
        {"name": "crf_45", "split_tag": "unseen_severity", "crf": 45, "scale": 0.75, "fps": None, "num_hops": 1},
    ]
    return run_degradation_benchmark(model, cfg, device=device, split="test")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OSN-Robust Deepfake model across degradation matrix.")
    parser.add_argument("--config", required=True, help="Path to experiment JSON config.")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint .pt path for E1-E4.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-dir", default=None, help="Directory to save benchmark_results.csv/json.")
    parser.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted).")
    parser.add_argument("--set", dest="overrides", nargs="*", default=None, help="Dot overrides: key.path=val")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    set_seed(int(cfg["seed"]), bool(cfg.get("deterministic", True)))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model = OSNRobustDeepfakeViT.from_config(cfg).to(device)
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_trainable_state_dict(ckpt)
        print(f"Loaded checkpoint from {args.checkpoint}")

    out_dir = args.output_dir or str(Path(cfg["train"]["save_dir"]) / "eval")
    run_degradation_benchmark(model, cfg, device=device, split=args.split, output_dir=out_dir)


if __name__ == "__main__":
    main()
