"""Reproducible training pipeline supporting E1-E4 ablation configs and multi-condition validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_osn import DeepfakeVideoDataset
from evaluate_metrics import evaluate_model
from model import OSNRobustDeepfakeViT
from repro_utils import load_config, make_generator, save_run_metadata, seed_worker, set_seed


class DetectionTrainingLoss(nn.Module):
    """
    Training loss for E1-E4:
    - When use_alignment=False (E1/E2): BCEWithLogitsLoss on degraded samples.
    - When use_alignment=True (E3/E4): weighted BCE (0.7 deg + 0.3 raw) +
      cosine feature alignment against detached raw video embedding.
    """

    def __init__(self, use_alignment: bool = False, lambda_align: float = 0.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.use_alignment = bool(use_alignment and lambda_align > 0.0)
        self.lambda_align = float(lambda_align) if self.use_alignment else 0.0

    def forward(
        self,
        out_deg: dict[str, Any],
        targets: torch.Tensor,
        out_raw: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, float, float]:
        loss_cls_deg = self.bce(out_deg["logit"], targets)
        if not self.use_alignment or out_raw is None:
            return loss_cls_deg, float(loss_cls_deg.item()), 0.0

        loss_cls_raw = self.bce(out_raw["logit"], targets)
        loss_cls = 0.7 * loss_cls_deg + 0.3 * loss_cls_raw

        emb_deg = F.normalize(out_deg["embedding"], dim=-1)
        emb_raw = F.normalize(out_raw["embedding"].detach(), dim=-1)
        cosine_sim = torch.sum(emb_deg * emb_raw, dim=-1)
        loss_align = torch.mean(1.0 - cosine_sim)

        total_loss = loss_cls + self.lambda_align * loss_align
        return total_loss, float(loss_cls.item()), float(loss_align.item())


# Backward-compatibility alias
QualityInvariantLoss = DetectionTrainingLoss


def _build_train_and_val_loaders(cfg: dict[str, Any], device: str) -> tuple[DataLoader, list[tuple[str, DataLoader]]]:
    data_cfg = cfg["data"]
    osn_cfg = cfg["osn"]
    train_cfg = cfg["train"]
    seed = int(cfg["seed"])

    include_raw = bool(train_cfg.get("use_alignment", False))
    num_workers = int(train_cfg.get("num_workers", 2))
    pin_memory = device.startswith("cuda") and torch.cuda.is_available()

    manifest_path = data_cfg.get("manifest_path")
    if manifest_path is not None:
        train_ds = DeepfakeVideoDataset(
            manifest_path=manifest_path,
            split="train",
            num_frames=data_cfg["num_frames"],
            sampling_mode=data_cfg["sampling_mode"],
            auto_crop_face=data_cfg["auto_crop_face"],
            face_margin=data_cfg["face_margin"],
            is_train=True,
            apply_osn_sim=osn_cfg["apply_osn_sim"],
            include_raw=include_raw,
            osn_config=osn_cfg,
            seed=seed,
        )
    elif data_cfg.get("train_dir") is not None:
        train_ds = DeepfakeVideoDataset(
            root_dir=data_cfg["train_dir"],
            num_frames=data_cfg["num_frames"],
            sampling_mode=data_cfg["sampling_mode"],
            auto_crop_face=data_cfg["auto_crop_face"],
            face_margin=data_cfg["face_margin"],
            is_train=True,
            apply_osn_sim=osn_cfg["apply_osn_sim"],
            include_raw=include_raw,
            osn_config=osn_cfg,
            seed=seed,
        )
    else:
        raise ValueError("Provide either data.manifest_path or data.train_dir in config.")

    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=make_generator(seed),
    )

    val_conditions = train_cfg.get(
        "val_conditions",
        [{"name": "reference", "crf": 0, "scale": 1.0, "fps": None, "num_hops": 0}],
    )
    val_loaders: list[tuple[str, DataLoader]] = []

    for cond in val_conditions:
        cond_name = cond["name"]
        if manifest_path is not None:
            val_ds = DeepfakeVideoDataset(
                manifest_path=manifest_path,
                split="val",
                condition_name=cond_name,
                num_frames=data_cfg["num_frames"],
                sampling_mode=data_cfg["sampling_mode"],
                auto_crop_face=data_cfg["auto_crop_face"],
                face_margin=data_cfg["face_margin"],
                is_train=False,
                apply_osn_sim=False,
                include_raw=False,
                osn_config=osn_cfg,
                seed=seed,
            )
            if len(val_ds) == 0:
                val_ds = DeepfakeVideoDataset(
                    manifest_path=manifest_path,
                    split="val",
                    condition_name="reference",
                    num_frames=data_cfg["num_frames"],
                    sampling_mode=data_cfg["sampling_mode"],
                    auto_crop_face=data_cfg["auto_crop_face"],
                    face_margin=data_cfg["face_margin"],
                    is_train=False,
                    apply_osn_sim=False,
                    include_raw=False,
                    eval_crf=cond.get("crf", 0),
                    eval_scale=cond.get("scale", 1.0),
                    eval_fps=cond.get("fps"),
                    eval_num_hops=cond.get("num_hops", 1 if cond.get("crf", 0) else 0),
                    osn_config=osn_cfg,
                    seed=seed,
                )
        elif data_cfg.get("val_dir") is not None:
            val_ds = DeepfakeVideoDataset(
                root_dir=data_cfg["val_dir"],
                num_frames=data_cfg["num_frames"],
                sampling_mode=data_cfg["sampling_mode"],
                auto_crop_face=data_cfg["auto_crop_face"],
                face_margin=data_cfg["face_margin"],
                is_train=False,
                apply_osn_sim=False,
                include_raw=False,
                eval_crf=cond.get("crf", 0),
                eval_scale=cond.get("scale", 1.0),
                eval_fps=cond.get("fps"),
                eval_num_hops=cond.get("num_hops", 1 if cond.get("crf", 0) else 0),
                osn_config=osn_cfg,
                seed=seed,
            )
        else:
            raise ValueError("Provide either data.manifest_path or data.val_dir in config.")

        val_loader = DataLoader(
            val_ds,
            batch_size=int(train_cfg["batch_size"]),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker if num_workers > 0 else None,
        )
        val_loaders.append((cond_name, val_loader))

    return train_loader, val_loaders


def train_pipeline(
    cfg: dict[str, Any],
    device: str | None = None,
    base_model: Any | None = None,
) -> dict[str, Any]:
    """Run reproducible training according to validated experiment config."""
    set_seed(int(cfg["seed"]), bool(cfg.get("deterministic", True)))
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    train_cfg = cfg["train"]
    save_dir = Path(train_cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    save_run_metadata(save_dir, cfg)

    model = OSNRobustDeepfakeViT.from_config(cfg, base_model=base_model).to(resolved_device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError(
            f"experiment_mode={cfg['experiment_mode']!r} has 0 trainable parameters. "
            "Use evaluate_metrics.py for E0 evaluation."
        )

    train_loader, val_loaders = _build_train_and_val_loaders(cfg, resolved_device)

    use_alignment = bool(train_cfg.get("use_alignment", False))
    lambda_align = float(train_cfg.get("lambda_align", 0.0))
    criterion = DetectionTrainingLoss(use_alignment=use_alignment, lambda_align=lambda_align)

    epochs = int(train_cfg["epochs"])
    accum_steps = int(train_cfg["accum_steps"])
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)

    use_cuda = resolved_device.startswith("cuda") and torch.cuda.is_available()
    use_amp = bool(train_cfg.get("use_amp", True)) and use_cuda
    scaler = GradScaler("cuda", enabled=use_amp)

    best_mean_auc = -1.0
    best_ckpt_path = save_dir / f"best_{cfg['experiment_mode'].lower()}.pt"
    history: list[dict[str, Any]] = []
    threshold = float(cfg.get("eval", {}).get("threshold", 0.5))

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        running_align = 0.0

        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"[{cfg['experiment_mode']}] Epoch {epoch}/{epochs}")
        for step, batch in pbar:
            deg_video = batch["deg_video"].to(resolved_device, non_blocking=True)
            labels = batch["label"].to(resolved_device, non_blocking=True)

            with autocast(device_type="cuda" if use_cuda else "cpu", dtype=torch.float16, enabled=use_amp):
                out_deg = model(deg_video)
                out_raw = None
                if use_alignment:
                    raw_video = batch["raw_video"].to(resolved_device, non_blocking=True)
                    out_raw = model(raw_video)

                loss, _, l_align = criterion(out_deg, labels, out_raw=out_raw)
                loss = loss / accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            running_loss += float(loss.item()) * accum_steps
            running_align += l_align
            alpha_val = float(model.fusion_alpha.item()) if model.fusion_alpha is not None else 0.0
            pbar.set_postfix(
                {
                    "Loss": f"{running_loss / (step + 1):.4f}",
                    "Align": f"{running_align / (step + 1):.4f}",
                    "Alpha": f"{alpha_val:.2f}",
                }
            )

        scheduler.step()

        # Multi-condition validation
        val_summary: dict[str, dict[str, Any]] = {}
        auc_list: list[float] = []
        for cond_name, v_loader in val_loaders:
            if len(v_loader.dataset) == 0:
                continue
            m = evaluate_model(model, v_loader, device=resolved_device, threshold=threshold, warmup_batches=0)
            val_summary[cond_name] = m
            auc_list.append(m["auc"])
            print(
                f"  [Epoch {epoch}][Val:{cond_name}] "
                f"AUC={m['auc']*100:.2f}% | BalAcc={m['balanced_acc']*100:.2f}% | "
                f"F1={m['f1']*100:.2f}% | EER={m['eer']*100:.2f}%"
            )

        mean_val_auc = float(sum(auc_list) / len(auc_list)) if auc_list else 0.0
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(1, len(train_loader)),
                "train_align_loss": running_align / max(1, len(train_loader)),
                "mean_val_auc": mean_val_auc,
                "val_conditions": val_summary,
            }
        )

        if mean_val_auc > best_mean_auc:
            best_mean_auc = mean_val_auc
            torch.save(
                {
                    "experiment_mode": cfg["experiment_mode"],
                    "epoch": epoch,
                    "seed": cfg["seed"],
                    "best_val_auc": best_mean_auc,
                    "best_auc": best_mean_auc,
                    "val_summary": val_summary,
                    "trainable_state_dict": model.get_trainable_state_dict(),
                    "config": cfg,
                },
                best_ckpt_path,
            )
            print(f"Saved best checkpoint ({cfg['experiment_mode']}) to {best_ckpt_path} [mean Val AUC={best_mean_auc*100:.2f}%]")

    history_file = save_dir / "training_history.json"
    history_file.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "best_checkpoint": str(best_ckpt_path),
        "best_mean_val_auc": best_mean_auc,
        "history_file": str(history_file),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OSN-Robust Deepfake ViT (E1-E4).")
    parser.add_argument("--config", required=True, help="Path to JSON config file (e.g., configs/e2_temporal.json).")
    parser.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted).")
    parser.add_argument("--set", dest="overrides", nargs="*", default=None, help="Dot overrides: key.path=val")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    train_pipeline(cfg, device=args.device)


if __name__ == "__main__":
    main()
