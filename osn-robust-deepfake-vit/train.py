# File: train.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from model import OSNRobustDeepfakeViT
from dataset_osn import DeepfakeVideoDataset
from evaluate_metrics import evaluate_model


class QualityInvariantLoss(nn.Module):
    """
    Hàm mất mát kết hợp:
    1. Binary Cross-Entropy trên video suy giảm và video gốc
    2. Cosine Feature Alignment: Ép biểu diễn của video bị nén hội tụ về biểu diễn video gốc
    """
    def __init__(self, lambda_align: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.lambda_align = lambda_align

    def forward(self, out_deg: dict, out_raw: dict, targets: torch.Tensor):
        loss_cls_deg = self.bce(out_deg["logit"], targets)
        loss_cls_raw = self.bce(out_raw["logit"], targets)
        loss_cls = 0.7 * loss_cls_deg + 0.3 * loss_cls_raw

        # Căn chỉnh vector đặc trưng (ngắt gradient ở nhánh raw để làm mỏ neo ổn định)
        emb_deg = F.normalize(out_deg["embedding"], dim=-1)
        emb_raw = F.normalize(out_raw["embedding"].detach(), dim=-1)
        cosine_sim = torch.sum(emb_deg * emb_raw, dim=-1)
        loss_align = torch.mean(1.0 - cosine_sim)

        total_loss = loss_cls + self.lambda_align * loss_align
        return total_loss, loss_cls.item(), loss_align.item()


def train_pipeline(
    train_dir: str,
    val_dir: str,
    save_dir: str = "./checkpoints",
    epochs: int = 15,
    batch_size: int = 2,
    accum_steps: int = 4,     # Batch size hiệu dụng = 2 * 4 = 8 video/lần cập nhật
    num_frames: int = 8,
    lr: float = 1e-4
):
    os.makedirs(save_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Khởi tạo Dataset & DataLoader
    train_ds = DeepfakeVideoDataset(train_dir, num_frames=num_frames, is_train=True, apply_osn_sim=True)
    val_ds = DeepfakeVideoDataset(val_dir, num_frames=num_frames, is_train=False, eval_crf=38, eval_scale=0.5)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # 2. Khởi tạo Mô hình, Hàm Loss và Bộ tối ưu
    model = OSNRobustDeepfakeViT(unfreeze_last_block=False, spatial_chunk_size=8).to(device)
    criterion = QualityInvariantLoss(lambda_align=0.5)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(device == "cuda"))

    best_auc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{epochs}")
        for step, batch in pbar:
            deg_video = batch["deg_video"].to(device, non_blocking=True)
            raw_video = batch["raw_video"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16):
                out_raw = model(raw_video)
                out_deg = model(deg_video)
                loss, l_cls, l_align = criterion(out_deg, out_raw, labels)
                loss = loss / accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            running_loss += loss.item() * accum_steps
            pbar.set_postfix({
                "Loss": f"{running_loss / (step + 1):.4f}",
                "Align": f"{l_align:.4f}",
                "Alpha": f"{model.fusion_alpha.item():.2f}"
            })

        scheduler.step()

        # 3. Đánh giá trên tập Validation bị nén nặng (CRF=38, giảm một nửa độ phân giải)
        metrics = evaluate_model(model, val_loader, device)
        print(
            f"[Epoch {epoch}] Val (CRF=38, 0.5x Res) -> "
            f"AUC: {metrics['auc']*100:.2f}% | EER: {metrics['eer']*100:.2f}% | F1: {metrics['f1']*100:.2f}%"
        )

        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            ckpt_path = os.path.join(save_dir, "best_osn_robust_vit.pt")
            torch.save({
                "epoch": epoch,
                "temporal_adapter": model.temporal_adapter.state_dict(),
                "fusion_alpha": model.fusion_alpha.detach().cpu(),
                "best_auc": best_auc
            }, ckpt_path)
            print(f"Đã lưu trọng số tốt nhất tại {ckpt_path} ( chỉ ~4.5 MB!)")