# File: evaluate_metrics.py
import numpy as np
import torch
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, accuracy_score
from torch.utils.data import DataLoader
from dataset_osn import DeepfakeVideoDataset


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Tính chỉ số Equal Error Rate (EER) - nơi False Positive Rate bằng False Negative Rate."""
    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    return float(eer)


@torch.no_grad()
def evaluate_model(model, dataloader: DataLoader, device: str = "cuda") -> dict:
    model.eval()
    all_labels = []
    all_probs = []
    all_sp_probs = []

    for batch in dataloader:
        deg_video = batch["deg_video"].to(device, non_blocking=True)
        labels = batch["label"].numpy().flatten()

        outputs = model(deg_video)
        probs = torch.sigmoid(outputs["logit"]).cpu().numpy().flatten()
        sp_probs = torch.sigmoid(outputs["spatial_logit"]).cpu().numpy().flatten()

        all_labels.extend(labels)
        all_probs.extend(probs)
        all_sp_probs.extend(sp_probs)

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)
    y_sp_prob = np.array(all_sp_probs)
    y_pred = (y_prob >= 0.5).astype(int)

    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
    baseline_auc = roc_auc_score(y_true, y_sp_prob) if len(np.unique(y_true)) > 1 else 0.5
    eer = compute_eer(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    return {
        "auc": auc,
        "baseline_spatial_auc": baseline_auc,
        "eer": eer,
        "acc": acc,
        "f1": f1
    }


def run_crf_degradation_benchmark(model, test_dir: str, device: str = "cuda"):
    """
    Hàm tự động xuất bảng so sánh độ bền vững giữa Baseline ViT và Mô hình Đề xuất
    trên dải hệ số nén CRF = [0, 23, 30, 35, 40, 45] để vẽ đồ thị cho Chương 4.
    """
    crf_levels = [0, 23, 30, 35, 40, 45]
    print("\n" + "=" * 75)
    print(f"{'Mức nén H.264':<15} | {'Baseline ViT AUC':<18} | {'Proposed AUC':<16} | {'EER (%)':<10}")
    print("-" * 75)

    for crf in crf_levels:
        ds = DeepfakeVideoDataset(test_dir, num_frames=8, is_train=False, eval_crf=crf, eval_scale=0.75)
        loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=2)
        res = evaluate_model(model, loader, device)
        print(
            f"CRF = {crf:<9} | "
            f"{res['baseline_spatial_auc']*100:>15.2f} % | "
            f"{res['auc']*100:>13.2f} % | "
            f"{res['eer']*100:>8.2f} %"
        )
    print("=" * 75)