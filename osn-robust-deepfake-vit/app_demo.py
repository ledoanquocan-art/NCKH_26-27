"""Streamlit demo aligned with unified preprocessing, file-level OSN simulation, and checkpoint checks."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn.functional as F
from plotly.subplots import make_subplots

from dataset_osn import OSNDegradationSimulator
from model import OSNRobustDeepfakeViT
from preprocessing import (
    frames_to_tensor,
    load_frames_from_source,
    probe_video_metadata,
)
from repro_utils import load_config

st.set_page_config(
    page_title="OSN-Robust Deepfake Video Detector",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource(show_spinner="Đang tải mô hình CommunityForensics-ViT & cấu hình...")
def load_detector_model(ckpt_path: str, config_path: str, device: str):
    """Load model from config + optional trained checkpoint; warn clearly if un-trained."""
    cfg = load_config(config_path) if config_path and os.path.exists(config_path) else load_config()
    has_checkpoint = bool(ckpt_path and os.path.exists(ckpt_path))

    if has_checkpoint:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "config" in ckpt and isinstance(ckpt["config"], dict):
            cfg = ckpt["config"]
        model = OSNRobustDeepfakeViT.from_config(cfg)
        model.load_trainable_state_dict(ckpt)
        auc_val = float(ckpt.get("best_val_auc", ckpt.get("best_auc", 0.0))) * 100.0
        mode_name = ckpt.get("experiment_mode", cfg.get("experiment_mode", "?"))
        loaded_status = f"Đã nạp Checkpoint ({mode_name} | Epoch {ckpt.get('epoch', '?')} | Val AUC: {auc_val:.2f}%)"
    else:
        # Force E0 baseline mode when no trained checkpoint is provided (never predict from random adapter weights)
        e0_cfg = load_config(Path(__file__).resolve().parent / "configs" / "e0_baseline.json")
        model = OSNRobustDeepfakeViT.from_config(e0_cfg)
        loaded_status = "Chưa nạp Checkpoint: Đang chạy chế độ Baseline E0 (Frozen ViT đơn khung)"

    model.to(device)
    model.eval()
    return model, loaded_status, has_checkpoint


def compute_average_psnr(raw_frames: list[np.ndarray], deg_frames: list[np.ndarray]) -> float:
    """Compute average frame PSNR (dB), aligning display shape if degraded frames were downscaled."""
    psnr_vals: list[float] = []
    for raw_f, deg_f in zip(raw_frames, deg_frames):
        if deg_f.shape[:2] != raw_f.shape[:2]:
            deg_resized = cv2.resize(deg_f, (raw_f.shape[1], raw_f.shape[0]), interpolation=cv2.INTER_LINEAR)
        else:
            deg_resized = deg_f
        mse = float(np.mean((raw_f.astype(np.float32) - deg_resized.astype(np.float32)) ** 2))
        if mse == 0.0:
            psnr_vals.append(100.0)
        else:
            psnr_vals.append(float(20.0 * np.log10(255.0 / np.sqrt(mse))))
    return float(np.mean(psnr_vals))


@torch.no_grad()
def run_full_inference(
    model: OSNRobustDeepfakeViT,
    frames_rgb: list[np.ndarray],
    auto_crop_face: bool,
    device: str,
) -> dict:
    """Run video-level and per-frame inference using unified single-resize preprocessing."""
    tensors = frames_to_tensor(frames_rgb, auto_crop_face=auto_crop_face)
    video_batch = tensors.unsqueeze(0).to(device)

    outputs = model(video_batch)
    _, sp_logits_flat = model.extract_spatial_features(tensors.to(device))
    frame_sp_probs = torch.sigmoid(sp_logits_flat).cpu().numpy().flatten()

    final_prob = torch.sigmoid(outputs["logit"]).item()
    spatial_video_prob = torch.sigmoid(outputs["spatial_video_logit"]).item()
    temporal_video_prob = (
        torch.sigmoid(outputs["temporal_logit"]).item() if outputs["temporal_logit"] is not None else None
    )
    attn_scores = outputs["attn_scores"].cpu().numpy().flatten()
    embedding = F.normalize(outputs["embedding"], dim=-1).cpu()

    return {
        "final_prob": final_prob,
        "spatial_prob": spatial_video_prob,
        "temporal_prob": temporal_video_prob,
        "frame_probs": frame_sp_probs,
        "attn_scores": attn_scores,
        "embedding": embedding,
    }


# ==========================================
# 1. SIDEBAR
# ==========================================
st.sidebar.header("⚙️ Cấu hình Hệ thống & Giả lập OSN")

device_option = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.caption(f"Thiết bị tính toán hiện tại: **{device_option.upper()}**")

default_cfg_path = str(Path(__file__).resolve().parent / "configs" / "e4_attention_fusion.json")
config_input = st.sidebar.text_input("Đường dẫn Config (.json):", value=default_cfg_path)
ckpt_input = st.sidebar.text_input("Đường dẫn Checkpoint (.pt):", value="./runs/e4_attention_fusion/best_e4.pt")

model, ckpt_msg, has_ckpt = load_detector_model(ckpt_input, config_input, device_option)
if has_ckpt:
    st.sidebar.success(ckpt_msg)
else:
    st.sidebar.warning(ckpt_msg)

st.sidebar.markdown("---")
st.sidebar.subheader("🌐 Cấu hình Mô phỏng Suy giảm OSN")
st.sidebar.caption("Lưu ý: Các cấu hình dưới đây là mức mô phỏng kỹ thuật tham khảo, không phải thông số chính thức của các nền tảng.")

preset_map = {
    "Tham chiếu gốc (CRF 0, 1.0x, FPS gốc)": (0, 1.0, None, 0),
    "Mô phỏng nén nhẹ (CRF 23, 1.0x, FPS gốc)": (23, 1.0, None, 1),
    "Mô phỏng nén trung bình (CRF 33, 0.75x, 24 FPS)": (33, 0.75, 24, 1),
    "Mô phỏng nén nặng (CRF 38, 0.50x, 15 FPS)": (38, 0.50, 15, 1),
    "Mô phỏng đa vòng cực nặng (CRF 42, 0.35x, 15 FPS, 2 vòng)": (42, 0.35, 15, 2),
}

osn_preset = st.sidebar.selectbox(
    "Chọn hồ sơ suy giảm:",
    ["Tùy chỉnh thủ công (Custom)", *preset_map.keys()],
    index=3,
)

if osn_preset == "Tùy chỉnh thủ công (Custom)":
    crf_val = st.sidebar.slider("Hệ số nén H.264 (CRF, 0 = giữ gốc):", min_value=0, max_value=45, value=35, step=1)
    scale_val = st.sidebar.select_slider("Tỷ lệ độ phân giải:", options=[0.35, 0.50, 0.75, 1.0], value=0.50)
    fps_choice = st.sidebar.selectbox("Giảm FPS thực tế:", ["Giữ gốc", 24, 15, 10], index=2)
    target_fps = None if fps_choice == "Giữ gốc" else float(fps_choice)
    num_hops = st.sidebar.radio("Số vòng nén liên tiếp:", [1, 2, 3], index=0, horizontal=True)
else:
    crf_val, scale_val, target_fps, num_hops = preset_map[osn_preset]
    st.sidebar.write(f"- Hệ số nén H.264: **CRF = {crf_val}**")
    st.sidebar.write(f"- Tỷ lệ độ phân giải: **{scale_val * 100:.0f}%**")
    st.sidebar.write(f"- FPS mục tiêu: **{'Gốc' if target_fps is None else f'{target_fps} FPS'}**")
    st.sidebar.write(f"- Số vòng mã hóa: **{num_hops}**")

st.sidebar.markdown("---")
num_frames = st.sidebar.select_slider("Số khung hình phân tích (T):", options=[8, 12, 16], value=8)
sampling_mode = st.sidebar.radio("Cách lấy mẫu khung hình:", ["contiguous", "uniform"], index=0, horizontal=True)
auto_crop = st.sidebar.checkbox("Tự động cắt vùng khuôn mặt (Margin 35%)", value=True)
decision_threshold = st.sidebar.slider("Ngưỡng phân loại Deepfake:", 0.1, 0.9, 0.5, 0.05)


# ==========================================
# 2. MAIN DASHBOARD
# ==========================================
st.title("🛡️ Nhận diện Video Deepfake Bền vững trước Biến đổi Chất lượng Trực tuyến")
st.markdown(
    "Kiến trúc lai **CommunityForensics-ViT** + **Lightweight Temporal Adapter** "
    "đánh giá độ bền vững trước nén H.264, giảm độ phân giải, giảm FPS và nén đa vòng."
)

if not has_ckpt:
    st.warning(
        "⚠️ Chưa nạp file checkpoint đã huấn luyện: Hệ thống đang tự động chuyển về **Baseline E0 (Frozen ViT đơn khung)** "
        "để tránh kết luận từ trọng số Temporal Adapter khởi tạo ngẫu nhiên."
    )

uploaded_file = st.file_uploader("📂 Tải lên file video cần kiểm định (.mp4, .avi, .mov, .mkv):", type=["mp4", "avi", "mov", "mkv"])

if uploaded_file is not None:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_raw:
        tmp_raw.write(uploaded_file.read())
        temp_raw_path = tmp_raw.name

    temp_deg_path = f"{temp_raw_path}_deg.mp4"
    try:
        with st.spinner("Đang mô phỏng biến đổi cấp file và trích xuất chuỗi khuôn mặt..."):
            src_meta = probe_video_metadata(temp_raw_path)

            simulator = OSNDegradationSimulator()
            deg_meta = simulator.degrade_video_file(
                src_path=temp_raw_path,
                dst_path=temp_deg_path,
                crf=crf_val,
                scale=scale_val,
                target_fps=target_fps,
                num_hops=num_hops,
            )

            raw_frames, _ = load_frames_from_source(
                temp_raw_path,
                num_frames=num_frames,
                sampling_mode=sampling_mode,
                auto_crop_face=auto_crop,
                detect_every_n=num_frames if sampling_mode == "contiguous" else 1,
            )
            deg_frames, _ = load_frames_from_source(
                temp_deg_path,
                num_frames=num_frames,
                sampling_mode=sampling_mode,
                auto_crop_face=auto_crop,
                detect_every_n=num_frames if sampling_mode == "contiguous" else 1,
            )

            res_raw = run_full_inference(model, raw_frames, auto_crop_face=auto_crop, device=device_option)
            res_deg = run_full_inference(model, deg_frames, auto_crop_face=auto_crop, device=device_option)

            psnr_score = compute_average_psnr(raw_frames, deg_frames)
            feature_cos_sim = F.cosine_similarity(res_raw["embedding"], res_deg["embedding"]).item()

        st.caption(
            f"Video gốc: `{src_meta['width']}×{src_meta['height']}` @ `{src_meta['fps']:.2f} FPS` | "
            f"Video sau biến đổi: `{deg_meta['width']}×{deg_meta['height']}` @ `{deg_meta['fps']:.2f} FPS` (`{deg_meta['codec']}`)"
        )

        st.subheader("1. Kết quả Kiểm định & Đối chứng Suy giảm Chất lượng")
        col1, col2, col3, col4 = st.columns(4)

        is_fake = res_deg["final_prob"] >= decision_threshold
        verdict_text = "⚠️ GIẢ MẠO (DEEPFAKE)" if is_fake else "✅ VIDEO THẬT (REAL)"

        with col1:
            st.metric(
                label="Kết luận trên Video sau biến đổi",
                value=verdict_text,
                delta=f"Xác suất Fake: {res_deg['final_prob']*100:.2f}%",
                delta_color="inverse" if is_fake else "normal",
            )
        with col2:
            raw_vs_deg_diff = (res_deg["final_prob"] - res_raw["final_prob"]) * 100
            st.metric(
                label="Độ lệch dự đoán (Gốc vs. Sau biến đổi)",
                value=f"{res_deg['final_prob']*100:.2f}% (Gốc: {res_raw['final_prob']*100:.2f}%)",
                delta=f"{raw_vs_deg_diff:+.2f}% biến thiên",
                delta_color="off",
            )
        with col3:
            st.metric(
                label="Độ tương đồng đặc trưng (Cosine Sim)",
                value=f"{feature_cos_sim * 100:.2f}%",
                delta="Ổn định cao" if feature_cos_sim > 0.85 else "Biến thiên mạnh",
            )
        with col4:
            st.metric(
                label="Chất lượng tín hiệu (PSNR)",
                value="∞ dB (Gốc)" if psnr_score >= 99.0 else f"{psnr_score:.2f} dB",
                delta=f"CRF {crf_val} | Scale {scale_val}x",
            )

        st.markdown("---")
        st.subheader("2. Phân tích Trực quan Sai khác Khung hình")

        mid_idx = num_frames // 2
        raw_sample = raw_frames[mid_idx]
        deg_sample = deg_frames[mid_idx]
        if deg_sample.shape[:2] != raw_sample.shape[:2]:
            deg_vis = cv2.resize(deg_sample, (raw_sample.shape[1], raw_sample.shape[0]), interpolation=cv2.INTER_LINEAR)
        else:
            deg_vis = deg_sample

        diff_map = np.clip(np.abs(raw_sample.astype(np.int16) - deg_vis.astype(np.int16)) * 6, 0, 255).astype(np.uint8)
        diff_heatmap = cv2.applyColorMap(cv2.cvtColor(diff_map, cv2.COLOR_RGB2GRAY), cv2.COLORMAP_JET)
        diff_heatmap = cv2.cvtColor(diff_heatmap, cv2.COLOR_BGR2RGB)

        vcol1, vcol2, vcol3 = st.columns(3)
        with vcol1:
            st.image(raw_sample, caption=f"Khung hình #{mid_idx+1} Gốc", use_container_width=True)
        with vcol2:
            st.image(deg_vis, caption=f"Khung hình #{mid_idx+1} Sau biến đổi", use_container_width=True)
        with vcol3:
            st.image(diff_heatmap, caption="Bản đồ sai khác (|Gốc - Nén| × 6)", use_container_width=True)

        st.markdown("---")
        st.subheader("3. Diễn biến Xác suất Từng Khung hình & Trọng số Tổng hợp")

        frame_ids = [f"Frame {i+1}" for i in range(num_frames)]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(
                x=frame_ids,
                y=res_raw["frame_probs"] * 100,
                name="Spatial ViT (Gốc)",
                mode="lines+markers",
                line=dict(color="#2ecc71", width=2, dash="dot"),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=frame_ids,
                y=res_deg["frame_probs"] * 100,
                name="Spatial ViT (Sau biến đổi)",
                mode="lines+markers",
                line=dict(color="#e74c3c", width=3),
            ),
            secondary_y=False,
        )
        fig.add_hline(
            y=decision_threshold * 100,
            line_dash="dash",
            line_color="gray",
            annotation_text=f"Ngưỡng ({decision_threshold*100:.0f}%)",
            secondary_y=False,
        )
        fig.add_trace(
            go.Bar(
                x=frame_ids,
                y=res_deg["attn_scores"] * 100,
                name="Trọng số tổng hợp frame (%)",
                marker_color="rgba(52, 152, 219, 0.35)",
            ),
            secondary_y=True,
        )
        fig.update_layout(
            height=420,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20),
        )
        fig.update_yaxes(title_text="Xác suất Giả mạo (%)", range=[0, 105], secondary_y=False)
        fig.update_yaxes(
            title_text="Trọng số (%)",
            range=[0, max(50.0, float(np.max(res_deg["attn_scores"]) * 130.0))],
            secondary_y=True,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("4. Chi tiết Chuỗi Khung hình Sau Biến đổi")
        cols = st.columns(num_frames)
        for idx, col in enumerate(cols):
            with col:
                f_prob = res_deg["frame_probs"][idx] * 100
                f_attn = res_deg["attn_scores"][idx] * 100
                st.image(deg_frames[idx], use_container_width=True)
                st.caption(f"**F{idx+1}**: Fake `{f_prob:.1f}%`\nWeight: `{f_attn:.1f}%`")

    finally:
        for p in (temp_raw_path, temp_deg_path):
            if os.path.exists(p):
                os.remove(p)
else:
    st.info("👆 Hãy tải lên một đoạn video (.mp4, .avi, .mov, .mkv) để kiểm tra.")
