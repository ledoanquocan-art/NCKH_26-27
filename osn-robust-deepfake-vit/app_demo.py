# File: app_demo.py
import os
import tempfile
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model import OSNRobustDeepfakeViT
from dataset_osn import OSNDegradationSimulator


# ==========================================
# 1. CẤU HÌNH TRANG & HÀM TIỆN ÍCH
# ==========================================
st.set_page_config(
    page_title="OSN-Robust Deepfake Video Detector",
    page_icon="🛡️",
    layout="wide"
)

# Chuẩn tiền xử lý của buildborderless/CommunityForensics-DeepfakeDet-ViT
CLIP_PREPROCESS = transforms.Compose([
    transforms.Resize(440, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(384),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711]
    )
])


@st.cache_resource(show_spinner="Đang tải mô hình CommunityForensics-ViT & Temporal Adapter...")
def load_detector_model(ckpt_path: str, device: str):
    """Khởi tạo mô hình và nạp trọng số Temporal Adapter nếu có."""
    model = OSNRobustDeepfakeViT(unfreeze_last_block=False, spatial_chunk_size=8)
    loaded_status = "Chưa nạp Checkpoint (Chạy trọng số khởi tạo + Pre-trained ViT)"

    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "temporal_adapter" in ckpt:
            model.temporal_adapter.load_state_dict(ckpt["temporal_adapter"])
        if "fusion_alpha" in ckpt:
            model.fusion_alpha.data.copy_(ckpt["fusion_alpha"].to(device))
        auc_val = ckpt.get("best_auc", 0.0) * 100
        loaded_status = f"Đã nạp Checkpoint huấn luyện (Epoch {ckpt.get('epoch', '?')} - Val AUC: {auc_val:.2f}%)"

    model.to(device)
    model.eval()
    return model, loaded_status


def crop_face_or_center(frame_rgb: np.ndarray, face_cascade, margin: float = 0.35) -> np.ndarray:
    """
    Tự động phát hiện khuôn mặt và mở rộng vùng cắt (margin 35%) để giữ lại viền mặt (blending boundary).
    Nếu không tìm thấy mặt trong khung hình, tự động fallback về cắt tâm (Center Crop).
    """
    h, w, _ = frame_rgb.shape
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) > 0:
        # Chọn khuôn mặt có diện tích lớn nhất
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        cx, cy = x + fw // 2, y + fh // 2
        side = int(max(fw, fh) * (1.0 + margin))
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(w, x1 + side)
        y2 = min(h, y1 + side)
        cropped = frame_rgb[y1:y2, x1:x2]
    else:
        # Fallback: Cắt vuông ở chính giữa khung hình
        side = min(h, w)
        y1 = (h - side) // 2
        x1 = (w - side) // 2
        cropped = frame_rgb[y1:y1 + side, x1:x1 + side]

    return cv2.resize(cropped, (384, 384), interpolation=cv2.INTER_AREA)


def extract_uniform_face_frames(video_path: str, num_frames: int = 8, auto_crop_face: bool = True) -> list:
    """Đọc video và trích xuất đều num_frames khung hình dọc theo thời lượng video."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError("Không thể đọc được khung hình từ video này.")

    target_indices = np.linspace(0, max(0, total_frames - 1), num_frames, dtype=int)
    index_set = set(target_indices)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    extracted = {}
    cur_idx = 0
    while cap.isOpened():
        ret, bgr = cap.read()
        if not ret:
            break
        if cur_idx in index_set:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if auto_crop_face:
                rgb = crop_face_or_center(rgb, face_cascade)
            else:
                rgb = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_AREA)
            extracted[cur_idx] = rgb
        cur_idx += 1
    cap.release()

    frames_list = [extracted[i] for i in target_indices if i in extracted]
    while len(frames_list) < num_frames:
        frames_list.append(frames_list[-1])
    return frames_list[:num_frames]


def compute_average_psnr(raw_frames: list, deg_frames: list) -> float:
    """Tính chỉ số PSNR (dB) trung bình để đo mức độ mất mát thông tin do nén H.264."""
    psnr_vals = []
    for r, d in zip(raw_frames, deg_frames):
        mse = np.mean((r.astype(np.float32) - d.astype(np.float32)) ** 2)
        if mse == 0:
            psnr_vals.append(100.0)
        else:
            psnr_vals.append(20 * np.log10(255.0 / np.sqrt(mse)))
    return float(np.mean(psnr_vals))


@torch.no_grad()
def run_full_inference(model: OSNRobustDeepfakeViT, frames_rgb: list, device: str) -> dict:
    """
    Chạy suy luận lấy cả kết quả tổng hợp toàn video lẫn xác suất từng khung hình (frame-level).
    """
    tensors = torch.stack([CLIP_PREPROCESS(Image.fromarray(f)) for f in frames_rgb])
    video_batch = tensors.unsqueeze(0).to(device)  # (1, T, 3, 384, 384)

    # 1. Lấy kết quả từ mô hình đầy đủ
    outputs = model(video_batch)

    # 2. Lấy thêm xác suất không gian của từng khung hình riêng lẻ để vẽ biểu đồ
    _, sp_logits_flat = model.extract_spatial_features(tensors.to(device))
    frame_sp_probs = torch.sigmoid(sp_logits_flat).cpu().numpy().flatten()  # (T,)

    final_prob = torch.sigmoid(outputs["logit"]).item()
    spatial_video_prob = torch.sigmoid(outputs["spatial_logit"]).item()
    temporal_video_prob = torch.sigmoid(outputs["temporal_logit"]).item()
    attn_scores = outputs["attn_scores"].cpu().numpy().flatten()            # (T,)
    embedding = F.normalize(outputs["embedding"], dim=-1).cpu()             # (1, 384)

    return {
        "final_prob": final_prob,
        "spatial_prob": spatial_video_prob,
        "temporal_prob": temporal_video_prob,
        "frame_probs": frame_sp_probs,
        "attn_scores": attn_scores,
        "embedding": embedding
    }


# ==========================================
# 2. THANH ĐIỀU KHIỂN BÊN TRÁI (SIDEBAR)
# ==========================================
st.sidebar.header("⚙️ Cấu hình Hệ thống & Giả lập OSN")

device_option = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.caption(f"Thiết bị tính toán hiện tại: **{device_option.upper()}**")

ckpt_input = st.sidebar.text_input(
    "Đường dẫn Checkpoint (.pt):",
    value="./checkpoints/best_osn_robust_vit.pt"
)
model, ckpt_msg = load_detector_model(ckpt_input, device_option)
st.sidebar.info(ckpt_msg)

st.sidebar.markdown("---")
st.sidebar.subheader("🌐 Kịch bản Chia sẻ Mạng xã hội")

osn_preset = st.sidebar.selectbox(
    "Chọn cấu hình nền tảng trực tuyến:",
    [
        "Tùy chỉnh thủ công (Custom)",
        "Video Gốc (Không nén - Chuẩn c0)",
        "YouTube / Facebook HD (CRF 23, Giữ nguyên cỡ)",
        "TikTok / Reels Tiêu chuẩn (CRF 33, Hạ 0.75x)",
        "Zalo / Messenger Nén nặng (CRF 38, Hạ 0.5x)",
        "Chia sẻ lại nhiều lần - Extreme (CRF 42, Hạ 0.35x)"
    ],
    index=3
)

preset_map = {
    "Video Gốc (Không nén - Chuẩn c0)": (0, 1.0, 1),
    "YouTube / Facebook HD (CRF 23, Giữ nguyên cỡ)": (23, 1.0, 1),
    "TikTok / Reels Tiêu chuẩn (CRF 33, Hạ 0.75x)": (33, 0.75, 1),
    "Zalo / Messenger Nén nặng (CRF 38, Hạ 0.5x)": (38, 0.50, 1),
    "Chia sẻ lại nhiều lần - Extreme (CRF 42, Hạ 0.35x)": (42, 0.35, 2)
}

if osn_preset == "Tùy chỉnh thủ công (Custom)":
    crf_val = st.sidebar.slider("Hệ số nén H.264 (CRF):", min_value=0, max_value=45, value=35, step=1)
    scale_val = st.sidebar.select_slider(
        "Tỷ lệ hạ độ phân giải (Downscaling):",
        options=[0.35, 0.50, 0.75, 1.0],
        value=0.50
    )
    num_hops = st.sidebar.radio("Số vòng nén liên tiếp (Multi-hop):", [1, 2, 3], index=0, horizontal=True)
else:
    crf_val, scale_val, num_hops = preset_map[osn_preset]
    st.sidebar.write(f"- Hệ số nén H.264: **CRF = {crf_val}**")
    st.sidebar.write(f"- Tỷ lệ khung hình: **{scale_val * 100:.0f}%**")
    st.sidebar.write(f"- Số chu kỳ nén: **{num_hops} vòng**")

st.sidebar.markdown("---")
num_frames = st.sidebar.select_slider("Số khung hình phân tích (T):", options=[8, 12, 16], value=8)
auto_crop = st.sidebar.checkbox("Tự động phát hiện & cắt khuôn mặt (Face Crop)", value=True)
decision_threshold = st.sidebar.slider("Ngưỡng phân loại Deepfake:", 0.1, 0.9, 0.5, 0.05)


# ==========================================
# 3. GIAO DIỆN CHÍNH (MAIN DASHBOARD)
# ==========================================
st.title("🛡️ Hệ thống Nhận diện Video Deepfake Bền vững trước Biến đổi Chất lượng Trực tuyến")
st.markdown(
    "Kiến trúc lai kết hợp **CommunityForensics-ViT (CVPR 2025)** và **Quality-Guided Temporal Adapter** "
    "nhằm duy trì độ chính xác khi video bị nén mất dữ liệu (H.264/YUV420p) và hạ độ phân giải qua mạng xã hội."
)

uploaded_file = st.file_uploader("📂 Tải lên file video cần kiểm định (.mp4, .avi, .mov, .mkv):", type=["mp4", "avi", "mov", "mkv"])

if uploaded_file is not None:
    # Lưu file tạm để OpenCV đọc
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_video_path = tmp_file.name

    try:
        with st.spinner("Đang trích xuất chuỗi khuôn mặt và giả lập kênh truyền mạng xã hội..."):
            # 1. Trích xuất chuỗi khung hình gốc (V_raw)
            raw_frames = extract_uniform_face_frames(temp_video_path, num_frames=num_frames, auto_crop_face=auto_crop)

            # 2. Giả lập nén H.264 / Hạ độ phân giải (V_deg)
            simulator = OSNDegradationSimulator()
            deg_frames = list(raw_frames)
            if crf_val > 0 or scale_val < 1.0:
                for _ in range(num_hops):
                    deg_frames = simulator(deg_frames, fixed_crf=crf_val, fixed_scale=scale_val)

            # 3. Chạy mô hình trên cả Video Gốc và Video Nén để đối chứng
            res_raw = run_full_inference(model, raw_frames, device_option)
            res_deg = run_full_inference(model, deg_frames, device_option)

            # 4. Tính toán chỉ số PSNR và Độ bền vững đặc trưng (Cosine Similarity)
            psnr_score = compute_average_psnr(raw_frames, deg_frames)
            feature_cos_sim = F.cosine_similarity(res_raw["embedding"], res_deg["embedding"]).item()

        # ---------------------------------------------------------
        # PHẦN A: THẺ CHỈ SỐ TỔNG QUAN (METRICS CARDS)
        # ---------------------------------------------------------
        st.subheader("1. Kết quả Kiểm định & So sánh Độ bền vững (Robustness Benchmark)")
        col1, col2, col3, col4 = st.columns(4)

        is_fake = res_deg["final_prob"] >= decision_threshold
        verdict_text = "⚠️ GIẢ MẠO (DEEPFAKE)" if is_fake else "✅ VIDEO THẬT (REAL)"

        with col1:
            st.metric(
                label="Kết luận của Mô hình Đề xuất (Trên Video Nén)",
                value=verdict_text,
                delta=f"Xác suất Fake: {res_deg['final_prob']*100:.2f}%",
                delta_color="inverse" if is_fake else "normal"
            )
        with col2:
            raw_vs_deg_diff = (res_deg["final_prob"] - res_raw["final_prob"]) * 100
            st.metric(
                label="Độ lệch dự đoán (Gốc vs. Sau nén OSN)",
                value=f"{res_deg['final_prob']*100:.2f}% (Gốc: {res_raw['final_prob']*100:.2f}%)",
                delta=f"{raw_vs_deg_diff:+.2f}% biến thiên",
                delta_color="off"
            )
        with col3:
            st.metric(
                label="Độ bảo toàn đặc trưng (Cosine Similarity)",
                value=f"{feature_cos_sim * 100:.2f}%",
                delta="Bất biến nén cao" if feature_cos_sim > 0.85 else "Biến dạng mạnh"
            )
        with col4:
            st.metric(
                label="Chất lượng tín hiệu sau nén (PSNR)",
                value="∞ dB (Gốc)" if psnr_score >= 99.0 else f"{psnr_score:.2f} dB",
                delta=f"CRF {crf_val} | Scale {scale_val}x"
            )

        # ---------------------------------------------------------
        # PHẦN B: ĐỐI SÁNH TRỰC QUAN KHUNG HÌNH & PHỔ NHIỄU MẤT MÁT
        # ---------------------------------------------------------
        st.markdown("---")
        st.subheader("2. Phân tích Trực quan Mất mát Tần số cao do Nén Trực tuyến")

        mid_idx = num_frames // 2
        raw_sample = raw_frames[mid_idx]
        deg_sample = deg_frames[mid_idx]
        # Khuếch đại sai số điểm ảnh gấp 6 lần để Hội đồng thấy rõ nhiễu khối H.264 (Blocking Artifacts)
        diff_map = np.clip(np.abs(raw_sample.astype(np.int16) - deg_sample.astype(np.int16)) * 6, 0, 255).astype(np.uint8)
        diff_heatmap = cv2.applyColorMap(cv2.cvtColor(diff_map, cv2.COLOR_RGB2GRAY), cv2.COLORMAP_JET)
        diff_heatmap = cv2.cvtColor(diff_heatmap, cv2.COLOR_BGR2RGB)

        vcol1, vcol2, vcol3 = st.columns(3)
        with vcol1:
            st.image(raw_sample, caption=f"Khung hình #{mid_idx+1} Gốc (Chưa nén)", use_container_width=True)
        with vcol2:
            st.image(deg_sample, caption=f"Khung hình #{mid_idx+1} Sau nén OSN (CRF={crf_val}, Scale={scale_val}x)", use_container_width=True)
        with vcol3:
            st.image(diff_heatmap, caption="Bản đồ nhiệt Dấu vết bị xóa & Nhiễu khối H.264 (|Gốc - Nén| × 6)", use_container_width=True)

        # ---------------------------------------------------------
        # PHẦN C: BIỂU ĐỒ DIỄN BIẾN XÁC SUẤT & TRỌNG SỐ CHÚ Ý THỜI GIAN
        # ---------------------------------------------------------
        st.markdown("---")
        st.subheader("3. Biểu đồ Xác suất Từng Khung hình & Trọng số Chú ý Thời gian (Temporal Attention)")

        frame_ids = [f"Frame {i+1}" for i in range(num_frames)]
        fig = make_subplots(specs=[[{"secondary_y": True}]])

        # Đường 1: Xác suất từng frame trên Video Gốc
        fig.add_trace(
            go.Scatter(
                x=frame_ids,
                y=res_raw["frame_probs"] * 100,
                name="Baseline ViT (Trên Video Gốc)",
                mode="lines+markers",
                line=dict(color="#2ecc71", width=2, dash="dot")
            ),
            secondary_y=False
        )

        # Đường 2: Xác suất từng frame trên Video Nén OSN
        fig.add_trace(
            go.Scatter(
                x=frame_ids,
                y=res_deg["frame_probs"] * 100,
                name="Baseline ViT (Trên Video Nén OSN)",
                mode="lines+markers",
                line=dict(color="#e74c3c", width=3)
            ),
            secondary_y=False
        )

        # Đường 3: Ngưỡng quyết định
        fig.add_hline(
            y=decision_threshold * 100,
            line_dash="dash",
            line_color="gray",
            annotation_text=f"Ngưỡng phân loại ({decision_threshold*100:.0f}%)",
            secondary_y=False
        )

        # Cột: Trọng số Temporal Attention của từng khung hình
        fig.add_trace(
            go.Bar(
                x=frame_ids,
                y=res_deg["attn_scores"] * 100,
                name="Trọng số Temporal Attention (%)",
                marker_color="rgba(52, 152, 219, 0.35)"
            ),
            secondary_y=True
        )

        fig.update_layout(
            height=420,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        fig.update_yaxes(title_text="Xác suất Giả mạo - Fake Probability (%)", range=[0, 105], secondary_y=False)
        fig.update_yaxes(title_text="Trọng số Chú ý Thời gian - Attention (%)", range=[0, max(50, float(np.max(res_deg["attn_scores"]) * 130))], secondary_y=True)

        st.plotly_chart(fig, use_container_width=True)

        # ---------------------------------------------------------
        # PHẦN D: DẢI KHUNG HÌNH CHUỖI THỜI GIAN (FRAME STRIP)
        # ---------------------------------------------------------
        st.subheader("4. Chi tiết Chuỗi Khung hình Khuôn mặt sau Biến đổi OSN")
        cols = st.columns(num_frames)
        for idx, col in enumerate(cols):
            with col:
                f_prob = res_deg["frame_probs"][idx] * 100
                f_attn = res_deg["attn_scores"][idx] * 100
                st.image(deg_frames[idx], use_container_width=True)
                st.caption(f"**F{idx+1}**: Fake `{f_prob:.1f}%`\nAttn: `{f_attn:.1f}%`")

    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
else:
    st.info("👆 Hãy tải lên một đoạn video (.mp4) ở khung phía trên để bắt đầu phân tích và mô phỏng nén mạng xã hội.")