# Nghiên cứu nâng cao độ bền vững của mô hình nhận diện Deepfake video trước các biến đổi chất lượng trong quá trình chia sẻ trực tuyến

> **Tên tiếng Anh:** Enhancing the Robustness of Deepfake Video Detection Models Against Quality Degradations During Online Sharing  
> **Tài liệu chi tiết:** [AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md](./Docs/AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md) · [GIAI_DOAN_TRIEN_KHAI_VA_TRANG_THAI.md](./Docs/GIAI_DOAN_TRIEN_KHAI_VA_TRANG_THAI.md)

---

## 1. Bài toán, Câu hỏi nghiên cứu và Phạm vi

Các mô hình nhận diện Deepfake thường đạt kết quả tốt trên video chất lượng cao nhưng có thể suy giảm hiệu quả khi video bị nén lại bằng codec như H.264, giảm độ phân giải, giảm tốc độ khung hình (FPS), nén nhiều lần hoặc chịu nhiều biến đổi đồng thời khi chia sẻ trực tuyến.

### Câu hỏi nghiên cứu
* **RQ1:** Nén video, thay đổi độ phân giải và giảm FPS ảnh hưởng thế nào đến hiệu quả nhận diện Deepfake?
* **RQ2:** Khi nhiều biến đổi xảy ra đồng thời, mức suy giảm có khác hoặc nghiêm trọng hơn từng biến đổi riêng lẻ không?
* **RQ3:** Kết hợp tăng cường dữ liệu suy giảm chất lượng, học đặc trưng thời gian và căn chỉnh đặc trưng có giúp mô hình duy trì hiệu quả tốt hơn trong điều kiện chưa thấy khi huấn luyện không?

### Phạm vi nghiên cứu
* Phân loại nhị phân cấp video khuôn mặt: `REAL` (`0`) và `FAKE` (`1`).
* Trọng tâm là **độ bền vững trước suy giảm chất lượng hình ảnh/video**; **chưa mở rộng sang nhánh âm thanh** (Audio-Visual/Lip-sync).
* Bộ giả lập suy giảm OSN là **mô phỏng kỹ thuật có kiểm soát** các dạng suy giảm thường gặp khi chia sẻ trực tuyến (H.264/CRF, giảm độ phân giải, giảm FPS, mã hóa nhiều vòng), **không tuyên bố mô phỏng chính xác thuật toán nội bộ** của từng nền tảng mạng xã hội cụ thể.
* Mọi kết luận cải thiện phải dựa trên kết quả thực nghiệm tái lập được (cùng split theo video nguồn, seed, cấu hình và log).

---

## 2. Tổng quan định hướng nghiên cứu (6 nhóm đã khảo sát)

1. **Spatial CNN-based Detectors:** Khai thác dấu vết cục bộ từng frame; đơn giản nhưng dễ phụ thuộc nhiễu dataset và bị làm mờ bởi nén/resize.
2. **Frequency-aware Detectors (DCT/FFT/DWT/SRM):** Nhạy với dấu vết tần số nhưng dễ chồng lấn với nhiễu codec khi nén/resize/lọc lại; **không phải hướng ưu tiên hiện tại**.
3. **Self-Blended Images (SBI):** Hỗ trợ tổng quát hóa với lỗi ghép mặt nhưng kém hiệu quả với video sinh toàn khung hình và dễ mờ khi nén/giảm độ phân giải; chỉ mang tính tham khảo.
4. **Spatio-temporal / Physiological:** Bắt bất thường liên khung hình, nhưng 3D-CNN/Video Transformer lớn tốn nhiều VRAM/FLOPs; định hướng dùng mô-đun thời gian gọn nhẹ thay vì mô hình video nặng.
5. **Foundation Models / ViT:** Tận dụng tri thức tiền huấn luyện quy mô lớn làm spatial backbone (đóng băng trọng số để tiết kiệm tài nguyên), kết hợp thêm mô-đun thời gian.
6. **Compression-robust / Quality-invariant Learning:** Học biểu diễn ổn định giữa video gốc và video suy giảm; bắt đầu bằng căn chỉnh cosine đơn giản trên cùng mạng dùng chung trọng số (chưa dùng Teacher–Student hai mạng độc lập hay contrastive learning đầy đủ).

---

## 3. Phương pháp và thiết kế thí nghiệm (`E0–E4`)

### Thành phần cốt lõi (ưu tiên triển khai `E0 → E1 → E2`)
1. **SDAug / OSN Degradation Augmentation:** Tạo bản suy giảm ngẫu nhiên khi huấn luyện gồm nén H.264 (`libx264`, `yuv420p`), thay đổi độ phân giải, giảm FPS thực sự (tái lấy mẫu và mã hóa lại video nguồn) và mã hóa nhiều vòng (multi-hop). Toàn bộ biến thể của cùng một video nguồn phải nằm trong cùng split `train/val/test`.
2. **Frozen Spatial Backbone:** Dùng `buildborderless/CommunityForensics-DeepfakeDet-ViT` (CLS token 384 chiều, mặc định đóng băng và xử lý theo chunk để tối ưu VRAM).
3. **Lightweight Temporal Adapter:** Chuỗi đặc trưng `T` frame (dự kiến 8–16 frame) đi qua hai nhánh `Conv1D` (`kernel_size=3, 5`) + `BatchNorm1D` + `GELU` + `BiGRU` 2 tầng + kết nối residual.

### Thành phần mở rộng (kiểm chứng khi đủ điều kiện `E3 → E4`)
4. **Feature Alignment (`E3`):** Căn chỉnh `1 - cosine_similarity` giữa embedding của nhánh video suy giảm và nhánh video tham chiếu được `detach()` trên cùng mô hình dùng chung trọng số.
5. **Temporal Attention & Logit Fusion (`E4`):** Tổng hợp frame bằng trọng số attention học từ đặc trưng thời gian và kết hợp theo `final_logit = spatial_video_logit + fusion_alpha * temporal_logit`. *(Lưu ý: attention hiện học từ đặc trưng ẩn, chưa sử dụng chỉ số đo chất lượng ảnh độc lập nên chưa gọi là Quality-Guided Attention theo nghĩa có đo blur/blockiness).*

### Bảng cấu hình đối chứng (`Ablation`)
| Cấu hình | Thành phần | Mục đích |
| :--- | :--- | :--- |
| **E0** | Backbone ViT gốc, không augmentation suy giảm | Baseline ảnh |
| **E1** | E0 + SDAug / OSN augmentation | Đo đóng góp tăng cường dữ liệu |
| **E2** | E1 + Temporal Adapter (`Conv1D + BiGRU`) | Đo đóng góp thông tin thời gian |
| **E3** | E2 + Feature Alignment | Đo đóng góp căn chỉnh biểu diễn |
| **E4** | E3 + Temporal Attention / Fusion được chọn | Đo đóng góp cơ chế tổng hợp nâng cao |

### Chỉ số đánh giá (báo cáo ở cấp video)
* **Chỉ số chính:** ROC-AUC và độ suy giảm `ΔAUC = AUC_reference - AUC_degraded`.
* **Chỉ số bổ sung:** F1-score, Precision, Recall, Balanced Accuracy, Accuracy, EER, thời gian suy luận/video, mức dùng VRAM và số tham số.
* Đánh giá trên cả **điều kiện đã thấy (seen)** và **điều kiện chưa thấy (unseen severity / unseen combination / unseen codec hoặc domain)**.

---

## 4. Trạng thái mã nguồn hiện tại (`osn-robust-deepfake-vit/`)

> Mã nguồn hiện đang ở **giai đoạn prototype** và đang được chuẩn hóa theo tài liệu thiết kế. Chi tiết từng hạng mục xem tại [GIAI_DOAN_TRIEN_KHAI_VA_TRANG_THAI.md](./Docs/GIAI_DOAN_TRIEN_KHAI_VA_TRANG_THAI.md).

| File | Vai trò hiện có | Ghi chú trạng thái |
| :--- | :--- | :--- |
| [repro_utils.py](./osn-robust-deepfake-vit/repro_utils.py) | Quản lý config JSON/YAML, kiểm tra ràng buộc `E0–E4`, cố định seed & lưu metadata | Đã hoàn thiện |
| [configs/](./osn-robust-deepfake-vit/configs/) | Các tệp cấu hình mẫu `e0_baseline.json` → `e4_attention_fusion.json` | Đã hoàn thiện |
| [model.py](./osn-robust-deepfake-vit/model.py) | `OSNRobustDeepfakeViT` & `LightweightTemporalAdapter` với cờ tách `E0–E4`, lưu/nạp checkpoint đầy đủ | Đã hoàn thiện (chờ chạy trên dataset thật) |
| [preprocessing.py](./osn-robust-deepfake-vit/preprocessing.py) | Module dùng chung: face crop vuông không méo tỷ lệ, lấy mẫu `uniform`/`contiguous`, chuẩn CLIP-ViT 1 lần resize | Đã hoàn thiện (OpenCV 5.1 fallback center crop nếu thiếu Haar XML) |
| [dataset_osn.py](./osn-robust-deepfake-vit/dataset_osn.py) | `OSNDegradationSimulator` cấp luồng/file (H.264/CRF, scale, **giảm FPS thực**, multi-hop, `CRF=0` giữ gốc) & `DeepfakeVideoDataset` | Đã hoàn thiện |
| [prepare_manifest.py](./osn-robust-deepfake-vit/prepare_manifest.py) | Chia `train/val/test` theo `source_video_id`/`identity_id` chống rò rỉ, kiểm tra video & xuất `manifest.csv/.json` | Đã hoàn thiện |
| [train.py](./osn-robust-deepfake-vit/train.py) | CLI huấn luyện `E1–E4`, cố định seed, bật/tắt Cosine Alignment (`E3–E4`), validation đa điều kiện | Đã hoàn thiện (chờ nạp dataset thật) |
| [evaluate_metrics.py](./osn-robust-deepfake-vit/evaluate_metrics.py) | Chỉ số video-level (`AUC`, `ΔAUC`, `Balanced Acc`, `F1`, `Precision`, `Recall`, `EER`), đo `ms/vid` & VRAM, benchmark ma trận | Đã hoàn thiện |
| [app_demo.py](./osn-robust-deepfake-vit/app_demo.py) | Giao diện Streamlit đồng bộ tiền xử lý/simulator, chọn FPS & sampling mode, fallback an toàn về `E0` khi chưa có checkpoint | Đã hoàn thiện |
| [tests/test_pipeline.py](./osn-robust-deepfake-vit/tests/test_pipeline.py) | Bộ test tự động end-to-end dùng video tổng hợp (chạy được trên CPU, GPU, Windows, Colab/Kaggle) | Đã hoàn thiện |
| [requirements.txt](./osn-robust-deepfake-vit/requirements.txt) | Danh sách thư viện Python cho prototype, test và demo | Đã đồng bộ |

---

## 5. Cấu trúc thư mục và Chạy thử prototype

```text
NCKH_26-27/
├── Docs/
│   ├── AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md      # Ngữ cảnh kỹ thuật & quy tắc triển khai
│   └── GIAI_DOAN_TRIEN_KHAI_VA_TRANG_THAI.md   # Theo dõi tiến độ & sai lệch code/đề cương
├── osn-robust-deepfake-vit/
│   ├── configs/                                # e0_baseline.json .. e4_attention_fusion.json
│   ├── tests/
│   │   └── test_pipeline.py                    # Bộ test tự động (CPU/GPU/Colab/Kaggle)
│   ├── repro_utils.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── dataset_osn.py
│   ├── prepare_manifest.py
│   ├── train.py
│   ├── evaluate_metrics.py
│   ├── app_demo.py
│   └── requirements.txt
└── README.md
```

### Cài đặt môi trường
```bash
pip install -r osn-robust-deepfake-vit/requirements.txt
```

### Kiểm thử tự động (chạy được trên mọi máy, không cần dataset thật)
```bash
python -m unittest osn-robust-deepfake-vit/tests/test_pipeline.py -v
```

### Quy trình chạy khi có dataset (`FaceForensics++` / `Celeb-DF`...)
```bash
# 1. Chia train/val/test theo source_video_id và xuất manifest
python osn-robust-deepfake-vit/prepare_manifest.py --root-dir /path/to/raw_dataset --output-dir ./data/manifest --dataset-type faceforensics --config osn-robust-deepfake-vit/configs/e0_baseline.json --generate-variants

# 2. Đánh giá Baseline E0
python osn-robust-deepfake-vit/evaluate_metrics.py --config osn-robust-deepfake-vit/configs/e0_baseline.json --set data.manifest_path='"./data/manifest/manifest.csv"'

# 3. Huấn luyện E1 -> E4 (tùy chỉnh theo phần cứng máy)
# - Máy RTX 3050 (4GB VRAM): dùng mặc định spatial_chunk_size=4, batch_size=2, accum_steps=4
python osn-robust-deepfake-vit/train.py --config osn-robust-deepfake-vit/configs/e2_temporal.json --set data.manifest_path='"./data/manifest/manifest.csv"'

# - Máy không có GPU rời (chạy test nhỏ trên CPU):
python osn-robust-deepfake-vit/train.py --config osn-robust-deepfake-vit/configs/e2_temporal.json --device cpu --set data.manifest_path='"./data/manifest/manifest.csv"' train.num_workers=0

# - Google Colab / Kaggle (T4 / P100 15-16GB VRAM):
python osn-robust-deepfake-vit/train.py --config osn-robust-deepfake-vit/configs/e2_temporal.json --set data.manifest_path='"./data/manifest/manifest.csv"' model.spatial_chunk_size=8 train.batch_size=4 train.accum_steps=2

# 4. Khởi chạy giao diện demo Streamlit
streamlit run osn-robust-deepfake-vit/app_demo.py
```

> **Lưu ý quan trọng:**
> * Dataset gốc, video và checkpoint lớn không được đưa vào repository Git.
> * Trong `app_demo.py`, nếu chưa nạp file checkpoint đã huấn luyện, mô-đun Temporal Adapter đang chạy bằng trọng số khởi tạo ngẫu nhiên; **không sử dụng kết quả từ trạng thái chưa huấn luyện làm số liệu khoa học**.
> * Các preset thông số trong `app_demo.py` chỉ là cấu hình mô phỏng tham khảo, không đại diện cho thông số chính thức của các nền tảng mạng xã hội.
