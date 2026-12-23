# Kế hoạch và Tình trạng Triển khai Dự án NCKH (2026–2027)

> **Tài liệu đối chiếu:**
> - Đề cương NCKH: `đề cương nckh 2026-2027 (1).docx`
> - Kế hoạch các giai đoạn: `giai_doan_trien_khai.pdf`
> - Tài liệu ngữ cảnh kỹ thuật: [AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md](./AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md)
> - Mã nguồn đối chiếu: thư mục [osn-robust-deepfake-vit/](../osn-robust-deepfake-vit/) (nhánh `NMC/restructuring-project`, cập nhật ngày 23/12/2026)

## Quy ước trạng thái

| Nhãn trạng thái | Ý nghĩa |
| :--- | :--- |
| **Đã làm** | Đã hoàn thành đầy đủ theo yêu cầu trong đề cương và tài liệu triển khai, kiểm chứng được trong tài liệu/mã nguồn hiện tại. |
| **Làm một phần** | Đã triển khai được một phần công việc hoặc mới có khung cơ bản, còn thiếu thành phần hoặc chưa chạy kiểm chứng đầy đủ. |
| **Đang làm bị khác đề cương** | Đã có triển khai trong mã nguồn/tài liệu nhưng cách làm hiện tại mâu thuẫn hoặc lệch so với thiết kế, thứ tự xử lý hoặc phạm vi trong đề cương. |
| **Chưa làm** | Chưa có mã nguồn, dữ liệu, cấu hình hoặc kết quả thực hiện tương ứng trong dự án. |

---

## Tổng quan tiến độ theo giai đoạn

| Giai đoạn | Tổng hạng mục | Đã làm | Làm một phần | Đang làm bị khác đề cương | Chưa làm |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Khảo sát, chuẩn hóa (11–12/2026) | 9 | 2 | 2 | 2 | 3 |
| 2. Benchmark suy giảm chất lượng (01/2027) | 10 | 0 | 3 | 0 | 7 |
| 3. Cải tiến, huấn luyện (02–03/2027) | 11 | 1 | 0 | 4 | 6 |
| 4. Đánh giá, báo cáo (04/2027) | 12 | 0 | 2 | 1 | 9 |
| **Tổng cộng** | **42** | **3** | **7** | **7** | **25** |

---

## 1. Giai đoạn 11 đến 12/2026 (đang thực hiện): Khảo sát, chuẩn hóa

**Kết quả cần đạt:** bảng tổng quan tài liệu; dữ liệu đã tách train/validation/test; mô hình cơ sở chạy được.

| Hạng mục trong đề cương | Tình trạng | Ghi chú / Lưu ý đối chiếu mã nguồn & tài liệu |
| :--- | :--- | :--- |
| **Tháng 11/2026: Tài liệu và dữ liệu** | | |
| Đọc sâu tài liệu: CNN/SBI, đặc trưng tần số, không gian–thời gian, ViT, SDAug, distillation/contrastive, mô hình nhận biết mức nén | **Đã làm** | Đã tổng hợp trong Đề cương (Mục 4, Tài liệu tham khảo [1]–[11]) và [AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md](./AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md) (Mục 2, 12.2). **Lưu ý:** Cần kiểm tra lại metadata/số liệu từ bài báo gốc trước khi viết báo cáo; `README.md` hiện còn chứa số liệu chưa kiểm chứng (như "98% → 60%", "4–7% AUC", "8–18% AUC") cần gỡ hoặc chuẩn hóa. |
| Lập bảng tổng quan: cơ chế, ưu điểm, hạn chế, điều kiện thí nghiệm | **Làm một phần** | `Docs/AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md` (Mục 2.1–2.7) đã hệ thống hóa 6 hướng theo *Cơ chế / Ưu điểm / Hạn chế / Bài học*; `README.md` (Mục 3) trỏ tới link Gemini ngoài. Tuy nhiên, trong repo chưa có bảng tổng quan đầy đủ kèm cột **điều kiện thí nghiệm** của từng công trình [1]–[11]. |
| Xin quyền và tải FaceForensics++; cân nhắc Celeb-DF cho kiểm thử mở rộng | **Chưa làm** | Trong repo chưa có dữ liệu, manifest hay script chuẩn hóa cho FaceForensics++ / Celeb-DF (`README.md` ghi chú đang test tạm bằng cấu trúc PyTorch tự tạo). **Lưu ý:** Không commit video gốc/dataset lên Git (đã có trong `.gitignore`). |
| Cố định phạm vi đề tài và câu hỏi nghiên cứu RQ1–RQ3 | **Đã làm** | Đã chốt rõ trong Đề cương (Mục 3, 5) và `Docs/AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md` (Mục 1.4, 1.5). **Lưu ý:** Cần cập nhật lại `README.md` vì file này vẫn còn nhắc đến Audio-Visual Fusion, SRM/Wavelet, SBI không thuộc phạm vi ưu tiên hiện tại. |
| **Tháng 12/2026: Mô hình cơ sở và giao thức (hạn 31/12)** | | |
| Tách dữ liệu theo video gốc (và theo danh tính khi khả thi) trước khi tạo bản suy giảm | **Chưa làm** | `DeepfakeVideoDataset` (`osn-robust-deepfake-vit/dataset_osn.py`, dòng 126–133) chỉ quét thẳng thư mục `root_dir/real/*` và `root_dir/fake/*`; chưa có quy tắc chia `train/val/test` theo `source_video_id` hoặc danh tính và chưa có manifest. |
| Xây dựng tiền xử lý: giải mã, trích xuất khuôn mặt, lấy cửa sổ frame | **Đang làm bị khác đề cương** | Có 3 sai lệch lớn:<br>1) **Cách lấy mẫu:** `dataset_osn.py` (dòng 140, 149) chỉ lấy đều bằng `np.linspace` toàn video, chưa có chế độ **cửa sổ 8–16 frame liên tiếp** như đề cương.<br>2) **Thứ tự xử lý:** Đề cương (Mục 6.2c) yêu cầu *biến đổi video nguồn → giải mã/cắt mặt → lấy cửa sổ frame*, nhưng `dataset_osn.py` đang lấy 8 frame rời rạc trước rồi mới nén H.264.<br>3) **Lệch Face Crop:** `app_demo.py` (dòng 56–108) cắt mặt bằng Haar Cascade (margin 35%) rồi resize `384×384`, sau đó `CLIP_PREPROCESS` lại `Resize(440) → CenterCrop(384)` (vô tình cắt mất viền mặt vừa giữ), trong khi `dataset_osn.py` đọc video không có bước cắt khuôn mặt. Ngoài ra, `dataset_osn.py` đọc tuần tự mọi frame bằng `cap.read()` (chậm) và âm thầm chèn frame đen `np.zeros` khi lỗi đọc video (dòng 159). |
| Chọn và chạy mô hình cơ sở E0 (ViT tiền huấn luyện, đơn khung) cùng mô hình đối chứng | **Đang làm bị khác đề cương** | `model.py` (dòng 87–103) đã nạp `buildborderless/CommunityForensics-DeepfakeDet-ViT`. Tuy nhiên:<br>1) `spatial_video_logit` (`model.py`, dòng 162) nhân `frame_sp_logits` với `attn_scores` sinh ra từ `QualityGuidedTemporalAdapter`, nên nhánh baseline spatial **đang bị phụ thuộc vào adapter thời gian** chứ không phải E0 đơn khung thuần (mean pooling).<br>2) Chưa có flag tách riêng E0; chưa có mô hình đối chứng nào khác và chưa có kết quả chạy E0 được lưu lại. |
| Chốt giao thức đánh giá: AUC cấp video (chỉ số chính), F1, Balanced Accuracy, ΔAUC | **Làm một phần** | `evaluate_metrics.py` (dòng 18–52) đã tính ROC-AUC cấp video, F1, Accuracy, EER; nhưng **thiếu Balanced Accuracy, Precision, Recall, ΔAUC** (`AUC_reference - AUC_degraded`) và đo chi phí suy luận. Hàm `compute_eer` (`brentq`, dòng 13) dễ gặp `ValueError` khi ROC suy biến hoặc tập mẫu nhỏ. |
| Cố định seed, ghi log cấu hình | **Chưa làm** | Chưa có hàm cố định seed (`random`, `numpy`, `torch`, `worker_init_fn` cho DataLoader), chưa có file config (YAML/JSON) hay CLI `argparse`, toàn bộ siêu tham số đang hardcode trong `train.py` và `evaluate_metrics.py`. |

---

## 2. Giai đoạn 01/2027: Benchmark suy giảm chất lượng

**Kết quả cần đạt:** manifest dữ liệu, cấu hình tái lập; biểu đồ AUC theo từng biến đổi.

| Hạng mục trong đề cương | Tình trạng | Ghi chú / Lưu ý đối chiếu mã nguồn & tài liệu |
| :--- | :--- | :--- |
| **01 đến 15/01: Tạo bộ kiểm thử suy giảm** | | |
| Pipeline nén H.264 theo nhiều mức CRF | **Làm một phần** | `OSNDegradationSimulator.encode_decode_h264_in_memory` (`dataset_osn.py`, dòng 22–67) đã nén `libx264` (`yuv420p`) trong bộ nhớ theo `crf`; `evaluate_metrics.py` (dòng 59) có danh sách `crf_levels = [0, 23, 30, 35, 40, 45]`. **Lưu ý:** Cần chuyển sang nén cấp file/luồng video nguồn trước khi lấy mẫu; ngoài ra `CRF = 0` trong `evaluate_metrics.py` (dòng 65) vẫn chạy qua `eval_scale=0.75` và chuyển đổi `yuv420p` nên không phải video tham chiếu gốc. |
| Pipeline giảm độ phân giải theo các mức tỷ lệ xác định | **Làm một phần** | `dataset_osn.py` có `scale_factors=(0.35, 0.5, 0.75, 1.0)` và `fixed_scale`, nhưng nén xong lại phóng ngược về `(orig_w, orig_h)` bằng `INTER_LINEAR`, và `evaluate_metrics.py` chưa có hàm benchmark thay đổi độ phân giải độc lập (đang hardcode `eval_scale=0.75`). |
| Pipeline giảm FPS (tái lấy mẫu và mã hóa lại video) | **Chưa làm** | `dataset_osn.py` (dòng 34) gán cứng `rate=24` trên chuỗi frame đã lấy mẫu, chưa có bước tái lấy mẫu FPS thực tế (ví dụ 24 / 15 / 10 FPS) và mã hóa lại video nguồn. |
| Tổ hợp hai và ba biến đổi | **Làm một phần** | Khi train (`dataset_osn.py`, dòng 78–85) có trộn ngẫu nhiên `crf + scale` + 25% multi-hop; `app_demo.py` có preset `crf + scale + num_hops`. Nhưng thiếu biến đổi FPS và `evaluate_metrics.py` chưa có benchmark tổ hợp 2 và 3 biến đổi (nén + resize, nén + FPS, resize + FPS, nén + resize + FPS). |
| Chốt các điều kiện giữ riêng, không dùng khi huấn luyện | **Chưa làm** | Chưa có tệp cấu hình phân định các mức/tổ hợp *seen* (dùng khi train) và *unseen* (unseen severity, unseen combination, unseen codec/domain giữ riêng cho test). |
| Kiểm tra tính đúng đắn của video đầu ra; lưu manifest (codec, CRF, độ phân giải, FPS, thời lượng, phiên bản công cụ, nhãn) | **Chưa làm** | Chưa có script kiểm tra thuộc tính video sau biến đổi (codec, FPS, width, height, duration, frame count) và chưa có module tạo/lưu manifest JSON/CSV. |
| **16 đến 31/01: Đánh giá mô hình gốc** | | |
| Đo E0 và mô hình đối chứng trên dữ liệu tham chiếu, từng biến đổi và tổ hợp | **Chưa làm** | Mới có hàm `run_crf_degradation_benchmark` (`evaluate_metrics.py`, dòng 55–77) in bảng theo CRF ra console (chưa có script entrypoint, chưa tách riêng E0 chuẩn, chưa có mô hình đối chứng và chưa có số liệu chạy thực tế). |
| Phân tích yếu tố gây suy giảm lớn nhất; so sánh video thật và giả (RQ1, RQ2) | **Chưa làm** | Chưa có code thống kê tỷ lệ lỗi theo lớp (`REAL → FAKE` vs `FAKE → REAL`), confusion matrix hay phân tích dữ liệu cho RQ1, RQ2. |
| So sánh cách chọn 8–16 frame liên tiếp với chọn đều trên toàn video | **Chưa làm** | Hiện chỉ hỗ trợ `np.linspace` (chọn đều), chưa cài đặt chế độ chọn cửa sổ liên tiếp. |
| Đánh giá riêng việc giảm FPS của tệp video và giảm số frame đầu vào | **Chưa làm** | Chưa triển khai giảm FPS tệp video và chưa có kịch bản benchmark tách biệt với số frame đầu vào `T`. |

---

## 3. Giai đoạn 02 đến 03/2027: Cải tiến, huấn luyện

**Kết quả cần đạt:** checkpoint, mã nguồn, log và kết quả ablation trên tập validation.

| Hạng mục trong đề cương | Tình trạng | Ghi chú / Lưu ý đối chiếu mã nguồn & tài liệu |
| :--- | :--- | :--- |
| **Tháng 02/2027: Cấu hình chính (có nghỉ Tết Nguyên đán)** | | |
| Dùng Community Forensics ViT làm bộ trích xuất đặc trưng (ưu tiên đóng băng) | **Đã làm** | `OSNRobustDeepfakeViT` (`model.py`, dòng 80–120) đã nạp `buildborderless/CommunityForensics-DeepfakeDet-ViT`, trích xuất CLS token 384 chiều, đóng băng `vit` và `spatial_classifier`, và xử lý theo chunk (`spatial_chunk_size=8`). **Lưu ý:** Cần test thực tế trên RTX 3050 (4GB VRAM) xem `spatial_chunk_size=8` có gây OOM không; ngoài ra nếu bật `unfreeze_last_block=True`, `train.py` hiện chưa lưu trọng số block cuối vào checkpoint. |
| Tăng cường dữ liệu suy giảm ngẫu nhiên: nén H.264, độ phân giải, FPS | **Đang làm bị khác đề cương** | `OSNDegradationSimulator` (`dataset_osn.py`, dòng 14–87) mới hỗ trợ nén H.264 (`crf_range=(23, 42)`), resize (`0.35, 0.5, 0.75, 1.0`) và multi-hop 25%, **chưa có biến đổi FPS** và đang nén trên frame rời rạc sau lấy mẫu. |
| Huấn luyện E1: E0 + tăng cường dữ liệu | **Chưa làm** | Chưa có cấu hình chạy riêng E1. **Lưu ý thiết kế:** Trong `model.py` hiện tại, cả `vit` và `spatial_classifier` đều bị đóng băng (`requires_grad = False`), nên nếu tắt `temporal_adapter` để chạy E1 thì không còn tham số nào để train (cần quy định rõ E1 có mở khóa `spatial_classifier`/head nhẹ hay không). |
| Xây dựng Temporal Adapter (Temporal Conv1D + BiGRU) | **Đang làm bị khác đề cương** | `QualityGuidedTemporalAdapter` (`model.py`, dòng 8–77) đã có nhánh Conv1D (`kernel_size=3, 5`) + BatchNorm1D + GELU + BiGRU 2 tầng + residual connection. Tuy nhiên: (1) đang gắn cứng luôn cơ chế Attention Pooling và Fusion của E4 vào cùng class; (2) tên `QualityGuided...` không khớp thực tế vì chưa có chỉ số đo chất lượng ảnh; (3) chưa làm việc trên chuỗi frame liên tiếp. |
| Huấn luyện E2: E1 + Temporal Adapter | **Chưa làm** | `train.py` chưa có entrypoint `if __name__ == "__main__":` / CLI để chạy, chưa tách riêng được E2 khỏi E3 (Alignment) và E4 (Attention/Fusion), chưa có checkpoint hay log huấn luyện. **Lưu ý kỹ thuật:** Trên CPU, `autocast(..., dtype=torch.float16)` (`train.py`, dòng 80) có thể lỗi op; `num_workers=2` trên Windows bắt buộc phải nằm trong khối `if __name__ == "__main__":`. |
| **Tháng 03/2027: Mở rộng và ablation** | | |
| E3: E2 + căn chỉnh đặc trưng giữa video gốc và suy giảm (nếu điều kiện cho phép) | **Đang làm bị khác đề cương** | `QualityInvariantLoss` (`train.py`, dòng 13–36) đã viết sẵn `cosine_sim` giữa `deg` và `raw.detach()` với `lambda_align=0.5`, nhưng bị **gắn cứng mặc định vào hàm train chính** thay vì là tùy chọn mở rộng E3 có thể bật/tắt; chưa có kết quả thực nghiệm. (Cần tránh gọi nhầm là Teacher–Student hoặc Contrastive Learning đầy đủ trong docstring/tài liệu). |
| E4: E3 + Attention/Fusion (nếu điều kiện cho phép) | **Đang làm bị khác đề cương** | `attention_weights` (Temporal Attention Pooling) và `fusion_alpha` (`model.py`, dòng 34–39, 118, 162–165) đã được tích hợp sẵn vào kiến trúc mặc định, chưa có flag bật/tắt để so sánh ablation với E2/E3; chưa có quality metric nếu muốn đặt tên Quality-Guided Attention. |
| Tinh chỉnh cách lấy cửa sổ frame và siêu tham số, chỉ dựa trên validation | **Chưa làm** | `train.py` (dòng 56) hiện hardcode một cấu hình validation duy nhất (`eval_crf=38, eval_scale=0.5`), chưa đánh giá đa điều kiện trên validation và chưa tinh chỉnh cửa sổ frame/siêu tham số. |
| Ablation từng thành phần (RQ3) | **Chưa làm** | Chưa tách được E0–E4 trong code và chưa có log/kết quả ablation. |
| Lặp huấn luyện với nhiều seed khi đủ tài nguyên | **Chưa làm** | Chưa hỗ trợ cấu hình seed và lặp nhiều lần. |
| Chốt cấu hình cuối (hạn 31/03) | **Chưa làm** | Phụ thuộc kết quả ablation giai đoạn trên. |

---

## 4. Giai đoạn 04/2027: Đánh giá, báo cáo

**Kết quả cần đạt:** bảng so sánh, báo cáo khoa học, mã nguồn và video trình diễn.

| Hạng mục trong đề cương | Tình trạng | Ghi chú / Lưu ý đối chiếu mã nguồn & tài liệu |
| :--- | :--- | :--- |
| **01 đến 15/04: Đánh giá cuối** | | |
| Kiểm thử các biến đổi đã xuất hiện khi huấn luyện | **Chưa làm** | Chưa có tập dữ liệu/checkpoint đã huấn luyện và ma trận đánh giá seen conditions. |
| Kiểm thử các điều kiện chưa thấy khi huấn luyện | **Chưa làm** | Chưa phân tách unseen severity / unseen combination / unseen codec trong pipeline đánh giá. |
| So sánh các cấu hình: AUC, F1, Balanced Accuracy, ΔAUC | **Làm một phần** | `evaluate_metrics.py` mới có khung đánh giá theo dải CRF cho 1 model tại chỗ, thiếu Balanced Accuracy, ΔAUC và so sánh bảng giữa các cấu hình E0–E4. |
| Đo tốc độ suy luận mỗi video và chi phí tính toán | **Chưa làm** | Mới có đếm tổng tham số và tham số huấn luyện trong khối test nhanh `model.py` (dòng 186–188); chưa có code đo thời gian suy luận/video, peak VRAM và FLOPs. |
| Ước lượng khoảng tin cậy bằng bootstrap theo video (khi đủ dữ liệu) | **Chưa làm** | Chưa triển khai hàm bootstrap theo video trên tập test. |
| Kiểm thử mở rộng trên Celeb-DF (nếu có quyền truy cập và tài nguyên) | **Chưa làm** | Chưa tích hợp dữ liệu và script chạy cross-dataset trên Celeb-DF. |
| Phân tích sai sót, trường hợp còn hạn chế | **Chưa làm** | Chưa có kết quả thực nghiệm để phân tích lỗi. |
| **16 đến 30/04: Hoàn thiện sản phẩm** | | |
| Hoàn thiện báo cáo khoa học, bảng và biểu đồ | **Chưa làm** | Mới có đề cương `.docx` và biểu đồ cho 1 video đơn lẻ trong giao diện demo; chưa có script sinh bảng/biểu đồ tổng hợp thực nghiệm cho báo cáo. |
| Đóng gói mã nguồn, tệp cấu hình, hướng dẫn tái lập | **Làm một phần** | Đã có repo Git, mã nguồn prototype và `requirements.txt`, nhưng:<br>1) `requirements.txt` thiếu `streamlit`, `plotly`, `scipy` mà code đang import.<br>2) Chưa có tệp cấu hình chuẩn và hướng dẫn/CLI chạy `train.py`, `evaluate_metrics.py`.<br>3) Trong `osn-robust-deepfake-vit/` còn tồn tại 7 file rỗng 0 byte bị commit nhầm (`0.85`, `99.0`, `decision_threshold`, `dict`, `float`, `list`, `np.ndarray`) cần dọn sạch. |
| Hoàn thiện manifest và quy tắc tách tập (tuân thủ giấy phép dữ liệu) | **Chưa làm** | Chưa có module tạo/xuất manifest và quy tắc split đi kèm repo. |
| Demo nhận diện video (nếu kịp) và video trình diễn | **Đang làm bị khác đề cương** | `app_demo.py` đã xây dựng giao diện Streamlit hoàn chỉnh (upload video, face crop, heatmap nhiễu khối, biểu đồ frame prob & attention). Tuy nhiên:<br>1) Khác tiền xử lý với `dataset_osn.py` (Haar Cascade + double resize làm cắt mất viền mặt; khi tắt `auto_crop` thì resize méo tỷ lệ về `384×384`).<br>2) Đặt tên preset theo TikTok/Zalo/YouTube/Facebook dù tài liệu lưu ý không trình bày như thông số chính thức của nền tảng.<br>3) Nếu chưa nạp checkpoint, giao diện vẫn xuất kết luận REAL/FAKE từ Temporal Adapter khởi tạo ngẫu nhiên.<br>4) Chưa có video trình diễn sản phẩm. |
| Gửi giảng viên hướng dẫn góp ý, chỉnh sửa và nộp | **Chưa làm** | Chờ hoàn thiện thực nghiệm và báo cáo. |

---

## 5. Khuyến nghị ưu tiên xử lý ngay để đồng bộ với Giai đoạn 1 & 2

1. **Vệ sinh & đồng bộ tài liệu (`README.md`, `requirements.txt`, xóa 7 file 0 byte):** Gỡ các số liệu/tuyên bố chưa kiểm chứng ở `README.md`, bổ sung `streamlit`, `plotly`, `scipy` vào `requirements.txt`.
2. **Thống nhất tiền xử lý & sửa `dataset_osn.py`:** Bỏ double-resize `384 → 440 → CenterCrop(384)` ở `app_demo.py`; đồng bộ một hàm trích xuất khuôn mặt + resize/crop dùng chung cho cả dataset và demo; thêm chế độ lấy cửa sổ 8–16 frame liên tiếp song song với `np.linspace`; bổ sung biến đổi file-level (đặc biệt là giảm FPS thực tế) và sửa trường hợp `CRF = 0` để giữ nguyên bản gốc làm mốc tham chiếu.
3. **Tách flag Ablation E0–E4 trong `model.py` và `train.py`:** Tách `spatial_mean_logit` (E0 chuẩn) khỏi `spatial_attn_logit`; thêm config/CLI bật tắt độc lập `OSN Aug` (E1), `Temporal Adapter` (E2), `Feature Alignment` (E3), `Attention/Fusion` (E4); cố định seed và lưu checkpoint đầy đủ.
4. **Hoàn thiện `evaluate_metrics.py`:** Bổ sung `Balanced Accuracy`, `Precision`, `Recall`, `ΔAUC`, đo thời gian suy luận/VRAM, xử lý `compute_eer` an toàn, và chạy kiểm chứng E0 trên tập nhỏ trước khi bước vào huấn luyện E1–E2.
