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
| Đọc sâu tài liệu: CNN/SBI, đặc trưng tần số, không gian–thời gian, ViT, SDAug, distillation/contrastive, mô hình nhận biết mức nén | **Đã làm** | Đã tổng hợp trong Đề cương (Mục 4, Tài liệu tham khảo [1]–[11]) và [AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md](./AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md) (Mục 2, 12.2). Đã gỡ các số liệu chưa kiểm chứng khỏi `README.md`. **Lưu ý:** Cần kiểm tra lại metadata/số liệu từ bài báo gốc trước khi viết báo cáo. |
| Lập bảng tổng quan: cơ chế, ưu điểm, hạn chế, điều kiện thí nghiệm | **Làm một phần** | `Docs/AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md` (Mục 2.1–2.7) đã hệ thống hóa 6 hướng theo *Cơ chế / Ưu điểm / Hạn chế / Bài học* và `README.md` đã tóm tắt đồng bộ. Tuy nhiên, trong repo chưa có bảng tổng quan đầy đủ kèm cột **điều kiện thí nghiệm** của từng công trình [1]–[11]. |
| Xin quyền và tải FaceForensics++; cân nhắc Celeb-DF cho kiểm thử mở rộng | **Chưa làm** | Trong repo chưa có dữ liệu, manifest hay script chuẩn hóa cho FaceForensics++ / Celeb-DF. **Lưu ý:** Không commit video gốc/dataset lên Git (đã có trong `.gitignore`). |
| Cố định phạm vi đề tài và câu hỏi nghiên cứu RQ1–RQ3 | **Đã làm** | Đã chốt rõ trong Đề cương (Mục 3, 5), `Docs/AI_PROJECT_CONTEXT_DEEPFAKE_OSN.md` (Mục 1.4, 1.5) và đồng bộ lại trong `README.md`. |
| **Tháng 12/2026: Mô hình cơ sở và giao thức (hạn 31/12)** | | |
| Tách dữ liệu theo video gốc (và theo danh tính khi khả thi) trước khi tạo bản suy giảm | **Làm một phần** | Đã xây dựng công cụ `prepare_manifest.py` (chia `train/val/test` theo `source_video_id` / `identity_id` trước khi biến đổi, kèm kiểm tra chống rò rỉ và hỗ trợ `generic`, `faceforensics`, `celebdf`) và `DeepfakeVideoDataset` đọc từ manifest. **Còn thiếu:** Dữ liệu thật (`FaceForensics++` / `Celeb-DF`) để sinh manifest thực tế. |
| Xây dựng tiền xử lý: giải mã, trích xuất khuôn mặt, lấy cửa sổ frame | **Đã làm** | Đã chuẩn hóa tại `preprocessing.py` và `dataset_osn.py`: (1) hỗ trợ cả `uniform` (`np.linspace`) và `contiguous` (cửa sổ `T` frame liên tiếp); (2) biến đổi cấp luồng/file video **trước** khi lấy mẫu frame; (3) thống nhất face crop + 1 lần resize giữa `dataset_osn.py` và `app_demo.py`, bỏ chèn frame đen im lặng khi lỗi. *(Lưu ý: `opencv-python 5.1.0` trong `.venv` hiện tại không có `CascadeClassifier` nên tự động fallback về center square crop có cảnh báo; trên Colab/Kaggle OpenCV 4.x hoặc khi cài `opencv-python<5` sẽ dùng Haar Cascade bình thường).* |
| Chọn và chạy mô hình cơ sở E0 (ViT tiền huấn luyện, đơn khung) cùng mô hình đối chứng | **Làm một phần** | `model.py` đã tách `spatial_mean_logit` (E0 chuẩn, hoàn toàn độc lập với `LightweightTemporalAdapter`) cùng cờ cấu hình `E0–E4` và đã kiểm chứng qua bộ test tự động. **Còn thiếu:** Chạy `E0` và mô hình đối chứng trên dataset thật để lưu kết quả baseline. |
| Chốt giao thức đánh giá: AUC cấp video (chỉ số chính), F1, Balanced Accuracy, ΔAUC | **Đã làm** | `evaluate_metrics.py` đã hoàn thiện đầy đủ chỉ số cấp video (`AUC`, `ΔAUC`, `Balanced Accuracy`, `F1`, `Precision`, `Recall`, `EER` an toàn, confusion matrix `REAL↔FAKE`), đo `ms/vid` và peak VRAM. |
| Cố định seed, ghi log cấu hình | **Đã làm** | Đã tạo `repro_utils.py` (`set_seed`, `seed_worker`, `make_generator`, `save_run_metadata`) cùng bộ file config `configs/e0_baseline.json` → `e4_attention_fusion.json` và CLI `argparse` trong `train.py`, `evaluate_metrics.py`, `prepare_manifest.py`. |

---

## 2. Giai đoạn 01/2027: Benchmark suy giảm chất lượng

**Kết quả cần đạt:** manifest dữ liệu, cấu hình tái lập; biểu đồ AUC theo từng biến đổi.

| Hạng mục trong đề cương | Tình trạng | Ghi chú / Lưu ý đối chiếu mã nguồn & tài liệu |
| :--- | :--- | :--- |
| **01 đến 15/01: Tạo bộ kiểm thử suy giảm** | | |
| Pipeline nén H.264 theo nhiều mức CRF | **Làm một phần** | `OSNDegradationSimulator.degrade_video_file` (`dataset_osn.py`) đã nén `libx264` (`yuv420p`) cấp file theo `crf`, giữ nguyên bản gốc khi `CRF=0`; `repro_utils.py` (`DEFAULT_EVAL_CONDITIONS`) và `evaluate_metrics.py` đã có benchmark theo dải CRF. **Còn thiếu:** Chạy tạo biến thể và đánh giá trên dataset thật. |
| Pipeline giảm độ phân giải theo các mức tỷ lệ xác định | **Làm một phần** | `OSNDegradationSimulator` và `evaluate_metrics.py` đã hỗ trợ giảm độ phân giải độc lập (`0.35`, `0.50`, `0.75`, `1.0`) không phóng ngược làm sai metadata. **Còn thiếu:** Chạy trên dataset thật. |
| Pipeline giảm FPS (tái lấy mẫu và mã hóa lại video) | **Làm một phần** | `OSNDegradationSimulator` đã triển khai tái lấy mẫu FPS thực (`src_fps → min(target_fps, src_fps)`) trước khi mã hóa lại H.264 và kiểm chứng trên video tổng hợp (`24 → 12 FPS`). **Còn thiếu:** Chạy trên dataset thật. |
| Tổ hợp hai và ba biến đổi | **Làm một phần** | `OSNDegradationSimulator`, `DEFAULT_EVAL_CONDITIONS` và `evaluate_metrics.py` đã hỗ trợ tổ hợp `CRF + scale + FPS + multi-hop`. **Còn thiếu:** Chạy trên dataset thật. |
| Chốt các điều kiện giữ riêng, không dùng khi huấn luyện | **Làm một phần** | `configs/e1..e4.json` đã tách dải train *seen* (`crf=[23, 38]`, `scale=[0.5, 0.75, 1.0]`, `fps=[24, 15]`) khỏi các mức `unseen_severity` (`CRF 42/45`, `scale 0.35`, `10 FPS`) và `unseen_combination` trong `DEFAULT_EVAL_CONDITIONS`. **Còn thiếu:** Chốt danh sách cuối cùng theo đặc tính của dataset thật sau khi tải về. |
| Kiểm tra tính đúng đắn của video đầu ra; lưu manifest (codec, CRF, độ phân giải, FPS, thời lượng, phiên bản công cụ, nhãn) | **Làm một phần** | `prepare_manifest.py` đã dùng `probe_video_metadata` kiểm tra video đầu ra (`codec`, `width`, `height`, `fps`, `duration`, `frame_count`) và ghi `manifest.csv/.json`. **Còn thiếu:** Chạy trên dataset thật. |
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
| Tăng cường dữ liệu suy giảm ngẫu nhiên: nén H.264, độ phân giải, FPS | **Làm một phần** | `OSNDegradationSimulator` (`dataset_osn.py`) đã hỗ trợ H.264/CRF, scale, **giảm FPS thực** và multi-hop ở cấp luồng/file trước bước lấy mẫu frame. **Còn thiếu:** Chạy huấn luyện trên dataset thật. |
| Huấn luyện E1: E0 + tăng cường dữ liệu | **Chưa làm** | Đã có `configs/e1_osn_aug.json` (mở khóa `spatial_classifier` 385 tham số trên nền ViT đóng băng) và kiểm thử luồng train; chờ dataset thật để huấn luyện. |
| Xây dựng Temporal Adapter (Temporal Conv1D + BiGRU) | **Đã làm** | `LightweightTemporalAdapter` (`model.py`) đã tách riêng khỏi Attention/Fusion của E4, chuẩn hóa tên gọi, hỗ trợ làm việc trên cửa sổ `contiguous` lẫn `uniform`. |
| Huấn luyện E2: E1 + Temporal Adapter | **Chưa làm** | Đã có `configs/e2_temporal.json`, `train.py` CLI (`if __name__ == "__main__":`, `autocast` an toàn CPU/GPU) và kiểm thử 1 epoch trên dữ liệu tổng hợp; chờ dataset thật để huấn luyện. |
| **Tháng 03/2027: Mở rộng và ablation** | | |
| E3: E2 + căn chỉnh đặc trưng giữa video gốc và suy giảm (nếu điều kiện cho phép) | **Làm một phần** | `DetectionTrainingLoss` (`train.py`) đã tách `use_alignment` theo config (`configs/e3_alignment.json`) với nhánh `raw.detach()`. **Còn thiếu:** Chạy thực nghiệm trên dataset thật. |
| E4: E3 + Attention/Fusion (nếu điều kiện cho phép) | **Làm một phần** | `Temporal Attention Pooling` và `fusion_alpha` (`model.py`) đã tách riêng qua cờ trong `configs/e4_attention_fusion.json`. **Còn thiếu:** Chạy thực nghiệm trên dataset thật. |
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
| Đóng gói mã nguồn, tệp cấu hình, hướng dẫn tái lập | **Đã làm** | Đã có repo Git, `requirements.txt`, bộ config `configs/e0..e4.json`, CLI cho `prepare_manifest.py`, `train.py`, `evaluate_metrics.py`, hướng dẫn chạy cho CPU / RTX 3050 / Colab-Kaggle trong `README.md`, và bộ test tự động `tests/test_pipeline.py`. |
| Hoàn thiện manifest và quy tắc tách tập (tuân thủ giấy phép dữ liệu) | **Làm một phần** | Đã có module `prepare_manifest.py`; chờ áp dụng trên dataset chính thức. |
| Demo nhận diện video (nếu kịp) và video trình diễn | **Làm một phần** | `app_demo.py` đã đồng bộ `preprocessing.py` và simulator cấp file (gồm giảm FPS), đổi nhãn preset thành mức mô phỏng tham khảo và tự fallback về Baseline E0 kèm cảnh báo khi chưa có checkpoint. **Còn thiếu:** Checkpoint đã huấn luyện và video trình diễn sản phẩm. |
| Gửi giảng viên hướng dẫn góp ý, chỉnh sửa và nộp | **Chưa làm** | Chờ hoàn thiện thực nghiệm và báo cáo. |

---

## 5. Khuyến nghị ưu tiên xử lý ngay để đồng bộ với Giai đoạn 1 & 2

1. ~~**Vệ sinh & đồng bộ tài liệu (`README.md`, `requirements.txt`, xóa 7 file 0 byte):**~~ *(Đã xong)* Đã gỡ số liệu/tuyên bố chưa kiểm chứng ở `README.md`, bổ sung `streamlit`, `plotly`, `scipy` vào `requirements.txt` và xóa 7 file 0 byte.
2. ~~**Thống nhất tiền xử lý & sửa `dataset_osn.py`:**~~ *(Đã xong phần code)* Đã tạo `preprocessing.py` dùng chung, hỗ trợ cửa sổ `contiguous` và `uniform`, chuyển `OSNDegradationSimulator` sang biến đổi cấp luồng/file (gồm giảm FPS thực và `CRF=0` giữ gốc), và thêm `prepare_manifest.py`.
3. ~~**Tách flag Ablation E0–E4 trong `model.py` và `train.py`:**~~ *(Đã xong phần code)* Đã tách `E0–E4` trong `model.py`, `configs/` và `train.py` (kèm `repro_utils.py`, seed, CLI, checkpoint đầy đủ).
4. ~~**Hoàn thiện `evaluate_metrics.py` & bộ test tự động:**~~ *(Đã xong phần code)* Đã bổ sung `Balanced Accuracy`, `Precision`, `Recall`, `ΔAUC`, đo thời gian/VRAM, `compute_eer` an toàn và `tests/test_pipeline.py`.
5. **Việc tiếp theo khi có dataset:** Tải `FaceForensics++` (và `Celeb-DF` nếu mở rộng), chạy `prepare_manifest.py`, benchmark `E0` và huấn luyện `E1–E4`.
