# TỔNG QUAN ĐỀ TÀI: NHẬN DIỆN DEEPFAKE BỀN VỮNG TRƯỚC HỆ THỐNG NÉN MẠNG XÃ HỘI (OSN)

## 1. Vấn đề cốt lõi: Vì sao các mô hình bị giảm độ chính xác?
Các mô hình hiện nay đạt AUC 98% trong môi trường lab nhưng rơi xuống 60% khi tải lên TikTok/Zalo. Nguyên nhân là do thuật toán nén H.264 của các mạng xã hội đã **xóa sạch vết giả mạo điểm ảnh (pixel-level artifacts)**.

**=> Bài toán đặt ra:** Làm sao để mô hình vẫn nhận ra được dấu vết giả mạo sau khi video đã trải qua thuật toán nén phức tạp của mạng xã hội?

---

## 2. Các phương pháp chống nhiễu khi nén video hiện nay

### 2.1. Tăng cường Dữ liệu Đặc thù (Domain-Specific Data Augmentation)
*   **Giả lập chuỗi truyền tải OSN (OSN Degradation Pipeline):** Thay vì chỉ dùng các biến đổi ảnh cơ bản (cắt, xoay), tạo chuỗi tăng cường dữ liệu giả lập chính xác quy trình nén của Facebook/TikTok.
*   **Phương pháp SBI:** Nén JPEG nặng chỉ vào vùng ghép mặt hoặc vùng nền trước khi hòa trộn, buộc mô hình học sự khác biệt về "nhiễu nén cục bộ" (compression noise inconsistency).
*   **Mixup/CutMix đa độ phân giải:** Trộn đặc trưng của video chất lượng cao với video chất lượng cực thấp (240p) trong cùng một batch huấn luyện, giúp định tuyến quyết định của mô hình trơn tru hơn.

### 2.2. Giải pháp Cải tiến Kiến trúc Mạng (Architectural Innovations)
*   **Dịch chuyển sang Đặc trưng Không gian - Thời gian (Spatio-Temporal Adapters):** Trích xuất chuỗi 8-16 khung hình liên tiếp qua mô-đun Temporal Convolution (1D) hoặc Temporal Transformer. *Lý do:* Nén H.264 phá hủy nhiễu không gian, nhưng không giấu được nhịp chớp mắt lỗi, sự rung giật (jitter) hay bất đồng bộ hình-âm.
*   **Phân tích Nhiễu phần dư thích nghi (Adaptive Noise Residual):** Dùng bộ lọc SRM hoặc Wavelet (DWT) lấy bản đồ nhiễu. Dùng Attention để bỏ qua nhiễu có tính chu kỳ (do nén H.264 $16 \times 16$) và tập trung vào dị thường cục bộ.
*   **Tích hợp Đa phương thức Hình - Âm (Audio-Visual Fusion):** So sánh đặc trưng Lip-sync qua các mạng như Wav2Vec2 và Video-ViT để phát hiện giả mạo ngay cả ở chất lượng 360p.

### 2.3. Giải pháp Học Chưng cất Tri thức Đối chiếu (Contrastive Knowledge Distillation)
*   **Kiến trúc Teacher - Student:** Teacher học trên video gốc (c0), Student học trên video nén nặng (c40).
*   **Căn chỉnh Đặc trưng (Feature Alignment):** Dùng Cosine Similarity hoặc MSE ép Student xuất ra vector giống hệt Teacher, giúp Student phớt lờ "sương mù" nhiễu nén.
*   **Contrastive Loss:** Kéo cụm video "Thật" lại gần nhau và đẩy cụm video "Giả" ra xa trong không gian vector bất kể độ nén.

### 2.4. Giải pháp Hậu xử lý và Đánh giá Đa điểm (Ensemble & Multi-crop)
*   **Lấy mẫu cắt vùng (Multi-crop Inference):** Trích xuất đồng thời toàn khuôn mặt, vùng mắt (nhỏ), vùng miệng (nhỏ) và tính trung bình trọng số kết quả.
*   **Bỏ phiếu theo chuỗi thời gian (Temporal Voting):** Chạy mô hình trên 50 khung hình trải đều, loại bỏ 10% kết quả nhiễu cao/thấp nhất (loại bỏ "I-frames" lỗi) và tính trung bình.

---

## 3. Phân tích 6 Trường phái Mô hình Trước đây

1.  **Nhóm 1: Mạng Tích chập Không gian (Spatial CNN-based Detectors)**
    *   *Ưu điểm:* Đơn giản, nhẹ, khai thác tốt lỗi kết cấu cục bộ khi chưa can thiệp hậu kỳ.
    *   *Nhược điểm:* Học vẹt (Shortcut Learning); suy sụp hoàn toàn qua bộ mã hóa video nén H.264 (CRF>=30).
2.  **Nhóm 2: Mô hình Miền tần số và Nhiễu phần dư (Frequency-Aware Detectors)**
    *   *Ưu điểm:* Phát hiện dấu vết "bàn cờ" (checkerboard); cải thiện 4-7% AUC trên video nén.
    *   *Nhược điểm:* Bị xung đột lưới nén (Grid Alignment Conflict) khi thay đổi kích thước và nén lại; yếu trước bộ lọc làm nét/khử nhiễu của TikTok.
3.  **Nhóm 3: Mô hình Ranh giới Pha trộn & Giả lập Tự giám sát (Blending-Boundary / SBI)**
    *   *Ưu điểm:* Tổng quát hóa chéo tập dữ liệu (Cross-dataset) xuất sắc.
    *   *Nhược điểm:* Điểm mù với Deepfake sinh toàn khung hình (Sora, Kling); suy giảm mạnh khi hạ độ phân giải xuống 360p/480p.
4.  **Nhóm 4: Mô hình Nhất quán Không gian - Thời gian (Spatio-Temporal & Physiological)**
    *   *Ưu điểm:* Chống nén mạng xã hội cực tốt (bắt lỗi rung giật, lệch nhịp).
    *   *Nhược điểm:* Nặng, độ trễ và chi phí (VRAM/FLOPs) cực cao; dễ bị hiện tượng "lười học thời gian" (Spatial Overfitting).
5.  **Nhóm 5: Mô hình Nền tảng & Vision Transformer (Foundation Models)** (Xu hướng 2024-2026)
    *   *Ưu điểm:* Khắc phục tầm nhìn cục bộ của CNN; nhận diện tốt cả Deepfake ghép mặt lẫn Diffusion hiện đại.
    *   *Nhược điểm:* Suy giảm nghiêm trọng trước nhiễu nén khối H.264; cơ chế Patch 16x16 trùng khớp với Macroblock 16x16 của H.264 gây nhiễu Attention.
6.  **Nhóm 6: Mô hình Học Bất biến Nén (Compression-Robust Models)**
    *   *Ưu điểm:* Tăng mạnh độ chính xác (8-18% AUC) trên dữ liệu thực tế tải từ MXH mà không tăng kích thước suy luận (Teacher-Student).
    *   *Nhược điểm:* Đa số mới áp dụng trên CNN ảnh tĩnh (2D), chưa khai thác triệt để ViT kết hợp tính nhất quán Thời gian.

*(Bảng so sánh chi tiết: [Link Gemini](https://share.gemini.google/RdQcV7U7j6oL))*

---

## 4. Tóm lược Nhược điểm Liên quan & Đề xuất Phương án Tổng thể

**Vấn đề:** 
*   CNN thuần không gian học vẹt nhiễu tần số cao và bị "mù" khi qua nén. 
*   Mạng 3D-CNN/Video Transformer chống nén tốt nhưng quá nặng, không khả thi cho máy cá nhân và thực tế.

**Ý TƯỞNG CHÍNH:** Trong lúc nạp video (Dataloader), tự động ép nén H.264 ngẫu nhiên (CRF 23-45) và hạ độ phân giải mô phỏng đường truyền MXH.

**PHƯƠNG PHÁP TỔNG THỂ (HYBRID APPROACH):**
Lai ghép giữa giải pháp Kiến trúc mạng (2), Nhóm 4, Tăng cường dữ liệu (1), Nhóm 6 và sử dụng backbone ViT. Mô hình gồm 3 module chính:

1.  **Mô-đun Không gian (Frozen Spatial Backbone):**
    Tận dụng mạng *CommunityForensics-ViT (CVPR 2025)* tiền huấn luyện trên 4.803 bộ sinh ảnh giả. Đóng băng (freeze) mạng này làm bộ trích xuất đặc trưng siêu nhạy để giải quyết bài toán tổng quát hóa.
2.  **Mô-đun Thời gian (Lightweight Temporal Adapter):**
    Trích xuất chuỗi 8-16 khung hình liên tiếp. Đặc trưng từ ViT được đẩy qua mạng 1D-CNN và BiGRU siêu nhẹ. *Nguyên lý:* Bắt các lỗi rung giật, lệch pha chớp mắt/cử động môi mà nén H.264 không thể che giấu.
3.  **Mô-đun Chú ý chất lượng (Quality-Guided Fusion):**
    Thiết kế cơ chế Attention tự động đo lường độ mờ/nhiễu khối của video. Khung hình nào bị nhiễu khối nặng sẽ tự động bị hạ trọng số, dồn quyết định vào chuỗi chuyển động thời gian.

### Chạy code: (code này t đang test nên lấy tạm dataset từ code PyTorch)
**bash**
* pip install -r requirements.txt
* streamlit run app_demo.py
###
