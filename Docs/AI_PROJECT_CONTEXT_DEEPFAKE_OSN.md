# PROJECT CONTEXT --- OSN-Robust Deepfake Video Detection

> Tài liệu ngữ cảnh cho AI coding agent và thành viên phát triển dự án.\
> Phiên bản: 1.0 --- Cập nhật: 21/12/2026\
> Ngôn ngữ: Tiếng Việt\

------------------------------------------------------------------------

## 0. Hướng dẫn dành cho AI

Tài liệu này mô tả bài toán nghiên cứu, định hướng phương pháp, kiến
trúc mục tiêu, trạng thái prototype và kế hoạch phát triển. Mục tiêu là
giúp AI hiểu đúng dự án trước khi giải thích, đề xuất thiết kế hoặc vibe
code.

### Quy tắc bắt buộc

1.  Đọc và hiểu mã nguồn dự án trước khi sửa code. Kiểm tra
    nhánh/commit hiện tại vì code có thể đã thay đổi so với tài liệu
    này.
2.  Phân biệt rõ: **đã có trong code**, **định hướng cần triển khai**,
    và **đề xuất mở rộng**. Không mô tả chức năng là hoàn thành chỉ vì
    nó có trong đề cương.
3.  Không bịa số liệu Accuracy/AUC/F1, kết quả huấn luyện, checkpoint
    hoặc tuyên bố mô hình tốt hơn khi chưa có thực nghiệm.
4.  Ưu tiên thay đổi nhỏ, có thể kiểm thử và giữ tương thích với
    pipeline hiện tại. Không tự ý viết lại toàn bộ kiến trúc.
5.  Không tự mở rộng sang nhánh âm thanh, 3D-CNN lớn, Video Transformer
    lớn, SRM/DWT hoặc Teacher--Student đầy đủ nếu chưa được yêu cầu.
6.  Không đưa dataset, video gốc, checkpoint lớn hoặc dữ liệu riêng tư
    vào Git khi chưa được nhóm cho phép.
7.  Mọi thí nghiệm phải có cấu hình, seed, log và cách tái lập. Các
    phiên bản của cùng một video nguồn phải nằm trong cùng một split.
8.  Nếu code mâu thuẫn với tài liệu, hãy nêu rõ mâu thuẫn và đề xuất
    đồng bộ; không âm thầm giả định.
9.  Giải thích kỹ thuật bằng tiếng Việt dễ hiểu. Khi viết code, giữ
    tensor shape, nhãn và preprocessing nhất quán.
10. Không tuyên bố mô phỏng chính xác thuật toán nội bộ của
    TikTok/Facebook/Zalo. Dùng cách diễn đạt "mô phỏng các dạng suy giảm
    thường gặp khi chia sẻ trực tuyến".

------------------------------------------------------------------------

## 1. Thông tin và mục tiêu dự án

### 1.1. Tên đề tài

**Tiếng Việt:** Nghiên cứu nâng cao độ bền vững của mô hình nhận diện
deepfake video trước các biến đổi chất lượng trong quá trình chia sẻ
trực tuyến.

**Tiếng Anh:** Enhancing the Robustness of Deepfake Video Detection
Models Against Quality Degradations During Online Sharing.

### 1.2. Bài toán

Mô hình nhận diện Deepfake có thể hoạt động tốt trên video chất lượng
cao nhưng suy giảm hiệu quả khi video được chia sẻ trực tuyến và bị: -
Nén/mã hóa lại bằng codec như H.264. - Giảm độ phân giải. - Giảm tốc độ
khung hình. - Nén nhiều lần. - Kết hợp nhiều biến đổi cùng lúc.

Các phép biến đổi có thể làm mờ, loại bỏ hoặc thay đổi dấu vết hình ảnh
mà mô hình đang dựa vào. Vì vậy, kết quả tốt trên dữ liệu chuẩn chưa
chắc phản ánh khả năng hoạt động trong điều kiện thực tế.

### 1.3. Mục tiêu tổng quát

Đánh giá có hệ thống ảnh hưởng của nén video, giảm độ phân giải, giảm
FPS và các tổ hợp biến đổi đến hiệu quả nhận diện Deepfake; từ đó triển
khai và kiểm chứng phương pháp cải thiện độ bền vững với chi phí tính
toán phù hợp.

### 1.4. Câu hỏi nghiên cứu

-   **RQ1 --- Research Question (câu hỏi nghiên cứu) 1:** Nén video,
    thay đổi độ phân giải và giảm FPS ảnh hưởng thế nào đến hiệu quả
    nhận diện Deepfake?
-   **RQ2:** Khi nhiều biến đổi xảy ra đồng thời, mức suy giảm có khác
    hoặc nghiêm trọng hơn từng biến đổi riêng lẻ không?
-   **RQ3:** Kết hợp tăng cường dữ liệu suy giảm chất lượng, học đặc
    trưng thời gian và căn chỉnh đặc trưng có giúp mô hình duy trì hiệu
    quả tốt hơn trong điều kiện chưa thấy khi huấn luyện không?

### 1.5. Phạm vi

-   Phân loại video khuôn mặt thành `REAL` (thật) và `FAKE` (giả
    mạo/Deepfake).
-   Trọng tâm là **độ bền vững trước suy giảm chất lượng video**, không
    phải tạo một mô hình Deepfake hoàn toàn mới từ đầu.
-   Ưu tiên dữ liệu hình ảnh/video và đặc trưng không gian--thời gian.
-   **Âm thanh chưa thuộc phạm vi hiện tại.** Không tự thêm
    Audio-Visual/Lip-sync.
-   Bộ giả lập OSN là mô phỏng kỹ thuật có kiểm soát, không phải bản sao
    chính xác pipeline của từng nền tảng.
-   Mọi cải thiện đều phải được chứng minh bằng thực nghiệm, không mặc
    định phương pháp đề xuất chắc chắn tốt hơn.

------------------------------------------------------------------------

## 2. Tổng quan các hướng nghiên cứu đã khảo sát

Nhóm đã tổng hợp các phương pháp theo sáu hướng. Bản tổng hợp dưới đây
phục vụ định hướng; khi viết báo cáo khoa học, cần kiểm tra bài báo gốc
và điều kiện thực nghiệm, không sử dụng số liệu chưa xác minh.

### 2.1. Spatial CNN-based Detectors --- Mô hình CNN khai thác đặc trưng không gian

**Cơ chế:** Đưa từng frame hoặc vùng khuôn mặt qua CNN 2D như
XceptionNet/EfficientNet để tìm dấu vết cục bộ: kết cấu da, ranh giới
ghép mặt, vùng mắt/miệng và bất thường điểm ảnh.

**Ưu điểm:** Kiến trúc tương đối đơn giản, dễ huấn luyện, suy luận nhẹ;
khai thác tốt dấu vết cục bộ khi video rõ và ít hậu xử lý.

**Hạn chế:** Có thể học đường tắt (shortcut learning), phụ thuộc nhiễu
riêng của dataset; dấu vết cục bộ dễ bị nén/resize làm mờ; không tận
dụng đầy đủ quan hệ thời gian nếu xử lý từng frame độc lập.

**Bài học:** Cần có baseline ảnh tĩnh, nhưng phải đánh giá cả trên video
suy giảm chất lượng.

### 2.2. Frequency-aware Detectors --- Mô hình nhận diện dựa trên miền tần số

**Cơ chế:** Phân tích ảnh trong miền tần số hoặc bản đồ nhiễu phần dư,
dùng DCT, FFT, DWT hoặc SRM để tìm dấu vết do sinh ảnh/ghép mặt và phân
biệt chúng với nhiễu nén.

**Ưu điểm:** Có thể phát hiện dấu vết khó thấy trong RGB; tác động trực
tiếp vào nhiễu và dấu vết nén; bổ sung thông tin cho nhánh không gian.

**Hạn chế:** Codec cũng tạo biến đổi miền tần số nên dấu vết giả mạo và
nhiễu nén có thể chồng lấn; resize, sharpen, denoise và mã hóa lại làm
thay đổi phổ; lọc quá mạnh có thể loại bỏ tín hiệu Deepfake hữu ích;
pipeline phức tạp hơn.

**Bài học:** Cần phân biệt dấu vết giả mạo với nhiễu codec. Nhánh
Frequency/SRM/DWT không phải thành phần ưu tiên hiện tại.

### 2.3. SBI --- Self-Blended Images (ảnh tự pha trộn)

**Cơ chế:** Biến đổi và pha trộn các vùng từ ảnh thật với chính ảnh đó
để tạo mẫu giả lập có dấu vết ranh giới pha trộn.

**Ưu điểm:** Tạo dữ liệu giả lập mà không phụ thuộc hoàn toàn vào một
tập Deepfake có sẵn; có thể hỗ trợ tổng quát hóa giữa các dataset.

**Hạn chế:** Có thể kém hiệu quả với nội dung được sinh toàn khung hình
không có ranh giới ghép mặt; ranh giới pha trộn dễ bị làm mờ khi giảm độ
phân giải và nén mạnh.

**Bài học:** SBI là hướng augmentation tham khảo, không phải thành phần
bắt buộc của prototype.

### 2.4. Spatio-temporal / Physiological --- Mô hình không gian--thời gian và dấu hiệu sinh lý

**Cơ chế:** Học sự thay đổi đặc trưng theo thời gian bằng 1D/3D CNN,
GRU/LSTM, Temporal Transformer hoặc dấu hiệu sinh lý như rPPG.

**Ưu điểm:** Khai thác sự thiếu nhất quán giữa các frame như rung giật,
nhấp nháy, chuyển động khuôn mặt và biểu cảm; bổ sung thông tin mà mô
hình ảnh tĩnh không có.

**Hạn chế:** Mô hình video lớn tốn VRAM/FLOPs và thời gian; hiệu quả phụ
thuộc cách lấy mẫu frame; có thể thiên lệch vào đặc trưng không gian;
giảm FPS thực sự có thể làm mất thông tin chuyển động.

**Bài học:** Thử mô-đun thời gian gọn nhẹ sau backbone ảnh thay vì bắt
đầu bằng 3D-CNN/Video Transformer lớn.

### 2.5. Foundation Models / ViT --- Mô hình nền tảng / mạng biến đổi thị giác

**Cơ chế:** Tận dụng mô hình thị giác tiền huấn luyện trên dữ liệu
lớn/đa dạng. ViT chia ảnh thành patch và dùng Self-Attention để học quan
hệ toàn cục.

**Ưu điểm:** Tận dụng tri thức hình ảnh đã học; giảm nhu cầu huấn luyện
từ đầu; phù hợp làm backbone trích xuất đặc trưng.

**Hạn chế:** Backbone ảnh đơn lẻ không tự mô hình hóa tính liên tục thời
gian; không mặc nhiên bền vững trước mọi codec, mức nén hoặc chỉnh sửa
cục bộ; fine-tuning toàn bộ có thể tốn tài nguyên.

**Bài học:** Dùng Community Forensics ViT làm backbone không gian, ưu
tiên đóng băng trọng số và bổ sung mô-đun thời gian nhỏ.

### 2.6. Compression-robust / Quality-invariant Learning --- Học bền vững với nén / học biểu diễn bất biến theo chất lượng

**Cơ chế:** Tạo nhiều phiên bản chất lượng từ cùng video; huấn luyện để
phân loại đúng và/hoặc tạo biểu diễn gần nhau giữa video gốc và video
suy giảm. Một số công trình dùng Teacher--Student, Siamese Network,
contrastive learning hoặc feature alignment.

**Ưu điểm:** Xử lý trực tiếp tình huống cùng nội dung nhưng khác chất
lượng; có thể giảm phụ thuộc vào dấu vết dễ mất khi nén; kết hợp được
với augmentation và backbone có sẵn.

**Hạn chế:** Teacher--Student/contrastive đầy đủ có thể phức tạp; phụ
thuộc cách tạo cặp, thiết kế loss và mức suy giảm; không tự bảo đảm tổng
quát hóa sang codec/tổ hợp chưa thử.

**Bài học:** Có thể bắt đầu bằng cosine alignment giữa embedding video
gốc và video suy giảm trên cùng một mạng dùng chung trọng số. Không gọi
cách này là Teacher--Student hai mạng độc lập hoặc contrastive learning
đầy đủ.

### 2.7. Kết luận tổng quan

Các hướng trước cho thấy: - Mô hình ảnh tĩnh dễ triển khai nhưng có thể
phụ thuộc dấu vết không gian dễ bị nén phá hủy. - Phân tích tần số xử lý
trực tiếp nhiễu nhưng có nguy cơ nhầm với nhiễu codec và tăng độ phức
tạp. - Mô hình không gian--thời gian khai thác diễn biến frame nhưng mô
hình lớn tốn tài nguyên. - ViT tiền huấn luyện cung cấp backbone mạnh
nhưng chưa tự giải quyết thời gian và suy giảm chất lượng. - SDAug và
học nhất quán xuyên chất lượng là hướng phù hợp để tăng độ đa dạng dữ
liệu và ổn định biểu diễn.

**Hướng nhóm chọn:** Kết hợp tăng cường dữ liệu suy giảm kiểu OSN với
backbone ViT tiền huấn luyện và mô-đun thời gian gọn nhẹ. Feature
Alignment và Attention/Fusion là phần mở rộng cần kiểm chứng.

------------------------------------------------------------------------

## 3. Phương pháp tổng thể của nhóm

### 3.1. Tư tưởng cốt lõi

1.  Cho mô hình tiếp xúc với video bị nén/giảm chất lượng ngay trong
    huấn luyện.
2.  Phân tích cả dấu hiệu hình ảnh trong từng frame và thay đổi đặc
    trưng giữa các frame.
3.  Học biểu diễn nhận diện ổn định hơn khi cùng video bị suy giảm chất
    lượng.

### 3.2. Sơ đồ

``` mermaid
flowchart TD
    A["Video nguồn REAL / FAKE"] --> B["Tách train / validation / test theo video nguồn"]
    B --> C["Tạo bản tham chiếu và bản suy giảm"]
    C --> D["OSN Augmentation: H.264, resize, FPS, multi-hop"]
    C --> E["Video gốc"]
    D --> F["Giải mã và lấy chuỗi frame"]
    E --> F
    F --> G["Tiền xử lý ảnh / face crop thống nhất"]
    G --> H["Frozen Community Forensics ViT"]
    H --> I["Đặc trưng từng frame"]
    I --> J["Spatial branch"]
    I --> K["Temporal Adapter: Conv1D + BiGRU"]
    K --> L["Temporal pooling / Attention tùy cấu hình"]
    J --> M["Spatial logit"]
    L --> N["Temporal logit"]
    M --> O["Fusion"]
    N --> O
    O --> P["REAL / FAKE"]
    E --> Q["Nhánh tham chiếu khi huấn luyện"]
    Q --> R["Feature Alignment tùy cấu hình"]
    P --> S["Đánh giá seen / unseen conditions"]
    R --> S
```

### 3.3. SDAug / OSN Degradation Augmentation

-   **SDAug --- Stochastic Degradation-based Augmentation (tăng cường dữ
    liệu dựa trên suy giảm chất lượng ngẫu nhiên).**
-   **OSN --- Online Social Network (mạng xã hội trực tuyến).**

Trong huấn luyện, tạo phiên bản suy giảm chất lượng từ video nguồn bằng
cách chọn ngẫu nhiên một hoặc nhiều phép biến đổi: - H.264: chuẩn mã hóa
video. - CRF: Constant Rate Factor (hệ số chất lượng không đổi của bộ mã
hóa); CRF cao thường nén mạnh hơn và chất lượng thấp hơn. -
Resize/downscaling: thay đổi/giảm độ phân giải. - FPS: Frames Per Second
(số khung hình mỗi giây); phải giảm FPS thực sự bằng tái lấy mẫu và mã
hóa lại video, không chỉ giảm số frame đầu vào mạng. - Multi-hop
compression: nén/mã hóa nhiều lần để mô phỏng chia sẻ lại.

Nhãn REAL/FAKE giữ nguyên sau biến đổi. Các phiên bản của cùng video
phải nằm cùng split.

### 3.4. Frozen Spatial Backbone --- Community Forensics ViT

-   **ViT --- Vision Transformer (mạng biến đổi thị giác).**
-   **Backbone --- mạng nền tảng/bộ trích xuất đặc trưng.**
-   **Frozen Backbone --- đóng băng trọng số backbone.**

Checkpoint hiện được dùng trong prototype:

`buildborderless/CommunityForensics-DeepfakeDet-ViT`

Mô hình được nạp qua Hugging Face Transformers. Prototype dùng
`ViTForImageClassification`, lấy phần `vit` để trích xuất đặc trưng và
classifier có sẵn làm đầu phân loại không gian.

Đặc điểm code hiện tại: - Hidden size: 384. - Dùng CLS token
(Classification Token --- token đại diện phục vụ phân loại) làm vector
đặc trưng frame. - Mặc định đóng băng ViT và spatial classifier. - Có
tùy chọn mở khóa Transformer block cuối, mặc định tắt. - Chia frame
thành chunk để hạn chế bộ nhớ GPU.

Không mặc định backbone này giải quyết mọi dạng Deepfake; cần đánh giá
trên dataset được chọn.

### 3.5. Lightweight Temporal Adapter --- mô-đun thời gian gọn nhẹ

-   **Conv1D --- One-dimensional Convolution (tích chập một chiều).**
-   **GRU --- Gated Recurrent Unit (đơn vị hồi quy có cổng).**
-   **BiGRU --- Bidirectional GRU (GRU hai chiều).**

Video được biểu diễn bằng chuỗi đặc trưng `[f1, f2, ..., fT]`, với T dự
kiến 8--16 frame.

Ý tưởng: 1. Conv1D nhiều kernel size học thay đổi cục bộ giữa frame. 2.
BiGRU học quan hệ chuỗi theo chiều tiến và chiều lùi. 3. Tổng hợp đặc
trưng chuỗi để tạo temporal embedding/logit. 4. Kết hợp với thông tin
không gian từ ViT.

Prototype hiện tại: - Hai Conv1D có kernel size 3 và 5. - Mỗi nhánh ánh
xạ 384 → 192 kênh, sau đó nối lại thành 384. - BatchNorm1D, GELU,
Dropout. - BiGRU hai tầng, hidden size 192 mỗi chiều. - Residual
connection giữa đầu ra BiGRU và đặc trưng ViT. - Có Temporal Attention
để tổng hợp frame.

**Lưu ý lấy mẫu:** Code hiện lấy frame trải đều trên video bằng
`np.linspace`, chưa phải cửa sổ 8--16 frame liên tiếp. Hai cách lấy mẫu
cần được so sánh.

### 3.6. Feature Alignment --- căn chỉnh đặc trưng (mở rộng sau E0--E2)

Trong huấn luyện, cùng video nguồn tạo ra video gốc và video suy giảm.
Cả hai đi qua cùng model dùng chung trọng số. Loss khuyến khích
embedding gần nhau nhưng vẫn phân loại đúng nhãn.

Prototype dùng cosine alignment: - Chuẩn hóa hai embedding. - Detach
embedding tham chiếu. - Tối ưu `1 - cosine_similarity`.

Đây là học nhất quán biểu diễn với nhánh tham chiếu được detach; không
phải Teacher--Student hai mạng độc lập và không phải contrastive
learning đầy đủ.

### 3.7. Attention / Fusion --- cơ chế chú ý / hợp nhất (mở rộng)

-   **Attention:** cơ chế chú ý, học trọng số để tổng hợp frame/đặc
    trưng.
-   **Fusion:** hợp nhất thông tin không gian và thời gian.

Prototype có Temporal Attention học trọng số từ đặc trưng sau BiGRU và
hệ số fusion học được để kết hợp spatial logit với temporal logit.

Tuy nhiên, attention hiện tại **không trực tiếp đo độ mờ, blocking
artifact hoặc chất lượng ảnh bằng một chỉ số độc lập**. Chưa nên gọi đây
là Quality-Guided Attention theo nghĩa có đo chất lượng đầu vào.

Theo góp ý giảng viên, ưu tiên SDAug + ViT + Temporal Adapter nhẹ.
Feature Alignment và Attention nâng cao chỉ làm khi đủ thời gian/tài
nguyên.

------------------------------------------------------------------------

## 4. Trạng thái prototype trong GitHub

> Trạng thái dưới đây được đối chiếu với các file trong
> `osn-robust-deepfake-vit` tại thời điểm cập nhật. Luôn kiểm tra commit
> mới nhất trước khi sửa.

  -----------------------------------------------------------------------
  File                                Vai trò
  ----------------------------------- -----------------------------------
  `model.py`                          `OSNRobustDeepfakeViT`, ViT
                                      backbone, Temporal Adapter,
                                      attention, fusion

  `dataset_osn.py`                    Dataset PyTorch, đọc video/frame,
                                      preprocessing, OSN simulator

  `train.py`                          Hàm huấn luyện và loss phân
                                      loại/căn chỉnh

  `evaluate_metrics.py`               AUC, EER, Accuracy, F1 và benchmark
                                      CRF

  `app_demo.py`                       Streamlit demo tải video, giả lập
                                      suy giảm và hiển thị kết quả

  `requirements.txt`                  Dependencies
  -----------------------------------------------------------------------

### 4.1. `dataset_osn.py`

Class chính: `OSNDegradationSimulator`, `DeepfakeVideoDataset`.

Cấu hình simulator hiện tại: - `crf_range=(23, 42)`. -
`scale_factors=(0.35, 0.5, 0.75, 1.0)`. - `p_apply=0.8`. - 25% xác suất
có thêm vòng nén thứ hai với CRF 28--40. - `libx264`, `yuv420p`, preset
`ultrafast`. - Luồng trong simulator hiện đặt rate 24 FPS.

Dataset: - Cấu trúc mong đợi: `root_dir/real/...` và
`root_dir/fake/...`. - Có thể đọc thư mục frame hoặc file video. - Mặc
định `num_frames=8`. - Trả về `deg_video`, `raw_video`, `label`. -
Preprocessing: resize cạnh ngắn về 440, center crop 384×384, chuẩn hóa
CLIP mean/std.

Giới hạn: 1. Frame lấy đều bằng `np.linspace`, không phải cửa sổ liên
tiếp. 2. Simulator mã hóa chuỗi frame đã lấy mẫu thành H.264 ở rate 24,
không xử lý toàn bộ video nguồn trước khi lấy frame. 3. Chưa giảm FPS
thực sự của video nguồn. 4. Đây là mô phỏng codec/resize tổng quát,
không phải pipeline chính xác của mạng xã hội. 5. Cần tách split theo
video nguồn trước khi sinh biến thể.

### 4.2. `model.py`

Các class: `QualityGuidedTemporalAdapter`, `OSNRobustDeepfakeViT`.

Cấu hình: - Model ID:
`buildborderless/CommunityForensics-DeepfakeDet-ViT`. - Embedding size:
384. - Conv1D kernel 3 và 5. - BiGRU hai tầng, hai chiều. - Temporal
Attention dạng MLP → Softmax theo thời gian. - `fusion_alpha` là tham số
học được, khởi tạo 0.5. - `spatial_chunk_size=8`. - Mặc định đóng băng
ViT và spatial classifier.

Công thức:

``` text
final_logit = spatial_video_logit + fusion_alpha * temporal_logit
```

`spatial_video_logit` được tổng hợp theo attention của các frame.

Tên class có chữ `QualityGuided`, nhưng attention hiện được học từ
neural features; chưa có chỉ số chất lượng ảnh riêng như blur
score/blockiness/NIQE.

### 4.3. `train.py`

Loss hiện tại:

``` text
L_cls = 0.7 * BCE(logit_degraded, label)
      + 0.3 * BCE(logit_raw, label)

L_align = mean(1 - cosine_similarity(
    normalize(embedding_degraded),
    normalize(embedding_raw_detached)
))

L_total = L_cls + lambda_align * L_align
```

Mặc định `lambda_align=0.5`.

Hai nhánh raw và degraded dùng cùng model/cùng trọng số. Embedding raw
được detach làm mốc tham chiếu.

Cấu hình train mặc định trong `train_pipeline`: - Epochs 15; batch size
2; gradient accumulation 4. - Số frame 8; learning rate `1e-4`. - AdamW,
weight decay `1e-2`. - CosineAnnealingLR. - AMP/GradScaler khi dùng
CUDA. - Validation hiện dùng CRF 38 và scale 0.5. - Checkpoint lưu
temporal adapter, fusion alpha, epoch, best AUC; backbone đóng băng được
nạp lại từ Hugging Face.

**Điểm cần kiểm tra:** file định nghĩa `train_pipeline()` nhưng cần
entrypoint/CLI gọi hàm. Không mặc định `python train.py` tự bắt đầu
train.

### 4.4. `evaluate_metrics.py`

Hiện có ROC-AUC, EER, Accuracy, F1; so sánh AUC spatial branch và mô
hình kết hợp.

Benchmark CRF: `[0, 23, 30, 35, 40, 45]`, hiện đặt scale 0.75.

Chưa đủ để đánh giá toàn bộ đề tài vì chưa benchmark có hệ thống độ phân
giải, FPS thực, tổ hợp biến đổi và điều kiện chưa thấy.

### 4.5. `app_demo.py`

-   Giao diện Streamlit.
-   Nhận `.mp4`, `.avi`, `.mov`, `.mkv`.
-   Có Haar Cascade face detection và fallback center crop.
-   Cho chọn 8/12/16 frame.
-   Có preset CRF/scale đặt tên theo một số nền tảng/chế độ chia sẻ.
-   Hiển thị xác suất, PSNR, cosine similarity, xác suất frame và
    attention.

Lưu ý: 1. Tên preset nền tảng chỉ là nhãn minh họa cho thông số tự chọn,
không chứng minh nền tảng thực tế luôn dùng thông số đó. 2. Nếu không
nạp checkpoint, Temporal Adapter có thể vẫn là trọng số khởi tạo ngẫu
nhiên. Không dùng kết quả đó làm kết quả khoa học. 3. Demo có face crop
bằng Haar Cascade, trong khi Dataset train hiện chưa thể hiện cùng quy
trình. Cần thống nhất preprocessing. 4. Demo so sánh raw/degraded; suy
luận thông thường chỉ cần một video đầu vào, không cần video gốc song
song.

### 4.6. Dependencies

`requirements.txt` có PyTorch, torchvision, Transformers, timm, av,
OpenCV, scikit-learn, tqdm, Pillow, NumPy. Code demo/evaluation còn
import `streamlit`, `plotly`, `scipy`; cần kiểm tra và bổ sung nếu môi
trường chưa có.

------------------------------------------------------------------------

## 5. Quy trình dữ liệu cần triển khai đúng

### 5.1. Tách dữ liệu trước khi tạo biến thể

1.  Xác định video nguồn và nhãn.
2.  Tách train/validation/test theo video nguồn; nếu khả thi, tách theo
    danh tính.
3.  Chỉ sau khi tách mới tạo biến thể suy giảm trong từng split.
4.  Mọi biến thể của cùng video nguồn phải nằm cùng split.

Ví dụ `video_001_original`, `video_001_crf35`, `video_001_480p` phải
cùng thuộc train hoặc cùng thuộc test, không chia chéo.

### 5.2. Thứ tự xử lý khuyến nghị

``` text
Video nguồn
  → tách split
  → biến đổi file-level (H.264/CRF, resize, FPS, multi-hop)
  → giải mã
  → face detection/crop nếu pipeline thống nhất có bước này
  → lấy frame/cửa sổ thời gian
  → preprocessing
  → model
```

Thứ tự này giúp codec/FPS tác động lên video như một luồng thời gian,
thay vì chỉ mã hóa lại một tập frame rời rạc.

### 5.3. Lấy mẫu frame

So sánh: - **Uniform sampling (lấy mẫu trải đều):** bao quát toàn
clip. - **Contiguous temporal window (cửa sổ thời gian liên tiếp):** lấy
8--16 frame liền nhau để quan sát thay đổi ngắn hạn.

Ghi rõ T, thời lượng cửa sổ, FPS thực, cách xử lý video ngắn và quy tắc
lấy frame. Không nhầm giảm FPS video với giảm số frame đầu vào mạng.

### 5.4. Manifest dữ liệu

Nên lưu các trường: `source_video_id`, `label`, `split`, `variant_id`,
`codec`, `crf`, `width`, `height`, `fps`, `transformations`,
`num_encoding_hops`, `random_seed`, `file_path`, `source_dataset`.

Manifest giúp tái lập thí nghiệm và kiểm tra rò rỉ dữ liệu.

------------------------------------------------------------------------

## 6. Thiết kế thí nghiệm E0--E4

  -----------------------------------------------------------------------
  Cấu hình                Thành phần              Mục đích
  ----------------------- ----------------------- -----------------------
  **E0**                  Backbone ViT gốc, không Baseline ảnh
                          augmentation suy giảm   

  **E1**                  E0 + SDAug/OSN          Đo đóng góp tăng cường
                          augmentation            dữ liệu

  **E2**                  E1 + Temporal Adapter   Đo đóng góp thông tin
                          (Conv1D + BiGRU)        thời gian

  **E3**                  E2 + Feature Alignment  Đo đóng góp căn chỉnh
                                                  biểu diễn

  **E4**                  E3 + Attention/Fusion   Đo đóng góp cơ chế tổng
                          được lựa chọn           hợp nâng cao
  -----------------------------------------------------------------------

**Ưu tiên theo góp ý giảng viên:** E0, E1, E2. E3 và E4 là mở rộng nếu
đủ thời gian/tài nguyên.

Prototype hiện đã tích hợp Temporal Attention và Fusion trong
adapter/model. Để E0--E4 là ablation hợp lệ, cần thêm config/flag bật
tắt từng thành phần. Không tuyên bố hai cấu hình khác nhau nếu code thực
tế giống nhau.

Nếu E4 được gọi là Quality-Guided Attention (chú ý có dẫn hướng bởi chất
lượng), phải có chỉ số chất lượng cụ thể. Nếu attention chỉ học từ
embedding, gọi là Temporal Attention.

### 6.1. Seen và unseen conditions

-   **Seen conditions (điều kiện đã thấy):** loại biến đổi và dải mức độ
    đã xuất hiện trong train.
-   **Unseen conditions (điều kiện chưa thấy):** mức độ nén/resize/FPS
    chưa xuất hiện; tổ hợp chưa xuất hiện; hoặc codec chưa xuất hiện nếu
    nhóm chủ động kiểm tra.

Phân biệt: 1. **Unseen severity:** đã biết loại biến đổi nhưng chưa thấy
mức độ cụ thể. 2. **Unseen combination:** đã thấy từng biến đổi riêng
nhưng chưa thấy tổ hợp đó. 3. **Unseen codec/domain:** chưa thấy codec
hoặc miền dữ liệu đó khi train.

Không gộp các trường hợp này thành một nhãn "unseen" chung nếu không mô
tả giao thức.

### 6.2. Ma trận kiểm thử ví dụ

Các mức sau chỉ minh họa, cần chốt bằng config: - Video gốc tham
chiếu. - H.264 ở nhiều CRF. - Nhiều độ phân giải: 1080p/720p/480p/360p
hoặc tỷ lệ resize. - FPS: FPS gốc, 24, 15, 10 FPS tùy video nguồn. - Tổ
hợp: nén + resize; nén + FPS; resize + FPS; nén + resize + FPS. - Chia
sẻ nhiều lần: mã hóa nhiều vòng.

Không lựa chọn mức test dựa trên kết quả test.

------------------------------------------------------------------------

## 7. Chỉ số đánh giá

Báo cáo ở **mức video**, không chỉ mức frame:

-   **AUC --- Area Under the Curve (diện tích dưới đường cong):** chỉ số
    chính, thường là ROC-AUC.
-   **ROC --- Receiver Operating Characteristic (đường cong đặc tính
    hoạt động):** quan hệ giữa tỷ lệ dương tính giả và dương tính thật.
-   **F1-score:** trung bình điều hòa giữa Precision và Recall.
-   **Precision (độ chính xác dự đoán dương):** trong các dự đoán FAKE,
    tỷ lệ thực sự FAKE.
-   **Recall (độ bao phủ/khả năng phát hiện đúng):** trong các video
    FAKE thật, tỷ lệ phát hiện đúng.
-   **Balanced Accuracy (độ chính xác cân bằng):** trung bình Recall của
    hai lớp.
-   **EER --- Equal Error Rate (tỷ lệ lỗi cân bằng).**
-   **Accuracy (độ chính xác tổng thể).**
-   Thời gian suy luận/video, GPU memory/VRAM (bộ nhớ GPU), số tham số
    tổng và số tham số cần huấn luyện.

Độ suy giảm:

``` text
Delta_AUC = AUC_reference - AUC_degraded
```

Delta AUC càng nhỏ thì mức suy giảm AUC càng ít. Báo cáo cả AUC tuyệt
đối và Delta AUC. Nếu đủ dữ liệu, dùng bootstrap theo video để ước lượng
khoảng tin cậy và chạy nhiều seed.

------------------------------------------------------------------------

## 8. Lộ trình triển khai

### Giai đoạn 0 --- Kiểm tra baseline

-   Ghi lại commit, môi trường và phiên bản thư viện.
-   Kiểm tra model ID/checkpoint, tensor shape, nhãn và preprocessing.
-   Chạy baseline ViT trên tập nhỏ.
-   Xác nhận metric ở mức video.

**Đầu ra:** baseline chạy được, log môi trường và config tái lập.

### Giai đoạn 1 --- Chuẩn hóa dữ liệu

-   Chốt dataset, split và manifest.
-   Tách theo video nguồn trước khi tạo biến thể.
-   Triển khai biến đổi file-level: H.264/CRF, resize, FPS, multi-hop.
-   Kiểm tra codec, FPS, width, height, duration và frame count sau biến
    đổi.

**Đầu ra:** pipeline kiểm thử suy giảm có kiểm soát.

### Giai đoạn 2 --- Benchmark mô hình gốc

-   Đánh giá E0 trên video gốc, từng phép biến đổi và tổ hợp.
-   So sánh uniform sampling và contiguous windows.
-   Phân tích lỗi REAL → FAKE và FAKE → REAL.

**Đầu ra:** bảng/biểu đồ suy giảm của baseline.

### Giai đoạn 3 --- SDAug và Temporal Adapter

-   Huấn luyện E1 với augmentation.
-   Huấn luyện E2 bổ sung Temporal Adapter.
-   Giữ cùng split, ngân sách frame, preprocessing và giao thức đánh
    giá.
-   So sánh E0/E1/E2 trên seen và unseen conditions.

**Đầu ra:** checkpoint, log và ablation cho thành phần cốt lõi.

### Giai đoạn 4 --- Mở rộng

-   E3: Feature Alignment.
-   E4: attention/fusion được chọn.
-   Nếu dùng quality-guided attention, bổ sung chỉ số chất lượng cụ thể.
-   Đánh giá lợi ích so với chi phí tính toán.

**Đầu ra:** ablation mở rộng hoặc kết luận có cơ sở nếu thành phần không
hiệu quả.

### Giai đoạn 5 --- Đánh giá cuối và demo

-   Khóa test set, không dùng test để chọn hyperparameter.
-   Chạy đánh giá đầy đủ; lưu seed, config, checkpoint, thời gian và
    phần cứng.
-   Phân tích giới hạn/trường hợp thất bại.
-   Hoàn thiện báo cáo, mã nguồn, manifest và demo.

------------------------------------------------------------------------

## 9. Các vấn đề kỹ thuật cần ưu tiên xử lý

1.  **FPS:** giảm FPS trên video nguồn rồi mã hóa lại; không thay bằng
    việc chỉ lấy ít frame hơn.
2.  **Cửa sổ liên tiếp:** bổ sung chế độ lấy 8--16 frame liên tiếp và so
    sánh với `np.linspace`.
3.  **Biến đổi trước lấy frame:** cân nhắc xử lý video nguồn ở cấp file
    để mô phỏng codec/GOP/FPS sát hơn.
4.  **Face crop:** demo dùng Haar Cascade nhưng dataset train chưa thể
    hiện cùng pipeline; cần thống nhất.
5.  **Ablation:** thêm flag/config để tách Temporal Adapter, attention,
    fusion và alignment.
6.  **Checkpoint:** demo không có checkpoint có thể dùng Temporal
    Adapter ngẫu nhiên; cần cảnh báo rõ.
7.  **Validation/test:** validation hiện có một cấu hình CRF38/scale0.5;
    cần giao thức validation phù hợp và test độc lập.
8.  **Benchmark:** bổ sung FPS, độ phân giải và tổ hợp biến đổi.
9.  **Dependencies:** kiểm tra `streamlit`, `plotly`, `scipy`.
10. **Cấu hình:** dùng YAML/JSON/argparse thay vì hardcode tham số.
11. **Tài nguyên:** giữ batch nhỏ, gradient accumulation, AMP và chunked
    ViT; không chuyển sang kiến trúc video nặng khi chưa có bằng chứng
    cần thiết.
12. **Tên nền tảng:** không trình bày preset mô phỏng như thông số chính
    thức của nền tảng.

------------------------------------------------------------------------

## 10. Quy tắc vibe coding cho AI

Khi được giao một chức năng: 1. Nêu mục tiêu kỹ thuật và file dự kiến
sửa. 2. Đọc code hiện tại, xác định input/output contract. 3. Chỉ ra tác
động tới dataset/model/train/evaluation/demo. 4. Đề xuất thay đổi nhỏ
nhất. 5. Triển khai với config rõ ràng. 6. Thêm test kiểm tra shape,
nhãn, số frame, metadata và tính tái lập. 7. Chạy kiểm tra nếu môi
trường cho phép. 8. Báo cáo file sửa, cách chạy, kết quả test và giới
hạn còn lại.

### Quy tắc kỹ thuật

-   Video batch: `(B, T, C, H, W)`.
-   Frame features: `(B, T, D)`.
-   Logit video: `(B, 1)` hoặc dạng thống nhất trong code.
-   Nhãn: `0 = REAL`, `1 = FAKE`.
-   Raw/degraded pair phải cùng video nguồn, nhãn và mốc thời gian khi
    dùng alignment.
-   Không tạo cặp alignment từ hai video khác nhau.
-   Không để bản gốc và bản suy giảm của cùng video ở split khác nhau.
-   Không dùng test để chọn CRF, FPS, threshold hoặc hyperparameter.
-   Không thay preprocessing của backbone nếu chưa kiểm tra model
    card/checkpoint.
-   Phép biến đổi ngẫu nhiên phải có seed hoặc lưu thông số vào
    manifest.
-   Kiểm tra FPS, width, height, duration, frame count và codec đầu ra.
-   Không âm thầm thay video lỗi bằng frame đen/nhãn mặc định mà không
    log.
-   Không tải/xử lý toàn bộ dataset trong mỗi lần test nhỏ.

### Không tự ý làm

-   Không thêm audio branch.
-   Không thay backbone ViT nếu chưa có yêu cầu và so sánh.
-   Không tự chuyển sang 3D-CNN/Video Transformer lớn.
-   Không gọi cosine alignment hiện tại là contrastive learning đầy đủ.
-   Không gọi mô hình hai nhánh dùng chung trọng số là Teacher--Student
    hai mạng độc lập.
-   Không gọi attention hiện tại là quality-aware nếu chưa có quality
    metric.
-   Không tuyên bố mô hình mới tốt hơn khi chưa có kết quả thực nghiệm.

------------------------------------------------------------------------

## 11. Từ điển thuật ngữ và chữ viết tắt

  -----------------------------------------------------------------------
  Viết tắt/thuật ngữ      Nghĩa tiếng Anh         Nghĩa tiếng Việt
  ----------------------- ----------------------- -----------------------
  Deepfake                Deepfake                Nội dung giả mạo được
                                                  tạo/chỉnh sửa bằng AI

  OSN                     Online Social Network   Mạng xã hội trực tuyến

  SDAug                   Stochastic              Tăng cường dữ liệu dựa
                          Degradation-based       trên suy giảm chất
                          Augmentation            lượng ngẫu nhiên

  H.264 / H.265           Video Codec             Chuẩn mã hóa/nén video

  CRF                     Constant Rate Factor    Hệ số chất lượng không
                                                  đổi của bộ mã hóa

  FPS                     Frames Per Second       Số khung hình mỗi giây

  ViT                     Vision Transformer      Mạng biến đổi thị giác

  CNN                     Convolutional Neural    Mạng nơ-ron tích chập
                          Network                 

  SBI                     Self-Blended Images     Ảnh tự pha trộn

  DCT                     Discrete Cosine         Biến đổi cosine rời rạc
                          Transform               

  FFT                     Fast Fourier Transform  Biến đổi Fourier nhanh

  DWT                     Discrete Wavelet        Biến đổi wavelet rời
                          Transform               rạc

  SRM                     Spatial Rich Model      Mô hình đặc trưng phần
                                                  dư không gian

  rPPG                    Remote                  Quang thể tích ký từ xa
                          Photoplethysmography    

  CSTD                    Contrastive             Chưng cất tri thức
                          Spatiotemporal          không gian--thời gian
                          Distillation            có đối chiếu

  UMCL                    Unimodal-generated      Học đối chiếu đa phương
                          Multimodal Contrastive  thức tạo từ biểu diễn
                          Learning                đơn phương thức

  ASA                     Affinity-driven         Căn chỉnh ngữ nghĩa dựa
                          Semantic Alignment      trên độ tương đồng

  Conv1D                  One-dimensional         Tích chập một chiều
                          Convolution             

  GRU                     Gated Recurrent Unit    Đơn vị hồi quy có cổng

  BiGRU                   Bidirectional GRU       GRU hai chiều

  CLS token               Classification Token    Token đại diện phục vụ
                                                  phân loại

  Attention               Attention Mechanism     Cơ chế chú ý

  Fusion                  Feature/Logit Fusion    Hợp nhất đặc trưng/điểm
                                                  dự đoán

  Feature Alignment       Feature Alignment       Căn chỉnh đặc trưng

  BCE                     Binary Cross-Entropy    Hàm mất mát entropy
                                                  chéo nhị phân

  MSE                     Mean Squared Error      Sai số bình phương
                                                  trung bình

  AUC                     Area Under the Curve    Diện tích dưới đường
                                                  cong

  ROC                     Receiver Operating      Đường cong đặc tính
                          Characteristic          hoạt động

  EER                     Equal Error Rate        Tỷ lệ lỗi cân bằng

  F1-score                F1 Score                Trung bình điều hòa
                                                  Precision và Recall

  Precision               Precision               Độ chính xác dự đoán
                                                  dương

  Recall                  Recall                  Độ bao phủ/khả năng
                                                  phát hiện đúng

  GPU                     Graphics Processing     Bộ xử lý đồ họa
                          Unit                    

  VRAM                    Video Random Access     Bộ nhớ GPU
                          Memory                  

  FLOPs                   Floating Point          Số phép toán dấu phẩy
                          Operations              động

  AMP                     Automatic Mixed         Tính toán hỗn hợp độ
                          Precision               chính xác tự động

  PSNR                    Peak Signal-to-Noise    Tỷ số tín hiệu cực đại
                          Ratio                   trên nhiễu

  SSIM                    Structural Similarity   Chỉ số tương đồng cấu
                          Index Measure           trúc

  RQ                      Research Question       Câu hỏi nghiên cứu

  E0--E4                  Experiment              Các cấu hình thí nghiệm
                          Configurations          đối chứng

  AdamW                   Adam with Decoupled     Bộ tối ưu Adam với
                          Weight Decay            weight decay tách rời
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 12. Tài liệu và liên kết

### 12.1. Repository và mã nguồn

-   Repository: https://github.com/ledoanquocan-art/NCKH_26-27
-   Prototype:
    https://github.com/ledoanquocan-art/NCKH_26-27/tree/main/osn-robust-deepfake-vit
-   `model.py`:
    https://raw.githubusercontent.com/ledoanquocan-art/NCKH_26-27/main/osn-robust-deepfake-vit/model.py
-   `dataset_osn.py`:
    https://raw.githubusercontent.com/ledoanquocan-art/NCKH_26-27/main/osn-robust-deepfake-vit/dataset_osn.py
-   `train.py`:
    https://raw.githubusercontent.com/ledoanquocan-art/NCKH_26-27/main/osn-robust-deepfake-vit/train.py
-   `evaluate_metrics.py`:
    https://raw.githubusercontent.com/ledoanquocan-art/NCKH_26-27/main/osn-robust-deepfake-vit/evaluate_metrics.py
-   `app_demo.py`:
    https://raw.githubusercontent.com/ledoanquocan-art/NCKH_26-27/main/osn-robust-deepfake-vit/app_demo.py
-   `requirements.txt`:
    https://raw.githubusercontent.com/ledoanquocan-art/NCKH_26-27/main/osn-robust-deepfake-vit/requirements.txt
-   Community Forensics ViT:
    https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT

### 12.2. Các công trình trong đề cương nhóm

> Danh sách theo tài liệu tổng hợp/đề cương hiện có. Trước khi nộp báo
> cáo chính thức, cần đối chiếu lại metadata, tên tác giả, số trang và
> DOI trên trang nhà xuất bản.

1.  Y. Lu and T. Ebrahimi, "Assessment framework for deepfake detection
    in real-world situations," *Journal on Image and Video
    Processing*, 2024. DOI: https://doi.org/10.1186/s13640-024-00621-8
2.  Y. Wang, Q. Sun, D. Rong, and R. Geng, "Multi-domain awareness for
    compressed deepfake videos detection over social networks guided by
    common mechanisms between artifacts," *Computer Vision and Image
    Understanding*, vol. 247, art. 104072, 2024. DOI:
    https://doi.org/10.1016/j.cviu.2024.104072
3.  Y. Zhu et al., "High-compressed deepfake video detection with
    contrastive spatiotemporal distillation," *Neurocomputing*,
    vol. 565, art. 126872, 2024. DOI:
    https://doi.org/10.1016/j.neucom.2023.126872
4.  C.-Y. Lai et al., "UMCL: Unimodal-generated Multimodal Contrastive
    Learning for Cross-compression-rate Deepfake Detection,"
    *International Journal of Computer Vision*, vol. 134, art. 40, 2026.
    DOI: https://doi.org/10.1007/s11263-025-02606-0
5.  J. Park and A. Owens, "Community Forensics: Using Thousands of
    Generators to Train Fake Image Detectors," *Proceedings of
    CVPR*, 2025.
    https://openaccess.thecvf.com/content/CVPR2025/html/Park_Community_Forensics_Using_Thousands_of_Generators_to_Train_Fake_Image_CVPR_2025_paper.html
6.  G. Perelli et al., "Robust deepfake detection in compressed videos
    with scalable network strategies," *Expert Systems with
    Applications*, vol. 317, art. 131761, 2026. DOI:
    https://doi.org/10.1016/j.eswa.2026.131761
7.  Z. Wang et al., "AltFreezing for More General Video Face Forgery
    Detection," *Proceedings of CVPR*, 2023.
    https://arxiv.org/abs/2307.08317
8.  K. Shiohara and T. Yamasaki, "Detecting Deepfakes with Self-Blended
    Images," *Proceedings of CVPR*, 2022.
    https://arxiv.org/abs/2204.08376
9.  A. Rössler et al., "FaceForensics++: Learning to Detect Manipulated
    Facial Images," *Proceedings of ICCV*, 2019.
10. Z. Yan et al., "DeepfakeBench: A Comprehensive Benchmark of Deepfake
    Detection," 2023. https://arxiv.org/abs/2307.01426
11. A. Serackis et al., "Frame Selection Strategies for Video Deepfake
    Detection: Benchmarking Accuracy and Runtime Trade-Offs," *Applied
    Sciences*, vol. 16, no. 11, art. 5364, 2026. DOI:
    https://doi.org/10.3390/app16115364

------------------------------------------------------------------------

## 13. Tóm tắt định hướng cho AI

Dự án nghiên cứu độ bền vững của nhận diện Deepfake video khi video bị
nén, giảm độ phân giải, giảm FPS hoặc chịu nhiều biến đổi cùng lúc trong
quá trình chia sẻ trực tuyến.

**Ưu tiên triển khai:** 1. SDAug/OSN degradation augmentation: tạo video
suy giảm chất lượng ngẫu nhiên khi huấn luyện. 2. Community Forensics
ViT: backbone hình ảnh tiền huấn luyện, ưu tiên đóng băng để trích xuất
đặc trưng không gian. 3. Lightweight Temporal Adapter: Conv1D + BiGRU
trên chuỗi 8--16 frame để học đặc trưng thời gian.

**Mở rộng khi đủ nguồn lực:** 4. Feature Alignment: căn chỉnh embedding
của video gốc và video suy giảm. 5. Attention/Fusion: tổng hợp thông tin
không gian--thời gian; attention có hướng dẫn bởi chất lượng chỉ làm nếu
có phép đo chất lượng cụ thể.

Thí nghiệm E0--E4 phải tách được đóng góp của từng thành phần. E0--E2 là
ưu tiên; E3--E4 là mở rộng. Đánh giá trên điều kiện đã thấy và chưa thấy
khi huấn luyện, dùng AUC/F1/Balanced Accuracy/Delta AUC cùng chi phí suy
luận.

**Câu hỏi trung tâm mà mọi thay đổi code phải phục vụ:**

> Việc kết hợp tăng cường dữ liệu suy giảm chất lượng với backbone hình
> ảnh tiền huấn luyện và mô-đun thời gian gọn nhẹ có giúp mô hình duy
> trì khả năng nhận diện Deepfake tốt hơn khi video gặp các biến đổi
> chất lượng, đặc biệt là những điều kiện chưa xuất hiện trong quá trình
> huấn luyện, hay không?
