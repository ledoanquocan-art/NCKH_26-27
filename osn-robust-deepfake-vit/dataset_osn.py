# File: dataset_osn.py
import io
import os
import random
import glob
import av
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class OSNDegradationSimulator:
    """
    Bộ giả lập suy giảm chất lượng video khi chia sẻ qua mạng xã hội (OSN Pipeline):
    1. Hạ độ phân giải ngẫu nhiên (Downscaling: 720p, 480p, 360p, 240p)
    2. Mã hóa luồng video H.264 (libx264) với hệ số nén CRF (23 -> 42) và lấy mẫu màu YUV420p
    3. Tùy chọn nén đa tầng (Multi-hop sharing: tải lên - tải xuống nhiều lần)
    """
    def __init__(self, crf_range=(23, 42), scale_factors=(0.35, 0.5, 0.75, 1.0), p_apply=0.8):
        self.crf_range = crf_range
        self.scale_factors = scale_factors
        self.p_apply = p_apply

    def encode_decode_h264_in_memory(self, frames_rgb: list, crf: int, scale: float) -> list:
        if len(frames_rgb) == 0:
            return frames_rgb

        orig_h, orig_w = frames_rgb[0].shape[:2]
        # Đảm bảo chiều rộng/cao chia hết cho 2 theo yêu cầu của chuẩn YUV420p H.264
        target_w = max(64, (int(orig_w * scale) // 2) * 2)
        target_h = max(64, (int(orig_h * scale) // 2) * 2)

        buffer = io.BytesIO()
        container = av.open(buffer, mode="w", format="mp4")
        stream = container.add_stream("libx264", rate=24)
        stream.width = target_w
        stream.height = target_h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(crf), "preset": "ultrafast"}

        for img in frames_rgb:
            if scale != 1.0:
                img_resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
            else:
                img_resized = img
            video_frame = av.VideoFrame.from_ndarray(img_resized, format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)

        # Flush bộ đệm encoder
        for packet in stream.encode():
            container.mux(packet)
        container.close()

        # Giải mã ngược lại từ bộ nhớ RAM và khôi phục về kích thước ban đầu
        buffer.seek(0)
        in_container = av.open(buffer, mode="r", format="mp4")
        degraded_frames = []
        for frame in in_container.decode(video=0):
            img_dec = frame.to_ndarray(format="rgb24")
            if (img_dec.shape[1] != orig_w) or (img_dec.shape[0] != orig_h):
                img_dec = cv2.resize(img_dec, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            degraded_frames.append(img_dec)
        in_container.close()

        # Phòng trường hợp thiếu hụt frame do bộ đệm codec
        while len(degraded_frames) < len(frames_rgb):
            degraded_frames.append(degraded_frames[-1])

        return degraded_frames[:len(frames_rgb)]

    def __call__(self, frames_rgb: list, fixed_crf: int = None, fixed_scale: float = None) -> list:
        # Nếu dùng trong lúc kiểm thử theo mức CRF cố định
        if fixed_crf is not None:
            scale = fixed_scale if fixed_scale is not None else 1.0
            return self.encode_decode_h264_in_memory(frames_rgb, crf=fixed_crf, scale=scale)

        # Trong lúc huấn luyện: áp dụng ngẫu nhiên theo xác suất p_apply
        if random.random() > self.p_apply:
            return frames_rgb

        crf = random.randint(self.crf_range[0], self.crf_range[1])
        scale = random.choice(self.scale_factors)
        degraded = self.encode_decode_h264_in_memory(frames_rgb, crf=crf, scale=scale)

        # 25% xác suất giả lập chia sẻ qua 2 nền tảng liên tiếp (Multi-hop OSN)
        if random.random() < 0.25:
            crf_hop2 = random.randint(28, 40)
            degraded = self.encode_decode_h264_in_memory(degraded, crf=crf_hop2, scale=1.0)

        return degraded


class DeepfakeVideoDataset(Dataset):
    """
    Dataset nạp chuỗi khung hình khuôn mặt cho huấn luyện và đánh giá.
    Cấu trúc thư mục kỳ vọng:
        root_dir/
            real/
                video_001/ (chứa frame_00.png, frame_01.png, ... hoặc file .mp4)
            fake/
                video_002/
    """
    def __init__(
        self,
        root_dir: str,
        num_frames: int = 8,
        is_train: bool = True,
        apply_osn_sim: bool = True,
        eval_crf: int = None,
        eval_scale: float = None
    ):
        self.num_frames = num_frames
        self.is_train = is_train
        self.apply_osn_sim = apply_osn_sim
        self.eval_crf = eval_crf
        self.eval_scale = eval_scale
        self.osn_simulator = OSNDegradationSimulator()

        # Chuẩn tiền xử lý chính xác của buildborderless/CommunityForensics-DeepfakeDet-ViT:
        # Resize cạnh ngắn về 440 -> CenterCrop 384x384 -> Chuẩn hóa CLIP mean/std
        self.preprocess = transforms.Compose([
            transforms.Resize(440, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(384),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            )
        ])

        self.samples = []
        for label_name, label_idx in [("real", 0.0), ("fake", 1.0)]:
            class_dir = os.path.join(root_dir, label_name)
            if not os.path.exists(class_dir):
                continue
            for item in sorted(os.listdir(class_dir)):
                item_path = os.path.join(class_dir, item)
                self.samples.append((item_path, label_idx))

    def _load_frames_from_path(self, path: str) -> list:
        frames = []
        if os.path.isdir(path):
            img_Paths = sorted(glob.glob(os.path.join(path, "*.*")))
            if len(img_Paths) == 0:
                raise ValueError(f"Thư mục rỗng: {path}")
            indices = np.linspace(0, len(img_Paths) - 1, self.num_frames, dtype=int)
            for idx in indices:
                bgr = cv2.imread(img_Paths[idx])
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        else:
            # Nếu đường dẫn là file video (.mp4, .avi)
            cap = cv2.VideoCapture(path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            indices = set(np.linspace(0, max(0, total - 1), self.num_frames, dtype=int))
            cur = 0
            while cap.isOpened():
                ret, bgr = cap.read()
                if not ret:
                    break
                if cur in indices:
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                cur += 1
            cap.release()
            while len(frames) < self.num_frames:
                frames.append(frames[-1] if frames else np.zeros((384, 384, 3), dtype=np.uint8))

        return frames[:self.num_frames]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        raw_frames = self._load_frames_from_path(path)

        # Tạo bản sao suy giảm chất lượng qua OSN Simulator
        if self.eval_crf is not None:
            deg_frames = self.osn_simulator(raw_frames, fixed_crf=self.eval_crf, fixed_scale=self.eval_scale)
        elif self.is_train and self.apply_osn_sim:
            deg_frames = self.osn_simulator(raw_frames)
        else:
            deg_frames = raw_frames

        # Chuyển chuỗi khung hình thành Tensor (T, 3, 384, 384)
        deg_tensors = torch.stack([self.preprocess(Image.fromarray(f)) for f in deg_frames])
        raw_tensors = torch.stack([self.preprocess(Image.fromarray(f)) for f in raw_frames])

        return {
            "deg_video": deg_tensors,  # Video đã qua nén mạng xã hội
            "raw_video": raw_tensors,  # Video gốc (dùng để căn chỉnh đặc trưng tự chưng cất nhẹ)
            "label": torch.tensor([label], dtype=torch.float32)
        }