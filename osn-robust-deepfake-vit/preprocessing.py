"""Unified face cropping, frame sampling, and CLIP-ViT preprocessing utilities."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
VIT_INPUT_SIZE = 384
VIT_RESIZE_SHORT_EDGE = 440

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VALID_SAMPLING_MODES = ("uniform", "contiguous")

_FACE_CASCADE_CACHE: Any | None = None
_FACE_CASCADE_CHECKED = False


def get_face_cascade() -> Any | None:
    """
    Return a cached Haar Cascade frontal face detector if available in the installed OpenCV build.
    Returns None (with a one-time warning) on OpenCV builds without CascadeClassifier (e.g., 5.x).
    """
    global _FACE_CASCADE_CACHE, _FACE_CASCADE_CHECKED
    if _FACE_CASCADE_CHECKED:
        return _FACE_CASCADE_CACHE

    _FACE_CASCADE_CHECKED = True
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        logger.warning(
            "OpenCV %s does not expose CascadeClassifier; face crop will fall back to centered square crop "
            "(install opencv-python<5 or supply a custom detector for face bounding-box detection).",
            cv2.__version__,
        )
        return None

    cascades_dir = getattr(cv2.data, "haarcascades", "")
    cascade_path = os.path.join(cascades_dir, "haarcascade_frontalface_default.xml") if cascades_dir else ""
    if not cascade_path or not os.path.isfile(cascade_path):
        logger.warning(
            "Haar Cascade XML not found at %r; falling back to centered square crop.",
            cascade_path,
        )
        return None

    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        logger.warning("Failed to load Haar Cascade XML from %r; falling back to centered square crop.", cascade_path)
        return None

    _FACE_CASCADE_CACHE = cascade
    return _FACE_CASCADE_CACHE


def build_preprocess_transform(
    auto_crop_face: bool = True,
    input_size: int = VIT_INPUT_SIZE,
    resize_short_edge: int = VIT_RESIZE_SHORT_EDGE,
) -> transforms.Compose:
    """
    Build single-resize preprocessing pipeline aligned with CommunityForensics-ViT.

    - When auto_crop_face=True, frames are already square-cropped with face margin
      at native resolution, so we resize directly to (384, 384) once to avoid
      double-resize clipping off the face boundary.
    - When auto_crop_face=False, frames come uncropped (or pre-aligned from dataset),
      so we apply the exact backbone Resize(440) -> CenterCrop(384) once.
    """
    if auto_crop_face:
        resize_ops = [
            transforms.Resize(
                (input_size, input_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
        ]
    else:
        resize_ops = [
            transforms.Resize(
                resize_short_edge,
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.CenterCrop(input_size),
        ]

    return transforms.Compose(
        [
            *resize_ops,
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ]
    )


def frames_to_tensor(
    frames_rgb: list[np.ndarray],
    auto_crop_face: bool = True,
    transform: transforms.Compose | None = None,
) -> torch.Tensor:
    """Convert a list of T RGB uint8 frames into a tensor of shape (T, 3, 384, 384)."""
    if not frames_rgb:
        raise ValueError("Cannot convert empty frame list to tensor.")
    tf = transform if transform is not None else build_preprocess_transform(auto_crop_face=auto_crop_face)
    return torch.stack([tf(Image.fromarray(frame)) for frame in frames_rgb])


def compute_square_crop_box(
    width: int,
    height: int,
    bbox: tuple[int, int, int, int] | None,
    margin: float = 0.35,
) -> tuple[int, int, int, int]:
    """
    Compute a strictly square (x1, y1, x2, y2) crop box inside [0, width] x [0, height].
    Shifts the box inward at image boundaries instead of truncating width/height.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid frame dimensions: width={width}, height={height}")

    max_square = min(width, height)
    if bbox is not None:
        x, y, fw, fh = bbox
        cx = int(x) + int(fw) // 2
        cy = int(y) + int(fh) // 2
        raw_side = int(round(max(int(fw), int(fh)) * (1.0 + float(margin))))
        side = max(1, min(max_square, raw_side))
        x1 = max(0, min(cx - side // 2, width - side))
        y1 = max(0, min(cy - side // 2, height - side))
    else:
        side = max_square
        x1 = (width - side) // 2
        y1 = (height - side) // 2

    return x1, y1, x1 + side, y1 + side


def detect_largest_face_bbox(
    frame_rgb: np.ndarray,
    face_cascade: Any | None = None,
    min_size: tuple[int, int] = (48, 48),
) -> tuple[int, int, int, int] | None:
    """Detect faces in an RGB frame and return the largest (x, y, w, h) bbox or None."""
    detector = face_cascade if face_cascade is not None else get_face_cascade()
    if detector is None:
        return None

    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    effective_min = (min(min_size[0], max(16, w // 8)), min(min_size[1], max(16, h // 8)))
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=effective_min,
    )
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda box: int(box[2]) * int(box[3]))
    return int(x), int(y), int(fw), int(fh)


def crop_face_or_center(
    frame_rgb: np.ndarray,
    face_cascade: Any | None = None,
    margin: float = 0.35,
) -> np.ndarray:
    """
    Crop the largest detected face (expanded by margin) or fallback center square
    at native resolution without resizing.
    """
    h, w = frame_rgb.shape[:2]
    bbox = detect_largest_face_bbox(frame_rgb, face_cascade=face_cascade)
    x1, y1, x2, y2 = compute_square_crop_box(w, h, bbox, margin=margin)
    return frame_rgb[y1:y2, x1:x2].copy()


def crop_face_sequence(
    frames_rgb: list[np.ndarray],
    margin: float = 0.35,
    detect_every_n: int = 1,
    face_cascade: Any | None = None,
) -> list[np.ndarray]:
    """
    Apply consistent native-resolution square face/center cropping across T frames.
    Setting detect_every_n > 1 reuses detected bounding boxes across short sub-windows.
    """
    if not frames_rgb:
        raise ValueError("Cannot crop empty frame sequence.")

    detector = face_cascade if face_cascade is not None else get_face_cascade()
    step = max(1, int(detect_every_n))

    if step == 1:
        return [crop_face_or_center(frame, face_cascade=detector, margin=margin) for frame in frames_rgb]

    cropped: list[np.ndarray] = []
    cached_box: tuple[int, int, int, int] | None = None
    cached_shape: tuple[int, int] | None = None

    for idx, frame in enumerate(frames_rgb):
        h, w = frame.shape[:2]
        if idx % step == 0 or cached_box is None or cached_shape != (h, w):
            bbox = detect_largest_face_bbox(frame, face_cascade=detector)
            # If the anchor frame misses a face on a multi-frame window, check the middle frame once
            if bbox is None and idx == 0 and len(frames_rgb) > 1:
                mid_frame = frames_rgb[len(frames_rgb) // 2]
                if mid_frame.shape[:2] == (h, w):
                    bbox = detect_largest_face_bbox(mid_frame, face_cascade=detector)
            cached_box = compute_square_crop_box(w, h, bbox, margin=margin)
            cached_shape = (h, w)
        x1, y1, x2, y2 = cached_box
        cropped.append(frame[y1:y2, x1:x2].copy())

    return cropped


def compute_sample_indices(
    total_frames: int,
    num_frames: int,
    sampling_mode: str = "contiguous",
    rng: random.Random | np.random.Generator | None = None,
    random_window: bool = False,
) -> np.ndarray:
    """
    Compute T frame indices in [0, total_frames - 1].

    - `uniform`: evenly spaced across the full clip via np.linspace.
    - `contiguous`: T consecutive frames (random start when random_window=True,
      centered window otherwise; clamps tail when total_frames < num_frames).
    """
    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}")
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if sampling_mode not in VALID_SAMPLING_MODES:
        raise ValueError(f"sampling_mode must be one of {VALID_SAMPLING_MODES}, got {sampling_mode!r}")

    if sampling_mode == "uniform":
        return np.linspace(0, total_frames - 1, num_frames, dtype=int)

    if total_frames >= num_frames:
        max_start = total_frames - num_frames
        if random_window and max_start > 0:
            if isinstance(rng, np.random.Generator):
                start = int(rng.integers(0, max_start + 1))
            elif rng is not None:
                start = int(rng.randint(0, max_start))
            else:
                start = random.randint(0, max_start)
        else:
            start = max_start // 2
        return np.arange(start, start + num_frames, dtype=int)

    # Short video fallback: preserve 1-frame step for available frames and clamp tail
    return np.minimum(np.arange(num_frames, dtype=int), total_frames - 1)


def probe_video_metadata(video_path: str | Path) -> dict[str, Any]:
    """Inspect container/stream properties using PyAV without decoding all frames."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    with av.open(str(path), mode="r") as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in: {path}")
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        if fps <= 0.0 and stream.base_rate:
            fps = float(stream.base_rate)

        frame_count = int(stream.frames) if stream.frames else 0
        duration = 0.0
        if container.duration is not None:
            duration = float(container.duration) / float(av.time_base)
        elif stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)

        if frame_count <= 0 and fps > 0.0 and duration > 0.0:
            frame_count = int(round(fps * duration))

        return {
            "codec": stream.codec_context.name,
            "width": int(stream.codec_context.width),
            "height": int(stream.codec_context.height),
            "fps": fps,
            "duration": duration,
            "frame_count": frame_count,
        }


def _decode_indices_from_capture(cap: cv2.VideoCapture, target_indices: np.ndarray, video_path: Path) -> dict[int, np.ndarray]:
    """Decode only requested frame indices using grab()/retrieve(), stopping at max(target_indices)."""
    target_set = set(int(i) for i in target_indices)
    max_idx = max(target_set)
    extracted: dict[int, np.ndarray] = {}
    cur_idx = 0

    while cur_idx <= max_idx:
        grabbed = cap.grab()
        if not grabbed:
            break
        if cur_idx in target_set:
            ret, bgr = cap.retrieve()
            if not ret or bgr is None:
                raise RuntimeError(f"Failed to retrieve frame {cur_idx} from video: {video_path}")
            extracted[cur_idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cur_idx += 1

    return extracted


def read_frames_from_video(
    video_path: str | Path,
    num_frames: int = 8,
    sampling_mode: str = "contiguous",
    rng: random.Random | np.random.Generator | None = None,
    random_window: bool = False,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """
    Read T RGB frames from a video file according to sampling_mode.
    Raises explicit errors on unreadable or truncated videos (never pads with black frames).
    """
    path = Path(video_path)
    meta = probe_video_metadata(path)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {path}")

    try:
        cap_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_frames = cap_total if cap_total > 0 else int(meta["frame_count"])
        if total_frames <= 0:
            # Fallback exact count when container headers omit frame count
            count = 0
            while cap.grab():
                count += 1
            total_frames = count
            cap.release()
            cap = cv2.VideoCapture(str(path))

        if total_frames <= 0:
            raise ValueError(f"Video contains zero readable frames: {path}")

        meta["frame_count"] = total_frames
        target_indices = compute_sample_indices(
            total_frames=total_frames,
            num_frames=num_frames,
            sampling_mode=sampling_mode,
            rng=rng,
            random_window=random_window,
        )

        extracted: dict[int, np.ndarray] = {}
        start_idx = int(target_indices[0])

        # Fast seek path only for contiguous windows far into long videos, with accuracy check
        if sampling_mode == "contiguous" and start_idx > 30 and len(set(target_indices)) == len(target_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
            landed_pos = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
            if abs(landed_pos - start_idx) <= 1:
                ok = True
                for idx in target_indices:
                    ret, bgr = cap.read()
                    if not ret or bgr is None:
                        ok = False
                        break
                    extracted[int(idx)] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if not ok:
                    extracted.clear()
                    cap.release()
                    cap = cv2.VideoCapture(str(path))
            else:
                cap.release()
                cap = cv2.VideoCapture(str(path))

        if not extracted:
            extracted = _decode_indices_from_capture(cap, target_indices, path)

        missing = [int(i) for i in target_indices if int(i) not in extracted]
        if missing:
            if not extracted:
                raise RuntimeError(f"Could not decode any target frames from video: {path}")
            # Handle minor container header frame-count over-reporting explicitly via last valid frame
            if all(m >= max(extracted.keys()) for m in missing):
                last_valid_idx = max(extracted.keys())
                logger.warning(
                    "Video %s header reported %d frames but ended at index %d; clamping tail indices %s.",
                    path,
                    total_frames,
                    last_valid_idx,
                    missing,
                )
                for m in missing:
                    extracted[m] = extracted[last_valid_idx]
            else:
                raise RuntimeError(f"Missing decoded frames {missing} in video: {path}")

        frames = [extracted[int(i)] for i in target_indices]
        meta["sampled_indices"] = [int(i) for i in target_indices]
        return frames, meta
    finally:
        cap.release()


def read_frames_from_image_dir(
    dir_path: str | Path,
    num_frames: int = 8,
    sampling_mode: str = "contiguous",
    rng: random.Random | np.random.Generator | None = None,
    random_window: bool = False,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Read T RGB frames from a directory of sorted frame images."""
    path = Path(dir_path)
    if not path.is_dir():
        raise NotADirectoryError(f"Expected frame directory: {path}")

    img_paths = sorted(
        p for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not img_paths:
        raise ValueError(f"No image files found in directory: {path}")

    target_indices = compute_sample_indices(
        total_frames=len(img_paths),
        num_frames=num_frames,
        sampling_mode=sampling_mode,
        rng=rng,
        random_window=random_window,
    )

    cache: dict[int, np.ndarray] = {}
    frames: list[np.ndarray] = []
    for idx in target_indices:
        int_idx = int(idx)
        if int_idx not in cache:
            img_file = img_paths[int_idx]
            bgr = cv2.imread(str(img_file))
            if bgr is None:
                raise RuntimeError(f"Failed to read image file: {img_file}")
            cache[int_idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(cache[int_idx])

    meta = {
        "codec": "image_sequence",
        "width": int(frames[0].shape[1]),
        "height": int(frames[0].shape[0]),
        "fps": 0.0,
        "duration": 0.0,
        "frame_count": len(img_paths),
        "sampled_indices": [int(i) for i in target_indices],
    }
    return frames, meta


def load_frames_from_source(
    source_path: str | Path,
    num_frames: int = 8,
    sampling_mode: str = "contiguous",
    auto_crop_face: bool = True,
    face_margin: float = 0.35,
    detect_every_n: int = 1,
    rng: random.Random | np.random.Generator | None = None,
    random_window: bool = False,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Load T RGB frames from either a video file or an image folder and optionally crop faces."""
    path = Path(source_path)
    if path.is_dir():
        frames, meta = read_frames_from_image_dir(
            path,
            num_frames=num_frames,
            sampling_mode=sampling_mode,
            rng=rng,
            random_window=random_window,
        )
    else:
        frames, meta = read_frames_from_video(
            path,
            num_frames=num_frames,
            sampling_mode=sampling_mode,
            rng=rng,
            random_window=random_window,
        )

    if auto_crop_face:
        frames = crop_face_sequence(frames, margin=face_margin, detect_every_n=detect_every_n)

    return frames, meta
