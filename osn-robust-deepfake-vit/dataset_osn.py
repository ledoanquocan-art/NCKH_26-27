"""OSN video degradation simulator (stream/file-level) and PyTorch Video Dataset."""

from __future__ import annotations

import csv
import io
import json
import math
import random
import shutil
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing import (
    IMAGE_EXTENSIONS,
    build_preprocess_transform,
    compute_sample_indices,
    crop_face_sequence,
    frames_to_tensor,
    probe_video_metadata,
    read_frames_from_image_dir,
)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _even_dim(val: float, minimum: int = 64) -> int:
    """Round pixel dimension to nearest valid even number >= minimum for YUV420p."""
    return max(minimum, (int(round(val)) // 2) * 2)


def _to_av_rate(fps: float) -> Fraction:
    """Convert numeric FPS to an exact Fraction supported by PyAV video streams."""
    if abs(fps - round(fps)) < 1e-3:
        return Fraction(int(round(fps)), 1)
    return Fraction(fps).limit_denominator(1001)


def _is_identity_degradation(
    crf: int | None,
    scale: float,
    target_fps: float | None,
    num_hops: int,
) -> bool:
    """Return True when configuration represents an untouched reference video."""
    if num_hops <= 0:
        return True
    no_crf = crf is None or int(crf) == 0
    no_scale = abs(float(scale) - 1.0) < 1e-6
    no_fps = target_fps is None or float(target_fps) <= 0.0
    return no_crf and no_scale and no_fps


class OSNDegradationSimulator:
    """
    Controlled technical simulator for quality degradations common in online sharing:
    1. Spatial downscaling (even dimensions for YUV420p).
    2. Real frame-rate (FPS) reduction via timestamp resampling before re-encoding.
    3. H.264 (libx264, yuv420p) compression at controlled CRF.
    4. Optional multi-hop re-encoding.
    """

    def __init__(
        self,
        crf_range: tuple[int, int] = (23, 38),
        scale_factors: tuple[float, ...] = (0.5, 0.75, 1.0),
        fps_choices: tuple[float | None, ...] = (24, 15),
        p_apply: float = 0.8,
        p_multihop: float = 0.25,
        multihop_crf_range: tuple[int, int] = (28, 38),
        preset: str = "ultrafast",
    ):
        self.crf_range = (int(crf_range[0]), int(crf_range[1]))
        self.scale_factors = tuple(float(s) for s in scale_factors)
        self.fps_choices = tuple(fps_choices)
        self.p_apply = float(p_apply)
        self.p_multihop = float(p_multihop)
        self.multihop_crf_range = (int(multihop_crf_range[0]), int(multihop_crf_range[1]))
        self.preset = preset

    def sample_random_params(self, rng: random.Random | None = None) -> dict[str, Any]:
        """Sample a stochastic degradation specification for training (SDAug)."""
        r = rng if rng is not None else random
        if r.random() > self.p_apply:
            return {"crf": 0, "scale": 1.0, "fps": None, "num_hops": 0, "hop_crfs": []}

        crf = int(r.randint(self.crf_range[0], self.crf_range[1]))
        scale = float(r.choice(self.scale_factors)) if self.scale_factors else 1.0
        fps_choice = r.choice(self.fps_choices) if self.fps_choices else None
        target_fps = float(fps_choice) if fps_choice is not None else None

        hop_crfs = [crf]
        num_hops = 1
        if r.random() < self.p_multihop:
            num_hops = 2
            hop_crfs.append(int(r.randint(self.multihop_crf_range[0], self.multihop_crf_range[1])))

        return {
            "crf": crf,
            "scale": scale,
            "fps": target_fps,
            "num_hops": num_hops,
            "hop_crfs": hop_crfs,
        }

    def _encode_frames_to_mp4(
        self,
        frames_rgb: list[np.ndarray],
        src_fps: float,
        crf: int,
        scale: float = 1.0,
        target_fps: float | None = None,
    ) -> tuple[bytes, list[int]]:
        """
        Encode a continuous frame sequence into an H.264 MP4 byte stream,
        performing true timestamp-based FPS downsampling when target_fps < src_fps.
        Returns (mp4_bytes, kept_source_indices).
        """
        if not frames_rgb:
            raise ValueError("Cannot encode an empty frame sequence.")

        orig_h, orig_w = frames_rgb[0].shape[:2]
        target_w = _even_dim(orig_w * float(scale))
        target_h = _even_dim(orig_h * float(scale))

        safe_src_fps = float(src_fps) if src_fps and src_fps > 0.0 else 24.0
        if target_fps is not None and float(target_fps) > 0.0:
            effective_fps = min(safe_src_fps, float(target_fps))
        else:
            effective_fps = safe_src_fps

        # Timestamp resampling onto target FPS grid
        kept_indices: list[int] = []
        if target_fps is not None and effective_fps < safe_src_fps - 1e-3:
            dt = 1.0 / effective_fps
            next_sample_t = 0.0
            for idx in range(len(frames_rgb)):
                t_sec = idx / safe_src_fps
                if t_sec + 1e-6 >= next_sample_t:
                    kept_indices.append(idx)
                    while next_sample_t <= t_sec + 1e-6:
                        next_sample_t += dt
        else:
            kept_indices = list(range(len(frames_rgb)))

        if not kept_indices:
            kept_indices = [0]

        rate = _to_av_rate(effective_fps)
        buffer = io.BytesIO()
        with av.open(buffer, mode="w", format="mp4") as out_container:
            stream = out_container.add_stream("libx264", rate=rate)
            stream.width = target_w
            stream.height = target_h
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": str(int(crf)), "preset": self.preset}

            for idx in kept_indices:
                img = frames_rgb[idx]
                if img.shape[1] != target_w or img.shape[0] != target_h:
                    interp = cv2.INTER_AREA if (target_w < img.shape[1] or target_h < img.shape[0]) else cv2.INTER_LINEAR
                    img = cv2.resize(img, (target_w, target_h), interpolation=interp)
                vframe = av.VideoFrame.from_ndarray(img, format="rgb24")
                for packet in stream.encode(vframe):
                    out_container.mux(packet)

            for packet in stream.encode():
                out_container.mux(packet)

        return buffer.getvalue(), kept_indices

    def _decode_mp4_bytes(
        self,
        mp4_bytes: bytes,
        preserve_size: tuple[int, int] | None = None,
    ) -> tuple[list[np.ndarray], float]:
        """Decode all frames and average FPS from an in-memory MP4 byte stream."""
        frames: list[np.ndarray] = []
        with av.open(io.BytesIO(mp4_bytes), mode="r", format="mp4") as in_container:
            stream = in_container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 0.0
            for frame in in_container.decode(video=0):
                arr = frame.to_ndarray(format="rgb24")
                if preserve_size is not None and (arr.shape[1], arr.shape[0]) != preserve_size:
                    arr = cv2.resize(arr, preserve_size, interpolation=cv2.INTER_LINEAR)
                frames.append(arr)
        if not frames:
            raise RuntimeError("Decoded zero frames from degraded H.264 stream.")
        return frames, fps

    def _reencode_mp4_bytes(
        self,
        src_bytes: bytes,
        crf: int,
        scale: float = 1.0,
        target_fps: float | None = None,
    ) -> bytes:
        """Stream-level decode -> resample FPS / resize -> re-encode H.264 in memory."""
        frames, src_fps = self._decode_mp4_bytes(src_bytes, preserve_size=None)
        out_bytes, _ = self._encode_frames_to_mp4(
            frames,
            src_fps=src_fps if src_fps > 0 else 24.0,
            crf=crf,
            scale=scale,
            target_fps=target_fps,
        )
        return out_bytes

    def degrade_video_file(
        self,
        src_path: str | Path,
        dst_path: str | Path,
        crf: int | None = 30,
        scale: float = 1.0,
        target_fps: float | None = None,
        num_hops: int = 1,
        hop_crfs: list[int] | None = None,
    ) -> dict[str, Any]:
        """
        Apply file-level OSN degradations directly to a source video and save to dst_path.
        When crf=0/None, scale=1.0, target_fps=None (or num_hops=0), copies source unchanged.
        Returns probed metadata of the resulting output video.
        """
        src = Path(src_path)
        dst = Path(dst_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

        if _is_identity_degradation(crf, scale, target_fps, num_hops):
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            meta = probe_video_metadata(dst)
            meta["applied_crf"] = 0
            meta["applied_scale"] = 1.0
            meta["applied_num_hops"] = 0
            return meta

        effective_hops = max(1, int(num_hops))
        crfs = list(hop_crfs) if hop_crfs else [int(crf if crf is not None else 23)] * effective_hops
        while len(crfs) < effective_hops:
            crfs.append(crfs[-1])

        # Read source stream frames & true timestamps
        with av.open(str(src), mode="r") as in_container:
            if not in_container.streams.video:
                raise ValueError(f"No video stream in source video: {src}")
            v_stream = in_container.streams.video[0]
            src_fps = float(v_stream.average_rate) if v_stream.average_rate else 24.0
            if src_fps <= 0.0:
                src_fps = 24.0

            raw_frames: list[np.ndarray] = []
            for frame in in_container.decode(video=0):
                raw_frames.append(frame.to_ndarray(format="rgb24"))

        if not raw_frames:
            raise RuntimeError(f"Source video yielded 0 frames: {src}")

        cur_bytes, _ = self._encode_frames_to_mp4(
            raw_frames,
            src_fps=src_fps,
            crf=crfs[0],
            scale=scale,
            target_fps=target_fps,
        )

        for hop_idx in range(1, effective_hops):
            cur_bytes = self._reencode_mp4_bytes(
                cur_bytes,
                crf=crfs[hop_idx],
                scale=1.0,
                target_fps=None,
            )

        dst.write_bytes(cur_bytes)
        meta = probe_video_metadata(dst)
        meta["applied_crf"] = crfs[0]
        meta["applied_scale"] = float(scale)
        meta["applied_num_hops"] = effective_hops
        return meta

    def degrade_frame_sequence(
        self,
        frames_rgb: list[np.ndarray],
        src_fps: float = 24.0,
        fixed_crf: int | None = None,
        fixed_scale: float | None = None,
        fixed_fps: float | None = None,
        num_hops: int = 1,
        preserve_size: bool = False,
        rng: random.Random | None = None,
    ) -> tuple[list[np.ndarray], list[int], dict[str, Any]]:
        """
        Degrade a continuous sequence of frames at stream level.
        Returns (degraded_frames, kept_source_indices, applied_params).
        """
        if not frames_rgb:
            raise ValueError("Cannot degrade empty frame list.")

        orig_h, orig_w = frames_rgb[0].shape[:2]
        if fixed_crf is not None or fixed_scale is not None or fixed_fps is not None or num_hops == 0:
            params = {
                "crf": int(fixed_crf) if fixed_crf is not None else 0,
                "scale": float(fixed_scale) if fixed_scale is not None else 1.0,
                "fps": float(fixed_fps) if fixed_fps is not None else None,
                "num_hops": int(num_hops),
                "hop_crfs": [int(fixed_crf) if fixed_crf is not None else 23] * max(1, int(num_hops)),
            }
        else:
            params = self.sample_random_params(rng=rng)

        if _is_identity_degradation(params["crf"], params["scale"], params["fps"], params["num_hops"]):
            return list(frames_rgb), list(range(len(frames_rgb))), params

        cur_bytes, kept_indices = self._encode_frames_to_mp4(
            frames_rgb,
            src_fps=src_fps,
            crf=params["hop_crfs"][0],
            scale=params["scale"],
            target_fps=params["fps"],
        )

        for hop_idx in range(1, params["num_hops"]):
            cur_bytes = self._reencode_mp4_bytes(
                cur_bytes,
                crf=params["hop_crfs"][hop_idx],
                scale=1.0,
                target_fps=None,
            )

        out_size = (orig_w, orig_h) if preserve_size else None
        deg_frames, out_fps = self._decode_mp4_bytes(cur_bytes, preserve_size=out_size)
        params["output_fps"] = out_fps
        return deg_frames, kept_indices, params

    def __call__(
        self,
        frames_rgb: list[np.ndarray],
        fixed_crf: int | None = None,
        fixed_scale: float | None = None,
        fixed_fps: float | None = None,
        num_hops: int = 1,
        src_fps: float = 24.0,
        preserve_size: bool = False,
        rng: random.Random | None = None,
    ) -> list[np.ndarray]:
        """Convenience wrapper returning only degraded RGB frames."""
        deg_frames, _, _ = self.degrade_frame_sequence(
            frames_rgb,
            src_fps=src_fps,
            fixed_crf=fixed_crf,
            fixed_scale=fixed_scale,
            fixed_fps=fixed_fps,
            num_hops=num_hops,
            preserve_size=preserve_size,
            rng=rng,
        )
        return deg_frames


def _extract_contiguous_source_span(
    video_path: Path,
    start_idx: int,
    span_len: int,
) -> tuple[list[np.ndarray], float]:
    """Read a continuous source span [start_idx, start_idx + span_len) from a video file."""
    meta = probe_video_metadata(video_path)
    src_fps = float(meta["fps"]) if meta["fps"] > 0.0 else 24.0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    try:
        frames: list[np.ndarray] = []
        end_idx = start_idx + span_len
        used_seek = False

        if start_idx > 30:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
            landed = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
            if abs(landed - start_idx) <= 1:
                used_seek = True
                for _ in range(span_len):
                    ret, bgr = cap.read()
                    if not ret or bgr is None:
                        break
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        if not used_seek or not frames:
            cap.release()
            cap = cv2.VideoCapture(str(video_path))
            frames = []
            cur = 0
            while cur < end_idx:
                grabbed = cap.grab()
                if not grabbed:
                    break
                if cur >= start_idx:
                    ret, bgr = cap.retrieve()
                    if not ret or bgr is None:
                        raise RuntimeError(f"Failed to retrieve frame {cur} from {video_path}")
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                cur += 1

        if not frames:
            raise RuntimeError(f"Read zero frames from source span [{start_idx}, {end_idx}) in {video_path}")
        return frames, src_fps
    finally:
        cap.release()


class DeepfakeVideoDataset(Dataset):
    """
    PyTorch Dataset for OSN-Robust Deepfake Video Detection.

    Supports:
    - Manifest CSV/JSON generated by prepare_manifest.py (filtered by `split` and optional `condition_name`), OR
    - Directory scan (`root_dir/real/*` and `root_dir/fake/*`) for quick tests.

    Applies stream-level OSN degradations BEFORE frame sampling/face cropping when
    simulating degradations on-the-fly, and aligns raw/degraded timestamps when
    `include_raw=True` (for E3/E4 feature alignment).
    """

    def __init__(
        self,
        root_dir: str | Path | None = None,
        manifest_path: str | Path | None = None,
        split: str | None = None,
        condition_name: str | None = None,
        num_frames: int = 8,
        sampling_mode: str = "contiguous",
        auto_crop_face: bool = True,
        face_margin: float = 0.35,
        detect_every_n: int = 4,
        is_train: bool = True,
        apply_osn_sim: bool = True,
        include_raw: bool = True,
        eval_crf: int | None = None,
        eval_scale: float | None = None,
        eval_fps: float | None = None,
        eval_num_hops: int = 1,
        osn_config: dict[str, Any] | None = None,
        seed: int = 42,
    ):
        self.num_frames = int(num_frames)
        self.sampling_mode = sampling_mode
        self.auto_crop_face = bool(auto_crop_face)
        self.face_margin = float(face_margin)
        self.detect_every_n = max(1, int(detect_every_n))
        self.is_train = bool(is_train)
        self.apply_osn_sim = bool(apply_osn_sim)
        self.include_raw = bool(include_raw)
        self.eval_crf = eval_crf
        self.eval_scale = eval_scale
        self.eval_fps = eval_fps
        self.eval_num_hops = int(eval_num_hops)
        self.seed = int(seed)

        osn_cfg = osn_config or {}
        self.osn_simulator = OSNDegradationSimulator(
            crf_range=tuple(osn_cfg.get("crf_range", (23, 38))),
            scale_factors=tuple(osn_cfg.get("scale_factors", (0.5, 0.75, 1.0))),
            fps_choices=tuple(osn_cfg.get("fps_choices", (24, 15))),
            p_apply=float(osn_cfg.get("p_apply", 0.8)),
            p_multihop=float(osn_cfg.get("p_multihop", 0.25)),
            multihop_crf_range=tuple(osn_cfg.get("multihop_crf_range", (28, 38))),
        )
        self.preprocess = build_preprocess_transform(auto_crop_face=self.auto_crop_face)

        self.samples: list[dict[str, Any]] = []
        if manifest_path is not None:
            self._load_from_manifest(Path(manifest_path), split=split, condition_name=condition_name)
        elif root_dir is not None:
            self._load_from_directory(Path(root_dir))
        else:
            raise ValueError("Provide either `manifest_path` or `root_dir` to DeepfakeVideoDataset.")

    def _load_from_manifest(
        self,
        manifest_path: Path,
        split: str | None,
        condition_name: str | None,
    ) -> None:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

        if manifest_path.suffix.lower() == ".json":
            rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            with manifest_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

        for row in rows:
            if split is not None and row.get("split") != split:
                continue
            if condition_name is not None and row.get("condition_name") != condition_name:
                continue
            file_path = Path(row["file_path"])
            if not file_path.is_absolute():
                file_path = (manifest_path.parent / file_path).resolve()
            source_path_raw = row.get("source_path") or str(file_path)
            source_path = Path(source_path_raw)
            if not source_path.is_absolute():
                source_path = (manifest_path.parent / source_path).resolve()

            self.samples.append(
                {
                    "path": str(file_path),
                    "source_path": str(source_path),
                    "label": float(row["label"]),
                    "source_video_id": row.get("source_video_id", file_path.stem),
                    "variant_id": row.get("variant_id", file_path.stem),
                    "is_predegraded": row.get("condition_name", "reference") != "reference",
                }
            )

    def _load_from_directory(self, root_dir: Path) -> None:
        if not root_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {root_dir}")
        for label_name, label_idx in [("real", 0.0), ("fake", 1.0)]:
            class_dir = root_dir / label_name
            if not class_dir.exists():
                continue
            for item in sorted(class_dir.iterdir()):
                if item.is_dir() or item.suffix.lower() in VIDEO_EXTENSIONS:
                    self.samples.append(
                        {
                            "path": str(item),
                            "source_path": str(item),
                            "label": label_idx,
                            "source_video_id": item.stem,
                            "variant_id": item.stem,
                            "is_predegraded": False,
                        }
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def _item_rng(self, idx: int) -> random.Random:
        if self.is_train:
            # Incorporates worker seed when inside DataLoader + sample index
            base = torch.initial_seed() ^ (idx * 1000003) ^ self.seed
            return random.Random(base)
        return random.Random(self.seed + idx)

    def _load_aligned_pair(
        self,
        sample: dict[str, Any],
        rng: random.Random,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Load degraded and raw frames aligned to the same source video & timestamps.
        Stream degradation is applied BEFORE final T-frame sampling & face cropping.
        """
        path = Path(sample["path"])
        source_path = Path(sample["source_path"])

        use_fixed_eval = (
            self.eval_crf is not None
            or self.eval_scale is not None
            or self.eval_fps is not None
        )
        should_simulate = (use_fixed_eval or (self.is_train and self.apply_osn_sim)) and not sample["is_predegraded"]

        # Case 1: Pre-degraded file from manifest (already degraded at file level)
        if sample["is_predegraded"]:
            deg_frames, _ = self._read_single_source(path, rng=rng)
            if self.include_raw and source_path.exists():
                raw_frames, _ = self._read_single_source(source_path, rng=rng)
            else:
                raw_frames = deg_frames
            return deg_frames, raw_frames

        # Case 2: Image sequence directory
        if path.is_dir():
            img_count = sum(1 for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            raw_all, _ = read_frames_from_image_dir(
                path,
                num_frames=max(1, img_count),
                sampling_mode="contiguous",
            )
            src_fps = 24.0
            total_frames = len(raw_all)
            return self._degrade_and_sample_span(raw_all, total_frames, src_fps, should_simulate, use_fixed_eval, rng)

        # Case 3: Video file
        meta = probe_video_metadata(path)
        total_frames = int(meta["frame_count"])
        src_fps = float(meta["fps"]) if meta["fps"] > 0.0 else 24.0
        if total_frames <= 0:
            cap = cv2.VideoCapture(str(path))
            count = 0
            while cap.grab():
                count += 1
            cap.release()
            total_frames = count
        if total_frames <= 0:
            raise ValueError(f"Video has 0 readable frames: {path}")

        if not should_simulate:
            raw_frames, _ = self._read_single_source(path, rng=rng)
            return raw_frames, raw_frames

        # Determine degradation params BEFORE sampling T frames so FPS reduction acts on continuous stream
        if use_fixed_eval:
            sim_params = {
                "crf": int(self.eval_crf) if self.eval_crf is not None else 0,
                "scale": float(self.eval_scale) if self.eval_scale is not None else 1.0,
                "fps": float(self.eval_fps) if self.eval_fps is not None else None,
                "num_hops": self.eval_num_hops,
                "hop_crfs": [int(self.eval_crf) if self.eval_crf is not None else 23] * max(1, self.eval_num_hops),
            }
        else:
            sim_params = self.osn_simulator.sample_random_params(rng=rng)

        if _is_identity_degradation(sim_params["crf"], sim_params["scale"], sim_params["fps"], sim_params["num_hops"]):
            raw_frames, _ = self._read_single_source(path, rng=rng)
            return raw_frames, raw_frames

        effective_fps = (
            min(src_fps, float(sim_params["fps"]))
            if sim_params["fps"] is not None and float(sim_params["fps"]) > 0.0
            else src_fps
        )
        fps_ratio = src_fps / max(1e-3, effective_fps)

        if self.sampling_mode == "contiguous":
            # Extract a continuous source span large enough to yield >= num_frames after FPS downsampling
            span_len = min(total_frames, max(self.num_frames, int(math.ceil(self.num_frames * fps_ratio)) + 2))
            max_start = max(0, total_frames - span_len)
            if self.is_train and max_start > 0:
                start_idx = rng.randint(0, max_start)
            else:
                start_idx = max_start // 2
            span_frames, _ = _extract_contiguous_source_span(path, start_idx=start_idx, span_len=span_len)
        else:
            # For uniform mode on full video stream, cap decode length safely if very long while preserving full span
            span_frames, _ = _extract_contiguous_source_span(path, start_idx=0, span_len=total_frames)

        deg_stream_frames, kept_indices, _ = self.osn_simulator.degrade_frame_sequence(
            span_frames,
            src_fps=src_fps,
            fixed_crf=sim_params["hop_crfs"][0],
            fixed_scale=sim_params["scale"],
            fixed_fps=sim_params["fps"],
            num_hops=sim_params["num_hops"],
            preserve_size=False,
        )

        # Sample T frames AFTER stream-level degradation
        deg_indices = compute_sample_indices(
            total_frames=len(deg_stream_frames),
            num_frames=self.num_frames,
            sampling_mode=self.sampling_mode,
            rng=rng,
            random_window=False,
        )
        deg_frames = [deg_stream_frames[int(i)] for i in deg_indices]

        if self.include_raw:
            raw_frames = [span_frames[kept_indices[int(i)]] for i in deg_indices]
        else:
            raw_frames = deg_frames

        if self.auto_crop_face:
            detect_step = self.detect_every_n if self.sampling_mode == "contiguous" else 1
            deg_frames = crop_face_sequence(deg_frames, margin=self.face_margin, detect_every_n=detect_step)
            if self.include_raw:
                raw_frames = crop_face_sequence(raw_frames, margin=self.face_margin, detect_every_n=detect_step)
            else:
                raw_frames = deg_frames

        return deg_frames, raw_frames

    def _degrade_and_sample_span(
        self,
        all_frames: list[np.ndarray],
        total_frames: int,
        src_fps: float,
        should_simulate: bool,
        use_fixed_eval: bool,
        rng: random.Random,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if should_simulate:
            if use_fixed_eval:
                deg_all, kept_indices, _ = self.osn_simulator.degrade_frame_sequence(
                    all_frames,
                    src_fps=src_fps,
                    fixed_crf=self.eval_crf,
                    fixed_scale=self.eval_scale,
                    fixed_fps=self.eval_fps,
                    num_hops=self.eval_num_hops,
                )
            else:
                deg_all, kept_indices, _ = self.osn_simulator.degrade_frame_sequence(
                    all_frames,
                    src_fps=src_fps,
                    rng=rng,
                )
            deg_indices = compute_sample_indices(
                total_frames=len(deg_all),
                num_frames=self.num_frames,
                sampling_mode=self.sampling_mode,
                rng=rng,
                random_window=self.is_train,
            )
            deg_frames = [deg_all[int(i)] for i in deg_indices]
            raw_frames = [all_frames[kept_indices[int(i)]] for i in deg_indices] if self.include_raw else deg_frames
        else:
            raw_indices = compute_sample_indices(
                total_frames=total_frames,
                num_frames=self.num_frames,
                sampling_mode=self.sampling_mode,
                rng=rng,
                random_window=self.is_train,
            )
            raw_frames = [all_frames[int(i)] for i in raw_indices]
            deg_frames = raw_frames

        if self.auto_crop_face:
            detect_step = self.detect_every_n if self.sampling_mode == "contiguous" else 1
            deg_frames = crop_face_sequence(deg_frames, margin=self.face_margin, detect_every_n=detect_step)
            raw_frames = (
                crop_face_sequence(raw_frames, margin=self.face_margin, detect_every_n=detect_step)
                if self.include_raw
                else deg_frames
            )
        return deg_frames, raw_frames

    def _read_single_source(self, path: Path, rng: random.Random) -> tuple[list[np.ndarray], dict[str, Any]]:
        from preprocessing import load_frames_from_source

        detect_step = self.detect_every_n if self.sampling_mode == "contiguous" else 1
        return load_frames_from_source(
            path,
            num_frames=self.num_frames,
            sampling_mode=self.sampling_mode,
            auto_crop_face=self.auto_crop_face,
            face_margin=self.face_margin,
            detect_every_n=detect_step,
            rng=rng,
            random_window=self.is_train,
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        rng = self._item_rng(idx)
        deg_frames, raw_frames = self._load_aligned_pair(sample, rng=rng)

        deg_tensors = frames_to_tensor(deg_frames, auto_crop_face=self.auto_crop_face, transform=self.preprocess)
        if self.include_raw:
            raw_tensors = frames_to_tensor(raw_frames, auto_crop_face=self.auto_crop_face, transform=self.preprocess)
        else:
            raw_tensors = deg_tensors

        return {
            "deg_video": deg_tensors,
            "raw_video": raw_tensors,
            "label": torch.tensor([sample["label"]], dtype=torch.float32),
            "source_video_id": sample["source_video_id"],
            "variant_id": sample["variant_id"],
        }
