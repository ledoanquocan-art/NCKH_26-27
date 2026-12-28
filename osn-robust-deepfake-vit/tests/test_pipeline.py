"""Portable end-to-end tests for OSN-Robust Deepfake ViT (CPU/GPU/Windows/Linux)."""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import av
import cv2
import numpy as np
import torch
import torch.nn as nn

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from dataset_osn import DeepfakeVideoDataset, OSNDegradationSimulator
from evaluate_metrics import compute_classification_metrics, compute_eer, run_degradation_benchmark
from model import OSNRobustDeepfakeViT
from prepare_manifest import MANIFEST_FIELDS, build_manifest
from preprocessing import (
    compute_sample_indices,
    compute_square_crop_box,
    crop_face_sequence,
    frames_to_tensor,
    load_frames_from_source,
    probe_video_metadata,
    read_frames_from_image_dir,
    read_frames_from_video,
)
from repro_utils import load_config, save_run_metadata, set_seed
from train import train_pipeline


class MockViT(nn.Module):
    """Lightweight ViT stub outputting 384-d CLS tokens for offline pipeline tests."""

    def __init__(self, embed_dim: int = 384):
        super().__init__()
        self.proj = nn.Linear(3 * 384 * 384, embed_dim)
        self.encoder = types.SimpleNamespace(layer=[nn.Linear(embed_dim, embed_dim)])
        self.layernorm = nn.LayerNorm(embed_dim)

    def forward(self, pixel_values: torch.Tensor):
        b = pixel_values.size(0)
        x = self.proj(pixel_values.view(b, -1))
        x = self.layernorm(self.encoder.layer[0](x))
        return types.SimpleNamespace(last_hidden_state=x.unsqueeze(1))


def make_mock_base_model(embed_dim: int = 384) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        vit=MockViT(embed_dim=embed_dim),
        classifier=nn.Linear(embed_dim, 1),
        config=types.SimpleNamespace(hidden_size=embed_dim),
    )


def create_synthetic_video(
    path: Path,
    num_frames: int = 48,
    fps: int = 24,
    width: int = 160,
    height: int = 128,
    base_val: int = 20,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18"}
        for idx in range(num_frames):
            arr = np.zeros((height, width, 3), dtype=np.uint8)
            arr[:, :, 0] = (base_val + idx * 3) % 255
            arr[:, :, 1] = (base_val + idx * 2) % 255
            arr[:, :, 2] = 110
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="osn_df_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_repro_configs_and_seeding(self) -> None:
        for fname, mode in [
            ("e0_baseline.json", "E0"),
            ("e1_osn_aug.json", "E1"),
            ("e2_temporal.json", "E2"),
            ("e3_alignment.json", "E3"),
            ("e4_attention_fusion.json", "E4"),
        ]:
            cfg = load_config(PROJECT_DIR / "configs" / fname)
            self.assertEqual(cfg["experiment_mode"], mode)

        with self.assertRaises(ValueError):
            load_config(
                PROJECT_DIR / "configs" / "e0_baseline.json",
                overrides=["model.use_temporal_adapter=true"],
            )

        set_seed(77)
        r1 = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        set_seed(77)
        r2 = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        self.assertEqual(r1, r2)

        saved = save_run_metadata(self.tmp_dir / "meta", load_config(PROJECT_DIR / "configs" / "e0_baseline.json"))
        self.assertTrue(saved["config_file"].is_file())
        self.assertTrue(saved["metadata_file"].is_file())

    def test_model_ablation_independence_and_checkpoints(self) -> None:
        base = make_mock_base_model()
        x = torch.randn(2, 8, 3, 384, 384)
        expected_trainable = {
            "e0_baseline.json": 0,
            "e1_osn_aug.json": 385,
            "e2_temporal.json": 1948546,
            "e3_alignment.json": 1948546,
            "e4_attention_fusion.json": 1973252,
        }

        for fname, expected_count in expected_trainable.items():
            cfg = load_config(PROJECT_DIR / "configs" / fname)
            model = OSNRobustDeepfakeViT.from_config(cfg, base_model=make_mock_base_model())
            model.train()
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.assertEqual(trainable, expected_count)

            out = model(x)
            self.assertEqual(out["logit"].shape, (2, 1))
            self.assertEqual(out["spatial_mean_logit"].shape, (2, 1))
            self.assertEqual(out["attn_scores"].shape, (2, 8))
            self.assertEqual(out["embedding"].shape, (2, 384))

            if trainable > 0:
                out["logit"].sum().backward()
                self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))
                ckpt = {"trainable_state_dict": model.get_trainable_state_dict()}
                restored = OSNRobustDeepfakeViT.from_config(cfg, base_model=make_mock_base_model())
                restored.load_trainable_state_dict(ckpt)
                for k, v in ckpt["trainable_state_dict"].items():
                    self.assertTrue(torch.equal(v, restored.state_dict()[k]))

        m_e0 = OSNRobustDeepfakeViT.from_config(load_config(PROJECT_DIR / "configs" / "e0_baseline.json"), base_model=base)
        m_e4 = OSNRobustDeepfakeViT.from_config(
            load_config(PROJECT_DIR / "configs" / "e4_attention_fusion.json"), base_model=base
        )
        m_e0.eval()
        m_e4.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(m_e0(x)["logit"], m_e4(x)["spatial_mean_logit"]))

    def test_preprocessing_sampling_and_corrupt_error(self) -> None:
        x1, y1, x2, y2 = compute_square_crop_box(640, 480, (580, 410, 90, 90), margin=0.35)
        self.assertEqual(x2 - x1, y2 - y1)
        self.assertTrue(0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480)

        self.assertEqual(list(compute_sample_indices(5, 8, "contiguous")), [0, 1, 2, 3, 4, 4, 4, 4])
        idx_c = compute_sample_indices(50, 8, "contiguous")
        self.assertTrue(np.all(np.diff(idx_c) == 1))

        class MockDetector:
            def __init__(self) -> None:
                self.calls = 0

            def detectMultiScale(self, gray: np.ndarray, **kwargs):
                del gray, kwargs
                self.calls += 1
                return [(100, 80, 100, 100)]

        det = MockDetector()
        cropped = crop_face_sequence([np.zeros((320, 400, 3), dtype=np.uint8) for _ in range(8)], detect_every_n=8, face_cascade=det)
        self.assertEqual(det.calls, 1)
        self.assertEqual(cropped[0].shape, (135, 135, 3))

        vid = self.tmp_dir / "sample.mp4"
        create_synthetic_video(vid, num_frames=48, fps=24, width=160, height=128)
        frames_c, meta_c = read_frames_from_video(vid, num_frames=8, sampling_mode="contiguous")
        self.assertEqual(len(frames_c), 8)
        self.assertTrue(np.all(np.diff(meta_c["sampled_indices"]) == 1))

        for flag in (True, False):
            loaded, _ = load_frames_from_source(vid, num_frames=8, sampling_mode="uniform", auto_crop_face=flag)
            ten = frames_to_tensor(loaded, auto_crop_face=flag)
            self.assertEqual(ten.shape, (8, 3, 384, 384))

        img_dir = self.tmp_dir / "img_seq"
        img_dir.mkdir()
        for i in range(6):
            cv2.imwrite(str(img_dir / f"f_{i:02d}.png"), np.full((120, 160, 3), i * 20, dtype=np.uint8))
        dir_frames, _ = read_frames_from_image_dir(img_dir, num_frames=8, sampling_mode="contiguous")
        self.assertEqual(len(dir_frames), 8)

        bad_vid = self.tmp_dir / "corrupt.mp4"
        bad_vid.write_bytes(b"corrupt")
        with self.assertRaises(Exception):
            read_frames_from_video(bad_vid, num_frames=8)

    def test_osn_simulator_and_manifest_no_leakage(self) -> None:
        raw_root = self.tmp_dir / "raw_ds"
        for idx, sid in enumerate(["001", "002", "003", "004", "005", "006"]):
            create_synthetic_video(raw_root / "real" / f"{sid}.mp4", num_frames=48, fps=24, width=192, height=160, base_val=idx * 10)
            create_synthetic_video(raw_root / "fake" / f"{sid}_999.mp4", num_frames=48, fps=24, width=192, height=160, base_val=idx * 10 + 120)

        sim = OSNDegradationSimulator()
        deg_vid = self.tmp_dir / "deg_12fps.mp4"
        meta = sim.degrade_video_file(
            raw_root / "real" / "001.mp4",
            deg_vid,
            crf=32,
            scale=0.5,
            target_fps=12,
            num_hops=1,
        )
        self.assertEqual(meta["codec"], "h264")
        self.assertEqual(meta["width"], 96)
        self.assertEqual(meta["height"], 80)
        self.assertAlmostEqual(meta["fps"], 12.0, delta=0.2)
        self.assertEqual(meta["frame_count"], 24)

        conds = [
            {"name": "reference", "split_tag": "reference", "crf": 0, "scale": 1.0, "fps": None, "num_hops": 0},
            {"name": "seen_fps12", "split_tag": "seen", "crf": 32, "scale": 0.5, "fps": 12, "num_hops": 1},
        ]
        manifest_paths = build_manifest(
            raw_root,
            self.tmp_dir / "manifest_out",
            dataset_type="faceforensics",
            seed=42,
            conditions=conds,
            generate_variants=True,
        )
        with manifest_paths["csv"].open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0].keys()), MANIFEST_FIELDS)

        group_splits: dict[str, set[str]] = {}
        for row in rows:
            group_splits.setdefault(row["identity_id"], set()).add(row["split"])
        self.assertTrue(all(len(v) == 1 for v in group_splits.values()))

        ds = DeepfakeVideoDataset(
            manifest_path=manifest_paths["csv"],
            split="train",
            num_frames=8,
            sampling_mode="contiguous",
            is_train=True,
            apply_osn_sim=True,
            include_raw=True,
        )
        item = ds[0]
        self.assertEqual(item["deg_video"].shape, (8, 3, 384, 384))
        self.assertEqual(item["raw_video"].shape, (8, 3, 384, 384))

    def test_train_and_eval_smoke_cpu_or_gpu(self) -> None:
        ds_root = self.tmp_dir / "smoke_ds"
        for i in range(4):
            create_synthetic_video(ds_root / "real" / f"r{i}.mp4", num_frames=24, fps=24, width=128, height=128, base_val=10 + i * 5)
            create_synthetic_video(ds_root / "fake" / f"f{i}.mp4", num_frames=24, fps=24, width=128, height=128, base_val=140 + i * 5)

        man = build_manifest(ds_root, self.tmp_dir / "smoke_man", seed=42, generate_variants=False)
        man_csv = json.dumps(str(man["csv"]))

        self.assertTrue(0.0 <= compute_eer(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) <= 1.0)
        cls_m = compute_classification_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.8, 0.4, 0.9]))
        for key in ("auc", "eer", "acc", "balanced_acc", "f1", "precision", "recall", "real_to_fake_error", "fake_to_real_error"):
            self.assertIn(key, cls_m)

        # E0 evaluation smoke
        e0_cfg = load_config(
            PROJECT_DIR / "configs" / "e0_baseline.json",
            overrides=[f"data.manifest_path={man_csv}", "eval.num_workers=0", "train.num_workers=0"],
        )
        e0_cfg["eval"]["conditions"] = [
            {"name": "reference", "split_tag": "reference", "crf": 0, "scale": 1.0, "fps": None, "num_hops": 0},
            {"name": "degraded", "split_tag": "seen", "crf": 32, "scale": 0.5, "fps": 12, "num_hops": 1},
        ]
        m0 = OSNRobustDeepfakeViT.from_config(e0_cfg, base_model=make_mock_base_model())
        eval_out = self.tmp_dir / "eval_out"
        bench_rows = run_degradation_benchmark(m0, e0_cfg, device="cpu", split="test", output_dir=eval_out)
        self.assertEqual(len(bench_rows), 2)
        self.assertIn("delta_auc", bench_rows[0])
        self.assertTrue((eval_out / "benchmark_results.csv").is_file())

        # E2 & E4 training smoke
        for cfg_name in ("e2_temporal.json", "e4_attention_fusion.json"):
            save_dir = json.dumps(str(self.tmp_dir / f"run_{cfg_name}"))
            tr_cfg = load_config(
                PROJECT_DIR / "configs" / cfg_name,
                overrides=[
                    f"data.manifest_path={man_csv}",
                    "train.epochs=1",
                    "train.num_workers=0",
                    f"train.save_dir={save_dir}",
                ],
            )
            tr_cfg["train"]["val_conditions"] = [
                {"name": "reference", "crf": 0, "scale": 1.0, "fps": None, "num_hops": 0}
            ]
            res = train_pipeline(tr_cfg, device="cpu", base_model=make_mock_base_model())
            self.assertTrue(Path(res["best_checkpoint"]).is_file())
            self.assertTrue(Path(res["history_file"]).is_file())


if __name__ == "__main__":
    unittest.main()
