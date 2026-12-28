"""Utilities for configuration management, reproducibility seeding, and run logging."""

from __future__ import annotations

import copy
import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

VALID_EXPERIMENT_MODES = ("E0", "E1", "E2", "E3", "E4")
VALID_SAMPLING_MODES = ("uniform", "contiguous")

DEFAULT_EVAL_CONDITIONS = [
    {"name": "reference", "split_tag": "reference", "crf": 0, "scale": 1.0, "fps": None, "num_hops": 0},
    {"name": "seen_crf_23", "split_tag": "seen", "crf": 23, "scale": 1.0, "fps": None, "num_hops": 1},
    {"name": "seen_crf_30", "split_tag": "seen", "crf": 30, "scale": 1.0, "fps": None, "num_hops": 1},
    {"name": "seen_crf_38", "split_tag": "seen", "crf": 38, "scale": 1.0, "fps": None, "num_hops": 1},
    {"name": "unseen_crf_42", "split_tag": "unseen_severity", "crf": 42, "scale": 1.0, "fps": None, "num_hops": 1},
    {"name": "unseen_crf_45", "split_tag": "unseen_severity", "crf": 45, "scale": 1.0, "fps": None, "num_hops": 1},
    {"name": "seen_scale_0.75", "split_tag": "seen", "crf": 23, "scale": 0.75, "fps": None, "num_hops": 1},
    {"name": "seen_scale_0.50", "split_tag": "seen", "crf": 23, "scale": 0.5, "fps": None, "num_hops": 1},
    {"name": "unseen_scale_0.35", "split_tag": "unseen_severity", "crf": 23, "scale": 0.35, "fps": None, "num_hops": 1},
    {"name": "seen_fps_24", "split_tag": "seen", "crf": 23, "scale": 1.0, "fps": 24, "num_hops": 1},
    {"name": "seen_fps_15", "split_tag": "seen", "crf": 23, "scale": 1.0, "fps": 15, "num_hops": 1},
    {"name": "unseen_fps_10", "split_tag": "unseen_severity", "crf": 23, "scale": 1.0, "fps": 10, "num_hops": 1},
    {"name": "unseen_combo_crf35_scale0.5_fps15", "split_tag": "unseen_combination", "crf": 35, "scale": 0.5, "fps": 15, "num_hops": 1},
    {"name": "unseen_multihop_2x_crf35_scale0.5", "split_tag": "unseen_combination", "crf": 35, "scale": 0.5, "fps": 15, "num_hops": 2},
]

DEFAULT_CONFIG: dict[str, Any] = {
    "experiment_mode": "E0",
    "seed": 42,
    "deterministic": True,
    "model": {
        "model_id": "buildborderless/CommunityForensics-DeepfakeDet-ViT",
        "spatial_chunk_size": 4,
        "unfreeze_last_block": False,
        "trainable_spatial_head": False,
        "use_temporal_adapter": False,
        "use_temporal_attention": False,
        "use_logit_fusion": False,
        "learnable_fusion_alpha": False,
        "fusion_alpha_init": 0.5,
        "adapter_hidden_dim": 192,
        "adapter_dropout": 0.3,
    },
    "data": {
        "num_frames": 8,
        "sampling_mode": "contiguous",
        "auto_crop_face": True,
        "face_margin": 0.35,
        "manifest_path": None,
        "train_dir": None,
        "val_dir": None,
        "test_dir": None,
    },
    "osn": {
        "apply_osn_sim": False,
        "p_apply": 0.8,
        "crf_range": [23, 38],
        "scale_factors": [0.5, 0.75, 1.0],
        "fps_choices": [24, 15],
        "p_multihop": 0.25,
        "multihop_crf_range": [28, 38],
    },
    "train": {
        "epochs": 15,
        "batch_size": 2,
        "accum_steps": 4,
        "lr": 1e-4,
        "weight_decay": 1e-2,
        "num_workers": 2,
        "use_amp": True,
        "use_alignment": False,
        "lambda_align": 0.0,
        "save_dir": "./runs",
        "val_conditions": [
            {"name": "reference", "crf": 0, "scale": 1.0, "fps": None, "num_hops": 0},
            {"name": "seen_medium", "crf": 30, "scale": 0.75, "fps": 24, "num_hops": 1},
            {"name": "seen_heavy", "crf": 38, "scale": 0.5, "fps": 15, "num_hops": 1},
        ],
    },
    "eval": {
        "batch_size": 2,
        "num_workers": 2,
        "threshold": 0.5,
        "warmup_batches": 1,
        "conditions": DEFAULT_EVAL_CONDITIONS,
    },
}

MODE_REQUIREMENTS: dict[str, dict[str, Any]] = {
    "E0": {
        "model.trainable_spatial_head": False,
        "model.use_temporal_adapter": False,
        "model.use_temporal_attention": False,
        "model.use_logit_fusion": False,
        "model.learnable_fusion_alpha": False,
        "osn.apply_osn_sim": False,
        "train.use_alignment": False,
    },
    "E1": {
        "model.trainable_spatial_head": True,
        "model.use_temporal_adapter": False,
        "model.use_temporal_attention": False,
        "model.use_logit_fusion": False,
        "model.learnable_fusion_alpha": False,
        "osn.apply_osn_sim": True,
        "train.use_alignment": False,
    },
    "E2": {
        "model.trainable_spatial_head": True,
        "model.use_temporal_adapter": True,
        "model.use_temporal_attention": False,
        "model.use_logit_fusion": True,
        "model.learnable_fusion_alpha": False,
        "osn.apply_osn_sim": True,
        "train.use_alignment": False,
    },
    "E3": {
        "model.trainable_spatial_head": True,
        "model.use_temporal_adapter": True,
        "model.use_temporal_attention": False,
        "model.use_logit_fusion": True,
        "model.learnable_fusion_alpha": False,
        "osn.apply_osn_sim": True,
        "train.use_alignment": True,
    },
    "E4": {
        "model.trainable_spatial_head": True,
        "model.use_temporal_adapter": True,
        "model.use_temporal_attention": True,
        "model.use_logit_fusion": True,
        "model.learnable_fusion_alpha": True,
        "osn.apply_osn_sim": True,
        "train.use_alignment": True,
    },
}


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """Deterministic DataLoader worker seeding (required for Windows multiprocessing)."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Create a seeded torch.Generator for DataLoader shuffling."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge overrides onto a copy of base dictionary."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _get_nested(cfg: dict[str, Any], dotted_key: str) -> Any:
    cur: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"Missing config key: {dotted_key}")
        cur = cur[part]
    return cur


def _set_nested(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def apply_dot_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply CLI overrides of the form `section.key=value` using JSON type parsing."""
    if not overrides:
        return copy.deepcopy(cfg)

    updated = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected format: key.path=value")
        key_path, raw_val = item.split("=", 1)
        key_path = key_path.strip()
        raw_val = raw_val.strip()
        try:
            parsed_val = json.loads(raw_val)
        except json.JSONDecodeError:
            parsed_val = raw_val
        _set_nested(updated, key_path, parsed_val)
    return updated


def validate_config(cfg: dict[str, Any], strict_mode_check: bool = True) -> None:
    """Validate structure, value ranges, and ablation mode consistency."""
    mode = cfg.get("experiment_mode")
    if mode not in VALID_EXPERIMENT_MODES:
        raise ValueError(f"experiment_mode must be one of {VALID_EXPERIMENT_MODES}, got {mode!r}")

    data_cfg = cfg.get("data", {})
    if int(data_cfg.get("num_frames", 0)) < 1:
        raise ValueError("data.num_frames must be >= 1")
    sampling_mode = data_cfg.get("sampling_mode")
    if sampling_mode not in VALID_SAMPLING_MODES:
        raise ValueError(f"data.sampling_mode must be one of {VALID_SAMPLING_MODES}, got {sampling_mode!r}")

    model_cfg = cfg.get("model", {})
    if int(model_cfg.get("spatial_chunk_size", 0)) < 1:
        raise ValueError("model.spatial_chunk_size must be >= 1")

    osn_cfg = cfg.get("osn", {})
    crf_range = osn_cfg.get("crf_range", [23, 38])
    if len(crf_range) != 2 or crf_range[0] < 0 or crf_range[0] > crf_range[1]:
        raise ValueError(f"osn.crf_range must be [min_crf, max_crf] with 0 <= min <= max, got {crf_range}")
    for scale in osn_cfg.get("scale_factors", []):
        if not (0.0 < float(scale) <= 1.0):
            raise ValueError(f"osn.scale_factors entries must be in (0, 1], got {scale}")

    train_cfg = cfg.get("train", {})
    if int(train_cfg.get("batch_size", 0)) < 1 or int(train_cfg.get("accum_steps", 0)) < 1:
        raise ValueError("train.batch_size and train.accum_steps must be >= 1")

    if strict_mode_check:
        expected = MODE_REQUIREMENTS[mode]
        mismatches = []
        for dotted_key, expected_val in expected.items():
            actual_val = _get_nested(cfg, dotted_key)
            if actual_val != expected_val:
                mismatches.append(f"{dotted_key}: expected {expected_val!r}, got {actual_val!r}")
        if mode in ("E3", "E4") and float(train_cfg.get("lambda_align", 0.0)) <= 0.0:
            mismatches.append("train.lambda_align: expected > 0.0 when use_alignment=True")
        if mode in ("E0", "E1", "E2") and float(train_cfg.get("lambda_align", 0.0)) != 0.0:
            mismatches.append("train.lambda_align: expected 0.0 when use_alignment=False")
        if mismatches:
            joined = "; ".join(mismatches)
            raise ValueError(f"Config violates ablation mode '{mode}': {joined}")


def load_config(
    config_path: str | Path | None = None,
    overrides: list[str] | None = None,
    strict_mode_check: bool = True,
) -> dict[str, Any]:
    """Load JSON/YAML config merged with DEFAULT_CONFIG and optional CLI dot-overrides."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        raw_text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml  # type: ignore
            except ImportError as exc:
                raise ImportError("PyYAML is required to load YAML config files.") from exc
            user_cfg = yaml.safe_load(raw_text) or {}
        else:
            user_cfg = json.loads(raw_text)
        if not isinstance(user_cfg, dict):
            raise ValueError(f"Config root must be a mapping/object in {path}")
        cfg = deep_merge(cfg, user_cfg)

    cfg = apply_dot_overrides(cfg, overrides)
    validate_config(cfg, strict_mode_check=strict_mode_check)
    return cfg


def _run_git_cmd(args: list[str], cwd: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return None


def get_environment_info(repo_dir: str | Path | None = None) -> dict[str, Any]:
    """Collect runtime, PyTorch/CUDA, and Git metadata for experiment traceability."""
    cwd = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parent
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "cpu"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "gpu_name": device_name,
        "git_branch": _run_git_cmd(["rev-parse", "--abbrev-ref", "HEAD"], cwd),
        "git_commit": _run_git_cmd(["rev-parse", "--short", "HEAD"], cwd),
    }


def save_run_metadata(
    output_dir: str | Path,
    cfg: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Persist effective_config.json and run_metadata.json into output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    config_file = out_path / "effective_config.json"
    config_file.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    metadata = {
        "environment": get_environment_info(),
        "experiment_mode": cfg.get("experiment_mode"),
        "seed": cfg.get("seed"),
    }
    if extra:
        metadata["extra"] = extra

    metadata_file = out_path / "run_metadata.json"
    metadata_file.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {"config_file": config_file, "metadata_file": metadata_file}
