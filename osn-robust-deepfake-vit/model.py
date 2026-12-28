"""Model definitions for OSN-Robust Deepfake Video Detection (E0-E4 ablation)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTForImageClassification


class LightweightTemporalAdapter(nn.Module):
    """
    Lightweight Temporal Adapter operating on frame CLS embeddings (B, T, D):
    1. Multi-scale 1D Temporal Convolution (kernel_size=3 and 5) for local inter-frame jitter.
    2. 2-layer BiGRU + residual connection for sequence modeling.
    3. Sequence aggregation via either uniform mean pooling (E2/E3) or
       learned Temporal Attention pooling (E4).
    """

    def __init__(
        self,
        embed_dim: int = 384,
        hidden_dim: int = 192,
        dropout: float = 0.3,
        use_temporal_attention: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.use_temporal_attention = use_temporal_attention

        if hidden_dim * 2 != embed_dim:
            raise ValueError(
                f"Expected hidden_dim * 2 == embed_dim for residual connection, "
                f"got hidden_dim={hidden_dim}, embed_dim={embed_dim}"
            )

        # 1. Local inter-frame jitter branch (multi-scale Conv1D along temporal axis T)
        self.conv_k3 = nn.Conv1d(embed_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv_k5 = nn.Conv1d(embed_dim, hidden_dim, kernel_size=5, padding=2)
        self.bn = nn.BatchNorm1d(hidden_dim * 2)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        # 2. Sequence modeling branch (2-layer BiGRU)
        self.gru = nn.GRU(
            input_size=hidden_dim * 2,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0.0,
        )

        # 3. Optional Temporal Attention pooling (E4; disabled in E2/E3)
        if self.use_temporal_attention:
            self.attention_weights = nn.Sequential(
                nn.Linear(hidden_dim * 2, 64),
                nn.Tanh(),
                nn.Linear(64, 1),
            )
        else:
            self.attention_weights = None

        # 4. Temporal classification head
        self.temporal_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, frame_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            frame_features: Tensor of shape (B, T, D)
        Returns:
            temporal_logit: (B, 1)
            attn_scores: (B, T) - uniform 1/T when attention is disabled (E2/E3), learned weights in E4
            video_embedding: (B, D) - pooled sequence embedding for alignment and classification
        """
        batch_size, num_frames, _ = frame_features.shape

        # Conv1d expects (B, D, T)
        x = frame_features.transpose(1, 2)
        c3 = self.conv_k3(x)
        c5 = self.conv_k5(x)
        x_conv = torch.cat([c3, c5], dim=1)
        x_conv = self.dropout(self.act(self.bn(x_conv)))

        # BiGRU expects (B, T, D)
        x_seq = x_conv.transpose(1, 2)
        gru_out, _ = self.gru(x_seq)
        enhanced_seq = gru_out + frame_features

        if self.use_temporal_attention and self.attention_weights is not None:
            attn_logits = self.attention_weights(enhanced_seq).squeeze(-1)
            attn_scores = F.softmax(attn_logits, dim=-1)
            video_embedding = torch.bmm(attn_scores.unsqueeze(1), enhanced_seq).squeeze(1)
        else:
            attn_scores = torch.full(
                (batch_size, num_frames),
                1.0 / max(1, num_frames),
                device=enhanced_seq.device,
                dtype=enhanced_seq.dtype,
            )
            video_embedding = enhanced_seq.mean(dim=1)

        temporal_logit = self.temporal_head(video_embedding)
        return temporal_logit, attn_scores, video_embedding


# Temporary backward-compatibility alias for older imports
QualityGuidedTemporalAdapter = LightweightTemporalAdapter


class OSNRobustDeepfakeViT(nn.Module):
    """
    Hybrid OSN-Robust Deepfake detector supporting clean E0-E4 ablation switches:
    - E0: Frozen ViT + frozen spatial_classifier -> spatial_mean_logit
    - E1: Frozen ViT + trainable spatial_classifier (used with OSN Aug) -> spatial_mean_logit
    - E2/E3: E1 + LightweightTemporalAdapter (mean pooling) + fixed fusion_alpha=0.5
    - E4: E3 + Temporal Attention pooling + learnable fusion_alpha
    """

    def __init__(
        self,
        model_id: str = "buildborderless/CommunityForensics-DeepfakeDet-ViT",
        unfreeze_last_block: bool = False,
        spatial_chunk_size: int = 4,
        trainable_spatial_head: bool = False,
        use_temporal_adapter: bool = True,
        use_temporal_attention: bool = False,
        use_logit_fusion: bool = True,
        learnable_fusion_alpha: bool = False,
        fusion_alpha_init: float = 0.5,
        adapter_hidden_dim: int = 192,
        adapter_dropout: float = 0.3,
        base_model: Any | None = None,
    ):
        super().__init__()
        self.model_id = model_id
        self.spatial_chunk_size = max(1, int(spatial_chunk_size))
        self.unfreeze_last_block = bool(unfreeze_last_block)
        self.trainable_spatial_head = bool(trainable_spatial_head)
        self.use_temporal_adapter = bool(use_temporal_adapter)
        self.use_temporal_attention = bool(use_temporal_attention and use_temporal_adapter)
        self.use_logit_fusion = bool(use_logit_fusion and use_temporal_adapter)
        self.learnable_fusion_alpha = bool(learnable_fusion_alpha and self.use_logit_fusion)

        if base_model is None:
            base_model = ViTForImageClassification.from_pretrained(model_id)

        self.vit = base_model.vit
        self.spatial_classifier = base_model.classifier
        self.embed_dim = int(base_model.config.hidden_size)

        # Freeze spatial ViT backbone by default
        for param in self.vit.parameters():
            param.requires_grad = False

        if self.unfreeze_last_block:
            for param in self.vit.encoder.layer[-1].parameters():
                param.requires_grad = True
            for param in self.vit.layernorm.parameters():
                param.requires_grad = True

        # Spatial head is frozen in E0 and trainable in E1-E4
        for param in self.spatial_classifier.parameters():
            param.requires_grad = self.trainable_spatial_head

        if self.use_temporal_adapter:
            self.temporal_adapter: LightweightTemporalAdapter | None = LightweightTemporalAdapter(
                embed_dim=self.embed_dim,
                hidden_dim=adapter_hidden_dim,
                dropout=adapter_dropout,
                use_temporal_attention=self.use_temporal_attention,
            )
        else:
            self.temporal_adapter = None

        if self.use_logit_fusion:
            self.fusion_alpha = nn.Parameter(
                torch.tensor(float(fusion_alpha_init)),
                requires_grad=self.learnable_fusion_alpha,
            )
        else:
            self.register_parameter("fusion_alpha", None)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], base_model: Any | None = None) -> "OSNRobustDeepfakeViT":
        """Instantiate OSNRobustDeepfakeViT from a validated config dictionary."""
        model_cfg = cfg.get("model", {})
        return cls(
            model_id=model_cfg.get("model_id", "buildborderless/CommunityForensics-DeepfakeDet-ViT"),
            unfreeze_last_block=model_cfg.get("unfreeze_last_block", False),
            spatial_chunk_size=model_cfg.get("spatial_chunk_size", 4),
            trainable_spatial_head=model_cfg.get("trainable_spatial_head", False),
            use_temporal_adapter=model_cfg.get("use_temporal_adapter", False),
            use_temporal_attention=model_cfg.get("use_temporal_attention", False),
            use_logit_fusion=model_cfg.get("use_logit_fusion", False),
            learnable_fusion_alpha=model_cfg.get("learnable_fusion_alpha", False),
            fusion_alpha_init=model_cfg.get("fusion_alpha_init", 0.5),
            adapter_hidden_dim=model_cfg.get("adapter_hidden_dim", 192),
            adapter_dropout=model_cfg.get("adapter_dropout", 0.3),
            base_model=base_model,
        )

    def extract_spatial_features(self, frames_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ViT in chunks to limit VRAM while preserving spatial head gradients when enabled."""
        features_list = []
        spatial_logits_list = []

        vit_grad = self.unfreeze_last_block and self.training
        sp_grad = (self.trainable_spatial_head or self.unfreeze_last_block) and self.training

        for i in range(0, frames_flat.size(0), self.spatial_chunk_size):
            chunk = frames_flat[i : i + self.spatial_chunk_size]
            with torch.enable_grad() if vit_grad else torch.no_grad():
                outputs = self.vit(pixel_values=chunk)
                cls_token = outputs.last_hidden_state[:, 0, :]

            with torch.enable_grad() if sp_grad else torch.no_grad():
                sp_logit = self.spatial_classifier(cls_token)

            features_list.append(cls_token)
            spatial_logits_list.append(sp_logit)

        all_features = torch.cat(features_list, dim=0)
        all_sp_logits = torch.cat(spatial_logits_list, dim=0)
        return all_features, all_sp_logits

    def forward(self, video_frames: torch.Tensor) -> dict[str, Any]:
        """
        Args:
            video_frames: Tensor of shape (B, T, C=3, H=384, W=384)
        Returns:
            dict with logit, spatial_mean_logit, spatial_video_logit,
            temporal_logit, attn_scores, and embedding.
        """
        batch_size, num_frames, channels, height, width = video_frames.shape
        frames_flat = video_frames.view(batch_size * num_frames, channels, height, width)

        cls_features, sp_logits_flat = self.extract_spatial_features(frames_flat)
        frame_features = cls_features.view(batch_size, num_frames, -1)
        frame_sp_logits = sp_logits_flat.view(batch_size, num_frames)

        # Pure E0/E1 spatial baseline logit (independent of TemporalAdapter)
        spatial_mean_logit = frame_sp_logits.mean(dim=-1, keepdim=True)

        if self.temporal_adapter is None:
            attn_scores = torch.full(
                (batch_size, num_frames),
                1.0 / max(1, num_frames),
                device=frame_features.device,
                dtype=frame_features.dtype,
            )
            video_embedding = frame_features.mean(dim=1)
            return {
                "logit": spatial_mean_logit,
                "spatial_mean_logit": spatial_mean_logit,
                "spatial_video_logit": spatial_mean_logit,
                "spatial_logit": spatial_mean_logit,  # Alias kept for backward compatibility
                "temporal_logit": None,
                "attn_scores": attn_scores,
                "embedding": video_embedding,
            }

        temporal_logit, attn_scores, video_embedding = self.temporal_adapter(frame_features)

        if self.use_temporal_attention:
            spatial_video_logit = torch.sum(frame_sp_logits * attn_scores, dim=-1, keepdim=True)
        else:
            spatial_video_logit = spatial_mean_logit

        if self.use_logit_fusion and self.fusion_alpha is not None:
            final_logit = spatial_video_logit + self.fusion_alpha * temporal_logit
        else:
            final_logit = temporal_logit

        return {
            "logit": final_logit,
            "spatial_mean_logit": spatial_mean_logit,
            "spatial_video_logit": spatial_video_logit,
            "spatial_logit": spatial_video_logit,  # Alias kept for backward compatibility
            "temporal_logit": temporal_logit,
            "attn_scores": attn_scores,
            "embedding": video_embedding,
        }

    def get_trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Collect all trainable parameters (and fixed fusion_alpha if present) for compact checkpoints."""
        state: dict[str, torch.Tensor] = {}
        full_state = self.state_dict()
        for name, param in self.named_parameters():
            if param.requires_grad or name == "fusion_alpha":
                state[name] = full_state[name].detach().cpu()
        return state

    def load_trainable_state_dict(self, checkpoint: dict[str, Any]) -> None:
        """Load weights from either unified `trainable_state_dict` or legacy checkpoint keys."""
        if "trainable_state_dict" in checkpoint:
            self.load_state_dict(checkpoint["trainable_state_dict"], strict=False)
            return
        if "model_state_dict" in checkpoint:
            self.load_state_dict(checkpoint["model_state_dict"], strict=False)
            return
        if "temporal_adapter" in checkpoint and self.temporal_adapter is not None:
            self.temporal_adapter.load_state_dict(checkpoint["temporal_adapter"], strict=False)
        if "fusion_alpha" in checkpoint and self.fusion_alpha is not None:
            self.fusion_alpha.data.copy_(checkpoint["fusion_alpha"].to(self.fusion_alpha.device))


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing OSNRobustDeepfakeViT on device: {device}")

    model = OSNRobustDeepfakeViT(
        unfreeze_last_block=False,
        spatial_chunk_size=4,
        trainable_spatial_head=True,
        use_temporal_adapter=True,
        use_temporal_attention=True,
        use_logit_fusion=True,
        learnable_fusion_alpha=True,
    ).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,} | Trainable params: {trainable_params:,}")

    dummy_video = torch.randn(2, 8, 3, 384, 384, device=device)
    outputs = model(dummy_video)
    probs = torch.sigmoid(outputs["logit"])
    print("Output logit shape:", outputs["logit"].shape)
    print("Predicted fake probs:", probs.detach().cpu().numpy().flatten())
