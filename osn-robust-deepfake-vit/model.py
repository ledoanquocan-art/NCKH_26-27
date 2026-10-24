# File: model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTForImageClassification


class QualityGuidedTemporalAdapter(nn.Module):
    """
    Mô-đun Thời gian nhẹ (Lightweight Temporal Adapter):
    Kết hợp Tích chập thời gian đa tỷ lệ (nắm bắt rung giật/flickering giữa các khung hình kề nhau)
    và Bi-GRU + Temporal Attention Pooling (tự động giảm trọng số các khung hình bị nhiễu nén nặng).
    """
    def __init__(self, embed_dim: int = 384, hidden_dim: int = 192, dropout: float = 0.3):
        super().__init__()
        
        # 1. Nhánh bắt lỗi rung giật cục bộ liên khung hình (Local Frame-to-Frame Jitter)
        # Sử dụng tích chập 1D dọc theo trục thời gian T với kernel_size=3 và 5
        self.conv_k3 = nn.Conv1d(embed_dim, hidden_dim, kernel_size=3, padding=1, groups=1)
        self.conv_k5 = nn.Conv1d(embed_dim, hidden_dim, kernel_size=5, padding=2, groups=1)
        self.bn = nn.BatchNorm1d(hidden_dim * 2)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        # 2. Nhánh mô hình hóa chuỗi toàn cục (Global Temporal Sequence Modeling)
        self.gru = nn.GRU(
            input_size=hidden_dim * 2,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0.0
        )

        # 3. Cơ chế Quality-Guided Temporal Attention Pooling
        # Tự động ước lượng trọng số tin cậy cho từng khung hình trong chuỗi T
        self.attention_weights = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # 4. Đầu phân loại đặc trưng thời gian
        self.temporal_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def forward(self, frame_features: torch.Tensor):
        """
        Args:
            frame_features: Tensor kích thước (B, T, D=384)
        Returns:
            temporal_logit: (B, 1)
            attn_scores: (B, T) - Trọng số chú ý của từng khung hình (dùng để vẽ biểu đồ báo cáo)
            video_embedding: (B, hidden_dim * 2) - Dùng cho Contrastive/Feature Alignment Loss
        """
        # Chuyển sang (B, D, T) để chạy Conv1d dọc theo trục thời gian T
        x = frame_features.transpose(1, 2)  # (B, 384, T)
        
        c3 = self.conv_k3(x)                # (B, 192, T)
        c5 = self.conv_k5(x)                # (B, 192, T)
        x_conv = torch.cat([c3, c5], dim=1) # (B, 384, T)
        x_conv = self.dropout(self.act(self.bn(x_conv)))

        # Đưa về (B, T, 384) cho mạng Bi-GRU
        x_seq = x_conv.transpose(1, 2)
        gru_out, _ = self.gru(x_seq)        # (B, T, 384)

        # Kết nối tắt (Residual connection) với đặc trưng gốc của ViT
        enhanced_seq = gru_out + frame_features  # (B, T, 384)

        # Tính điểm Attention cho từng khung hình
        attn_logits = self.attention_weights(enhanced_seq).squeeze(-1)  # (B, T)
        attn_scores = F.softmax(attn_logits, dim=-1)                    # (B, T)

        # Tổng hợp chuỗi đặc trưng theo trọng số Attention
        video_embedding = torch.bmm(attn_scores.unsqueeze(1), enhanced_seq).squeeze(1)  # (B, 384)

        # Dự đoán logit từ nhánh thời gian
        temporal_logit = self.temporal_head(video_embedding)  # (B, 1)

        return temporal_logit, attn_scores, video_embedding


class OSNRobustDeepfakeViT(nn.Module):
    """
    Kiến trúc lai: CommunityForensics-DeepfakeDet-ViT (Frozen Backbone) 
    + Quality-Guided Temporal Residual Adapter.
    """
    def __init__(
        self,
        model_id: str = "buildborderless/CommunityForensics-DeepfakeDet-ViT",
        unfreeze_last_block: bool = False,
        spatial_chunk_size: int = 8
    ):
        super().__init__()
        self.spatial_chunk_size = spatial_chunk_size

        # Tải mô hình gốc từ Hugging Face
        base_model = ViTForImageClassification.from_pretrained(model_id)
        self.vit = base_model.vit
        self.spatial_classifier = base_model.classifier  # Linear(384 -> 1) đã huấn luyện sẵn
        embed_dim = base_model.config.hidden_size        # 384

        # Đóng băng toàn bộ mạng ViT cơ sở để tiết kiệm VRAM và giữ tri thức 4.803 bộ sinh
        for param in self.vit.parameters():
            param.requires_grad = False
        for param in self.spatial_classifier.parameters():
            param.requires_grad = False

        # Tùy chọn mở khóa khối Transformer cuối cùng (Layer 11) nếu muốn tinh chỉnh nhẹ
        self.unfreeze_last_block = unfreeze_last_block
        if unfreeze_last_block:
            for param in self.vit.encoder.layer[-1].parameters():
                param.requires_grad = True
            for param in self.vit.layernorm.parameters():
                param.requires_grad = True

        # Khởi tạo nhánh Thời gian nhẹ
        self.temporal_adapter = QualityGuidedTemporalAdapter(embed_dim=embed_dim)

        # Hệ số cổng dung hợp học được (Learnable Residual Gate)
        # Khởi tạo bằng 0.5 để kết hợp cân bằng giữa Không gian và Thời gian
        self.fusion_alpha = nn.Parameter(torch.tensor(0.5))

    def extract_spatial_features(self, frames_flat: torch.Tensor):
        """
        Chạy ViT theo từng cụm khung hình nhỏ (chunk) để tránh tràn VRAM 8GB.
        """
        features_list = []
        spatial_logits_list = []

        grad_ctx = torch.enable_grad() if (self.unfreeze_last_block and self.training) else torch.no_grad()
        with grad_ctx:
            for i in range(0, frames_flat.size(0), self.spatial_chunk_size):
                chunk = frames_flat[i : i + self.spatial_chunk_size]
                outputs = self.vit(pixel_values=chunk)
                cls_token = outputs.last_hidden_state[:, 0, :]  # Vector [CLS] (chunk_size, 384)
                sp_logit = self.spatial_classifier(cls_token)   # (chunk_size, 1)
                
                features_list.append(cls_token)
                spatial_logits_list.append(sp_logit)

        all_features = torch.cat(features_list, dim=0)
        all_sp_logits = torch.cat(spatial_logits_list, dim=0)
        return all_features, all_sp_logits

    def forward(self, video_frames: torch.Tensor):
        """
        Args:
            video_frames: Tensor (B, T, C=3, H=384, W=384)
        Returns:
            dict chứa final_logit, spatial_logit, temporal_logit, frame_attentions, embedding
        """
        B, T, C, H, W = video_frames.shape
        frames_flat = video_frames.view(B * T, C, H, W)

        # 1. Trích xuất đặc trưng không gian từ từng khung hình
        cls_features, sp_logits_flat = self.extract_spatial_features(frames_flat)

        # Đưa về lại chiều chuỗi thời gian (B, T, 384) và (B, T, 1)
        frame_features = cls_features.view(B, T, -1)
        frame_sp_logits = sp_logits_flat.view(B, T)

        # 2. Đưa chuỗi đặc trưng qua nhánh Thời gian
        temporal_logit, attn_scores, video_embedding = self.temporal_adapter(frame_features)

        # 3. Tính logit không gian có trọng số chú ý (Weighted Spatial Prior)
        spatial_video_logit = torch.sum(frame_sp_logits * attn_scores, dim=-1, keepdim=True)

        # 4. Dung hợp Không gian + Thời gian
        final_logit = spatial_video_logit + self.fusion_alpha * temporal_logit

        return {
            "logit": final_logit,                 # (B, 1) - Dùng để tính BCE Loss và xác suất cuối
            "spatial_logit": spatial_video_logit, # (B, 1)
            "temporal_logit": temporal_logit,     # (B, 1)
            "attn_scores": attn_scores,           # (B, T)
            "embedding": video_embedding          # (B, 384)
        }


# Kiểm thử nhanh kiến trúc (Chạy trực tiếp: python model.py)
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Đang kiểm thử mô hình trên thiết bị: {device}")

    model = OSNRobustDeepfakeViT(unfreeze_last_block=False, spatial_chunk_size=8).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Tổng tham số: {total_params:,} | Tham số cần huấn luyện (Adapter): {trainable_params:,}")

    # Giả lập 2 video, mỗi video 8 khung hình 384x384
    dummy_video = torch.randn(2, 8, 3, 384, 384, device=device)
    outputs = model(dummy_video)
    probs = torch.sigmoid(outputs["logit"])
    print("Kích thước Logit đầu ra:", outputs["logit"].shape)
    print("Xác suất Deepfake dự đoán:", probs.detach().cpu().numpy().flatten())