# Novel approach: ReXNet-200 + FFT hybrid for AI-generated image detection.
import torch
import torch.nn as nn
import timm

class FFTBranch(nn.Module):
    def __init__(self, image_size: int = 224, out_features: int = 128):
        super().__init__()

        self.image_size  = image_size
        flat_size        = image_size * image_size

        self.mlp = nn.Sequential(
            nn.Linear(flat_size, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, out_features),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convert RGB to greyscale [B, 3, H, W] → [B, H, W]
        grey = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]

        # 2D FFT → log magnitude spectrum [B, H, W]
        fft     = torch.fft.fft2(grey)
        fft     = torch.fft.fftshift(fft)
        mag     = torch.log1p(torch.abs(fft))

        # Flatten [B, H*W]
        mag_flat = mag.view(mag.size(0), -1)

        # MLP → [B, 128]
        return self.mlp(mag_flat)


class RexNet200FFT(nn.Module):
    def __init__(
        self,
        dropout_rate: float = 0.5,
        pretrained:   bool  = True,
        fft_features: int   = 128,
        image_size:   int   = 224,
    ):
        super().__init__()

        # Spatial branch: ReXNet-200 without classifier
        self.spatial = timm.create_model(
            "rexnet_200",
            pretrained   = pretrained,
            num_classes  = 0,           # removes final classifier, outputs 1280-dim
        )
        spatial_features = self.spatial.num_features  # 1280
        # Frequency branch: FFT + MLP 
        self.frequency = FFTBranch(
            image_size  = image_size,
            out_features = fft_features,
        )

        # Fusion classifier
        fusion_features = spatial_features + fft_features  # 1280 + 128 = 1408

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(fusion_features, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Spatial features [B, 1280]
        z_spatial = self.spatial(x)

        # Frequency features [B, 128]
        z_freq    = self.frequency(x)

        # Concatenate [B, 1408]
        z_fused   = torch.cat([z_spatial, z_freq], dim=1)

        # Binary logit [B, 1]
        return self.classifier(z_fused)