import torch
import torch.nn as nn
import torch.nn.functional as F

class FFTOnlyModel(nn.Module):
    def __init__(self, image_size: int = 224, dropout_rate: float = 0.5):
        super().__init__()

        self.frequency = FFTBranch(image_size=image_size, out_features=128)
        
        # FIXED CLASSIFIER - uses BCEWithLogitsLoss compatible output
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 1),  # Raw logits, NO sigmoid
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_freq = self.frequency(x)
        logits = self.classifier(z_freq)  # Raw logits for BCEWithLogitsLoss
        return logits

class FFTBranch(nn.Module):
    def __init__(self, image_size: int = 224, out_features: int = 128):
        super().__init__()
        self.image_size = image_size
        flat_size = image_size * image_size

        self.mlp = nn.Sequential(
            nn.Linear(flat_size, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),  # Lower dropout
            nn.Linear(512, out_features),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        
        # Grayscale
        grey = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        
        # FFT + magnitude (CRITICAL: use rfft2 for real input → real output)
        fft = torch.fft.rfft2(grey)  # [B, H, W//2+1] COMPLEX
        mag = torch.log1p(torch.abs(fft))  # [B, H, W//2+1] REAL
        
        # Pad to square for consistent flattening
        pad_w = self.image_size - mag.size(-1)
        mag = F.pad(mag, (0, pad_w), mode='constant', value=0)
        
        # **CRITICAL FIXES:**
        # 1. Global normalization across batch
        mag = (mag - mag.mean()) / (mag.std() + 1e-8)
        # 2. Clip extreme values
        mag = torch.clamp(mag, -3, 3)
        
        # Flatten
        mag_flat = mag.view(B, -1)
        
        return self.mlp(mag_flat)