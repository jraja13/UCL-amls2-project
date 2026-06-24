import torch
import torch.nn as nn
import timm

class RexNet200(nn.Module):
    def __init__(self, dropout_rate: float = 0.5, pretrained: bool = True):
        super().__init__()
        self.base       = timm.create_model("rexnet_200", pretrained=pretrained)
        in_features     = self.base.head.fc.in_features
        self.base.head.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)