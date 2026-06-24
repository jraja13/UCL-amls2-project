import io
import logging
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

logger    = logging.getLogger(__name__)
IMAGE_SIZE    = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class RandomJPEGCompression:
    def __init__(self, quality_min: int = 10, quality_max: int = 40):
        self.quality_min = quality_min
        self.quality_max = quality_max

    def __call__(self, img: Image.Image) -> Image.Image:
        quality = int(np.random.uniform(self.quality_min, self.quality_max))
        buffer  = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


class RandomGaussianNoise:
    def __init__(self, std: float = 0.02):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.clamp(tensor + torch.randn_like(tensor) * self.std, 0.0, 1.0)


def get_transforms(mode: str = "clean", split: str = "train", quality_min: int = None, quality_max: int = None) -> transforms.Compose:
    pipeline = []

    # Apply compression to ALL splits when mode=compressed
    if mode == "compressed":
        pipeline.append(RandomJPEGCompression(quality_min=quality_min, quality_max=quality_max))

    pipeline.append(transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)))

    if split == "train":
        pipeline.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ])

    pipeline.append(transforms.ToTensor())

    if mode == "compressed" and split == "train":
        pipeline.append(RandomGaussianNoise(std=0.02))

    pipeline.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(pipeline)