import os
import torch
from Scripts.Model_Building             import RexNet200
from Scripts.Model_Building_Rexnet_FFT  import RexNet200FFT
from Scripts.Model_Building_FFT_only    import FFTOnlyModel

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "Models")

# Registry: name -> (class, kwargs, pth_filename, gradcam_type)
MODEL_REGISTRY = {
    "vanilla": {
        "class":    RexNet200,
        "kwargs":   {"dropout_rate": 0.5, "pretrained": False},
        "pth":      "rexnet200_vanilla.pth",
        "gradcam":  "vanilla",
    },
    "rex_fft": {
        "class":    RexNet200FFT,
        "kwargs":   {"dropout_rate": 0.5, "pretrained": False},
        "pth":      "rexnet200_fft_final.pth",
        "gradcam":  "rexnet200_fft",
    },
    "fft_only": {
        "class":    FFTOnlyModel,
        "kwargs":   {"image_size": 224, "dropout_rate": 0.5},
        "pth":      "fft_only.pth",
        "gradcam":  None,
    },
}

def load_model(model_key: str, device: torch.device) -> torch.nn.Module:
    cfg   = MODEL_REGISTRY[model_key]
    path  = os.path.join(MODELS_DIR, cfg["pth"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    model = cfg["class"](**cfg["kwargs"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model.to(device)