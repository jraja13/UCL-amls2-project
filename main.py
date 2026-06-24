import os
import logging
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from Scripts.Data_Acquisition          import load_data
from Scripts.Data_Preparation          import prepare_loaders
from Scripts.Model_Building            import RexNet200
from Scripts.Model_Building_Rexnet_FFT import RexNet200FFT
from Scripts.Model_Building_FFT_only   import FFTOnlyModel
from Scripts.Data_Download             import download_dataset
from Scripts.GradCAM                   import run_gradcam
from Scripts.Data_Download             import download_weights  

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Config
SEED        = 42
N_BOOTSTRAP = 1000
BATCH_SIZE  = 32
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, "Models")

torch.manual_seed(SEED)
np.random.seed(SEED)

download_dataset()
download_weights()

# (model_label, pth_filename, model_class, model_kwargs)
MODELS = [
    ("ReXNet-200 (vanilla)", "rexnet200_vanilla.pth",   RexNet200,    {"dropout_rate": 0.5, "pretrained": False}),
    ("FFT-ReXNet (hybrid)",  "rexnet200_fft_final.pth", RexNet200FFT, {"dropout_rate": 0.5, "pretrained": False}),
    ("FFT-Only",             "rexnet200_fft_only.pth",  FFTOnlyModel, {"image_size": 224, "dropout_rate": 0.5}),
]

# (compression label, mode, quality_min, quality_max)
COMPRESSIONS = [
    ("Clean", "clean",      None, None),
    ("60-90", "compressed", 60,   90),
    ("40-60", "compressed", 40,   60),
    ("10-40", "compressed", 10,   40),
]

def get_predictions(model, loader, device):
    model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for images, labels in loader:
            probs = torch.sigmoid(model(images.to(device))).squeeze(1)
            y_prob.extend(probs.cpu().numpy())
            y_true.extend(labels.numpy())
    return np.array(y_true), np.array(y_prob)

def bootstrap_f1(y_true, y_prob, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        idx   = rng.integers(0, len(y_true), size=len(y_true))
        yt    = y_true[idx]
        ypred = (y_prob[idx] >= 0.5).astype(int)
        if len(np.unique(yt)) < 2:
            continue
        scores.append(f1_score(yt, ypred, zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))

# main function
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device} | Bootstrap N={N_BOOTSTRAP}")
    
    df = load_data()
    _, _, test_loader = prepare_loaders(df, mode="clean", batch_size=BATCH_SIZE)
    rows = []

    for model_label, pth_file, ModelClass, model_kwargs in MODELS:
        pth_path = os.path.join(MODELS_DIR, pth_file)
        if not os.path.exists(pth_path):
            logger.warning(f"Checkpoint not found, skipping: {pth_path}")
            continue

        logger.info(f"\nLoading: {model_label}")
        model = ModelClass(**model_kwargs)
        model.load_state_dict(torch.load(pth_path, map_location="cpu", weights_only=False))
        model = model.to(device)

        row = {"Model": model_label}

        for comp_label, mode, qmin, qmax in COMPRESSIONS:
            logger.info(f"  Evaluating: {comp_label}")
            _, _, test_loader = prepare_loaders(
                df, mode=mode, batch_size=BATCH_SIZE,
                quality_min=qmin, quality_max=qmax
            )
            y_true, y_prob = get_predictions(model, test_loader, device)
            mean, std = bootstrap_f1(y_true, y_prob, n=N_BOOTSTRAP, seed=SEED)
            row[comp_label] = f"{mean:.4f} ± {std:.4f}"
            logger.info(f"    F1: {mean:.4f} ± {std:.4f}")

        rows.append(row)

    # Print table 
    print(f"\n{'='*80}")
    print(f"  Bootstrap F1 Score (mean ± std, N={N_BOOTSTRAP})")
    print(f"  {'Model':<25} {'Clean':>18} {'60-90':>18} {'40-60':>18} {'10-40':>18}")
    print(f"  {'-'*78}")
    for row in rows:
        print(f"  {row['Model']:<25} {row['Clean']:>18} {row['60-90']:>18} "
              f"{row['40-60']:>18} {row['10-40']:>18}")
    print(f"{'='*80}\n")

    # GradCAM 
    vanilla_model = RexNet200(dropout_rate=0.5, pretrained=False)
    vanilla_model.load_state_dict(torch.load(
    os.path.join(MODELS_DIR, "rexnet200_vanilla.pth"), map_location="cpu", weights_only=True))
    vanilla_model = vanilla_model.to(device)
    run_gradcam(vanilla_model, test_loader, "vanilla", device)

    # Save to Excel
    plots_dir = os.path.join(BASE_DIR, "Plots")
    os.makedirs(plots_dir, exist_ok=True)
    out_path = os.path.join(plots_dir, "bootstrap_f1_results.xlsx")
    pd.DataFrame(rows).to_excel(out_path, index=False)
    logger.info(f"Results saved → {out_path}")

if __name__ == "__main__":
    main()