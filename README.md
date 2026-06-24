# AI vs Human Image Detection
**ELEC0135 Applied Machine Learning Systems II**
Student Number: 25034702
GitHub: https://github.com/UCL-ELEC0135/new-assignment-jraja13

---

## Overview

This project investigates the robustness of AI-generated image detection under real-world JPEG compression. 4 baseline models are compared: SimpleCNN, Resnet-50, Rexnet-200, Densenet-121. Rexnet is chosen as the best one and then we did a ablation to find the best learning rate and dropout. Finally, three architectures are evaluated: a vanilla ReXNet-200 baseline, a novel FFT-ReXNet dual-branch hybrid, and an FFT-only ablation model. Performance is reported as bootstrap F1 (mean ± std, N=1000) across four compression regimes.

---

## Running the Code

```bash
conda env create -f environment.yml
conda activate amls2
python main.py
```

`main.py` is the single entry point. It will:
1. Load and validate the training CSV
2. Prepare stratified train/val/test splits
3. Load saved model checkpoints from `Models/`
4. Evaluate each model under four JPEG compression conditions
5. Report bootstrap F1 scores and save results to `Plots/bootstrap_f1_results.xlsx`

**No retraining is triggered** as long as the `.pth` checkpoints are present in `Models/`. If a checkpoint is missing, that model is skipped with a warning.

---

## Repository Structure

```
.
├── main.py                        # Entry point
├── environment.yml
├── Scripts/
│   ├── Data_Acquisition.py        # CSV loading and validation
│   ├── Data_Preparation.py        # Stratified splits and DataLoaders
│   ├── Data_Compression.py        # JPEG compression and augmentation transforms
│   ├── Model_Building.py          # ReXNet-200 (vanilla)
│   ├── Model_Building_Rexnet_FFT.py  # FFT-ReXNet hybrid
│   ├── Model_Building_FFT_only.py    # FFT-only ablation
│   ├── Model_Validation.py        # Training loop and metric recording
│   └── GradCAM.py                 # Grad-CAM visualisation
├── Models/
│   ├── rexnet200_vanilla.pth
│   ├── rexnet200_fft_final.pth
│   └── rexnet200_fft_only.pth
├── Data/
│   ├── train.csv                  # Labels and image path mappings
│   ├── train_data/                # All training images
│   └── processed/                 # Auto-generated train/val/test splits
└── Plots/                         # Generated gradcam figures and results
```

---

## Note on Script Coverage

Several scripts (`Model_Validation.py`, `GradCAM.py`) are not directly invoked during the autograder evaluation run, as they were used during the training and analysis phase which has already been completed. The saved checkpoints in `Models/` are the output of that training phase. All experimental results in the report are reproducible by re-enabling training (by removing the relevant `.pth` file) and re-running `main.py`.

---

## Data

Dataset: [Detect AI vs Human-Generated Images](https://www.kaggle.com/competitions/detect-ai-vs-human-generated-images) (Kaggle, 2025).
Place the downloaded data under `Data/` with `train.csv` and `train_data/` as provided by the competition.

---

## Dependencies

See `environment.yml`. 

Key packages: 
torch
torchvision
timm
numpy
pandas
pillow
scikit-learn
kagglehub
openpyxl
matplotlib