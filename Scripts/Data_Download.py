import kagglehub
import shutil
import os
import gdown

def download_dataset():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "Data")
    target = os.path.join(data_dir, "train_data")
    
    if os.path.exists(target) and len(os.listdir(target)) > 0:
        print("train_data already exists, skipping download.")
        return target

    print("Downloading dataset...")
    path = kagglehub.dataset_download("alessandrasala79/ai-vs-human-generated-dataset")    
    train_data_src = os.path.join(path, "train_data")
    os.makedirs(data_dir, exist_ok=True)
    if os.path.exists(target):
        shutil.rmtree(target)
    shutil.copytree(train_data_src, target)

    print(f"Dataset ready at {target}")
    return target

def download_weights():
    weights = {
        "Models/rexnet200_vanilla.pth": "https://drive.google.com/uc?id=1mTjaTaYjZniXGZlIgNP6CCeMAteqVYho",
        "Models/rexnet200_fft_final.pth": "https://drive.google.com/uc?id=1NZIMPCfwDrIN1RJd3bbBM7DcBgeCPxmp",
        "Models/rexnet200_fft_only.pth": "https://drive.google.com/uc?id=11kcB_GaglFLyPaK2_ShSyCbjZJS0J4I5",
    }
    os.makedirs("Models", exist_ok=True)
    for path, url in weights.items():
        if not os.path.exists(path):
            print(f"Downloading {path}...")
            gdown.download(url, path, quiet=False)