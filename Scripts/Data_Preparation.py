import os
import logging
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from Scripts.Data_Compression import get_transforms

logger = logging.getLogger(__name__)

BASE_DIR          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR          = os.path.join(BASE_DIR, "Data")
PROCESSED_DIR     = os.path.join(BASE_DIR, "data", "processed")
SEED              = 42
SAMPLES_PER_CLASS = 5000
BATCH_SIZE        = 32

class AIImageDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df        = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        image = Image.open(os.path.join(DATA_DIR, row["file_name"])).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(row["label"])

def prepare_loaders(df: pd.DataFrame, mode: str = "clean", batch_size: int = BATCH_SIZE, quality_min: int = None, quality_max: int = None):
    # Subsample
    df = pd.concat([
        df[df["label"] == 0].sample(n=min(SAMPLES_PER_CLASS, (df["label"]==0).sum()), random_state=SEED),
        df[df["label"] == 1].sample(n=min(SAMPLES_PER_CLASS, (df["label"]==1).sum()), random_state=SEED),
    ]).reset_index(drop=True)
    logger.info(f"Subsampled: {df['label'].value_counts().to_dict()}")

    # Split
    train_df, temp  = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val_df, test_df = train_test_split(temp, test_size=0.50, stratify=temp["label"], random_state=SEED)
    logger.info(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    train_df.to_csv(os.path.join(PROCESSED_DIR, "train_split.csv"), index=False)
    val_df.to_csv(os.path.join(PROCESSED_DIR,   "val_split.csv"),   index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR,  "test_split.csv"),  index=False)

    make_loader = lambda d, s: DataLoader(
        AIImageDataset(d, get_transforms(mode=mode, split=s, quality_min=quality_min, quality_max=quality_max)),
        batch_size=batch_size, shuffle=(s == "train"), num_workers=0)
    
    return make_loader(train_df, "train"), make_loader(val_df, "val"), make_loader(test_df, "test")