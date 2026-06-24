import os
import logging
import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, "Data")
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")


def load_data() -> pd.DataFrame:
    if not os.path.exists(TRAIN_CSV):
        raise FileNotFoundError(f"train.csv not found at {TRAIN_CSV}")

    df = pd.read_csv(TRAIN_CSV)
    assert {"file_name", "label"}.issubset(df.columns), "Missing columns: file_name, label"
    assert set(df["label"].unique()).issubset({0, 1}), "Labels must be 0 or 1"
    assert df[["file_name", "label"]].isnull().sum().sum() == 0, "Null values found"

    logger.info(f"Loaded {len(df)} rows | {df['label'].value_counts().to_dict()}")
    return df