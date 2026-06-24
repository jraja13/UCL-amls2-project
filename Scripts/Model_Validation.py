import os
import logging
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score

logger   = logging.getLogger(__name__)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED     = 42

def record_metrics(model, loader, criterion, device) -> dict:
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels_dev = labels.float().unsqueeze(1).to(device)
            logits     = model(images)
            total_loss += criterion(logits, labels_dev).item()
            preds = (torch.sigmoid(logits) >= 0.5).long().squeeze(1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return {
        "val_loss":  total_loss / len(loader),
        "accuracy":  (y_true == y_pred).mean(),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
    }

def save_to_excel(history: list[dict], model_name: str):
    try:
        import pandas as pd
        plots_dir = os.path.join(BASE_DIR, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        path = os.path.join(plots_dir, f"{model_name}_metrics.xlsx")
        pd.DataFrame(history).to_excel(path, index=False)
        logger.info(f"Metrics saved → {path}")
    except ImportError:
        logger.warning("openpyxl not installed — skipping Excel export. Run: pip install openpyxl")

def train_model(model,train_loader,val_loader,model_name:    str   = "model",num_epochs:    int   = 10,learning_rate: float = 1e-3,) -> tuple[nn.Module, list[dict]]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history                   = []
    best_val_loss, best_state = float("inf"), None

    print(f"\n{'='*75}")
    print(f"  Model  : {model_name}")
    print(f"  Device : {device}")
    print(f"  Epochs : {num_epochs}  |  LR: {learning_rate}")
    print(f"{'='*75}")
    print(f"  {'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>8} | {'Acc':>6} | {'F1':>6} | {'Prec':>6} | {'Recall':>6}")
    print(f"  {'-'*65}")

    for epoch in range(1, num_epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Validate
        metrics = record_metrics(model, val_loader, criterion, device)
        scheduler.step()

        flag = " ✓" if metrics["val_loss"] < best_val_loss else ""

        print(f"  {epoch:>5} | {train_loss:>10.4f} | {metrics['val_loss']:>8.4f} | "
              f"{metrics['accuracy']:>6.4f} | {metrics['f1']:>6.4f} | "
              f"{metrics['precision']:>6.4f} | {metrics['recall']:>6.4f}{flag}")

        epoch_record = {"epoch": epoch, "train_loss": train_loss, **metrics}
        history.append(epoch_record)

        if metrics["val_loss"] < best_val_loss:
            best_val_loss = metrics["val_loss"]
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}

    print(f"{'='*75}\n")

    model.load_state_dict(best_state)
    save_to_excel(history, model_name)

    return model, history