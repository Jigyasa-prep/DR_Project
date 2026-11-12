
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from pathlib import Path
import pandas as pd

from dataset import RetinalDataset
from baseline_cnn import BaselineCNN


# Project settings
PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_CSV = PROJECT_DIR / "data" / "processed" / "train.csv"
VAL_CSV = PROJECT_DIR / "data" / "processed" / "val.csv"

MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "baseline_cnn.pth"
HISTORY_PATH = RESULTS_DIR / "baseline_cnn_history.csv"

IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

print("Using device:", DEVICE)


# Datasets
train_dataset = RetinalDataset(
    TRAIN_CSV,
    image_size=IMAGE_SIZE,
    is_training=True
)

val_dataset = RetinalDataset(
    VAL_CSV,
    image_size=IMAGE_SIZE,
    is_training=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# Class weights
class_counts = (
    train_dataset.data["diagnosis"]
    .value_counts()
    .sort_index()
    .values
)

class_weights = len(train_dataset) / (
    5 * torch.tensor(class_counts, dtype=torch.float32)
)

class_weights = class_weights.to(DEVICE)


# Model
model = BaselineCNN(num_classes=5).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


# Training
best_val_f1 = -1.0
patience = 4
no_improvement = 0
history = []

for epoch in range(EPOCHS):

    model.train()

    train_predictions = []
    train_labels = []
    train_loss = 0.0

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        train_predictions.extend(predictions.tolist())
        train_labels.extend(labels.tolist())

    train_loss /= len(train_loader)

    train_accuracy = accuracy_score(
        train_labels, train_predictions
    )

    train_f1 = f1_score(
        train_labels,
        train_predictions,
        average="macro",
        zero_division=0
    )


    # Validation
    model.eval()

    val_predictions = []
    val_labels = []
    val_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            val_predictions.extend(predictions.tolist())
            val_labels.extend(labels.tolist())

    val_loss /= len(val_loader)

    val_accuracy = accuracy_score(
        val_labels, val_predictions
    )

    val_f1 = f1_score(
        val_labels,
        val_predictions,
        average="macro",
        zero_division=0
    )


    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Train Macro F1: {train_f1:.4f}")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Macro F1: {val_f1:.4f}")


    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "train_macro_f1": train_f1,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_macro_f1": val_f1
    })

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False
    )


    # Save best model using validation Macro F1
    if val_f1 > best_val_f1:

        best_val_f1 = val_f1
        no_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_f1,
                "epoch": epoch + 1
            },
            BEST_MODEL_PATH
        )

        print("Best Baseline CNN saved!")

    else:
        no_improvement += 1
        print("No improvement:", no_improvement)

    scheduler.step(val_f1)

    if no_improvement >= patience:
        print("Early stopping triggered.")
        break


print("\nBaseline CNN training completed!")
print("Best Validation Macro F1:", best_val_f1)
print("Model saved:", BEST_MODEL_PATH)
print("History saved:", HISTORY_PATH)
