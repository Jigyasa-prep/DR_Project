import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from dataset import RetinalDataset
from model import DRModel


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_CSV = PROJECT_DIR / "data" / "processed" / "train.csv"
VAL_CSV = PROJECT_DIR / "data" / "processed" / "val.csv"

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Configuration
IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 0.0001

DEVICE = torch.device("cpu")

print("Using device:", DEVICE)


# Load datasets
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


# Calculate class weights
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

print("Class weights:", class_weights)


# Initialize model
model = DRModel(num_classes=5).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# Best validation loss
best_val_loss = float("inf")

best_model_path = MODEL_DIR / "best_model.pth"


# Training loop
for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    train_predictions = []
    train_labels = []

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        train_predictions.extend(predictions.tolist())
        train_labels.extend(labels.tolist())

        if (batch_idx + 1) % 100 == 0:

            print(
                f"Batch {batch_idx + 1}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    train_loss = running_loss / len(train_loader)

    train_accuracy = accuracy_score(
        train_labels,
        train_predictions
    )

    train_f1 = f1_score(
        train_labels,
        train_predictions,
        average="macro",
        zero_division=0
    )


    # Validation
    model.eval()

    val_loss = 0.0
    val_predictions = []
    val_labels = []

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
        val_labels,
        val_predictions
    )

    val_f1 = f1_score(
        val_labels,
        val_predictions,
        average="macro",
        zero_division=0
    )


    # Print results
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Training Macro F1: {train_f1:.4f}")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Macro F1: {val_f1:.4f}")


    # Save only the best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_accuracy": val_accuracy,
                "val_loss": val_loss,
                "val_macro_f1": val_f1
            },
            best_model_path
        )

        print("Best model checkpoint saved!")


print("\nTraining completed!")
print("Best model saved at:", best_model_path) 
