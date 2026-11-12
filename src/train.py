
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd

from dataset import RetinalDataset
from model import DRModel


# ---------------- PROJECT SETTINGS ----------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_CSV = PROJECT_DIR / "data" / "processed" / "train.csv"
VAL_CSV = PROJECT_DIR / "data" / "processed" / "val.csv"

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 10

BACKBONE_LR = 0.000003
HEAD_LR = 0.00003

DEVICE = torch.device("cpu")
INITIAL_MODEL_PATH = MODEL_DIR / "best_model_finetuned.pth"
BEST_MODEL_PATH = MODEL_DIR / "best_model_augmented.pth"
HISTORY_PATH = PROJECT_DIR / "results" / "augmented_training_history.csv"

print("Using device:", DEVICE)


# ---------------- DATASETS ----------------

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


# ---------------- CLASS WEIGHTS ----------------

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


# ---------------- MODEL ----------------

model = DRModel(num_classes=5).to(DEVICE)
if not INITIAL_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Previous model not found: {INITIAL_MODEL_PATH}"
    )

checkpoint = torch.load(
    INITIAL_MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])

print("Previous fine-tuned model loaded successfully!")

# Separate classification head and backbone parameters
classifier = model.model.get_classifier()
head_parameters = list(classifier.parameters())

head_parameter_ids = {
    id(parameter) for parameter in head_parameters
}

backbone_parameters = [
    parameter
    for parameter in model.parameters()
    if id(parameter) not in head_parameter_ids
]

optimizer = torch.optim.AdamW(
    [
        {
            "params": backbone_parameters,
            "lr": BACKBONE_LR
        },
        {
            "params": head_parameters,
            "lr": HEAD_LR
        }
    ],
    weight_decay=0.01
)

criterion = nn.CrossEntropyLoss(weight=class_weights)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=1
)


# ---------------- TRAINING ----------------

best_val_f1 = -1.0
early_stopping_patience = 3
epochs_without_improvement = 0

history = []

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
                f"Training batch {batch_idx + 1}/"
                f"{len(train_loader)} | Loss: {loss.item():.4f}"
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


    # ---------------- VALIDATION ----------------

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


    # ---------------- EPOCH RESULTS ----------------

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Train Macro F1: {train_f1:.4f}")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Macro F1: {val_f1:.4f}")

    current_backbone_lr = optimizer.param_groups[0]["lr"]
    current_head_lr = optimizer.param_groups[1]["lr"]

    print("Backbone LR:", current_backbone_lr)
    print("Head LR:", current_head_lr)


    # ---------------- SAVE TRAINING HISTORY ----------------

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "train_macro_f1": train_f1,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_macro_f1": val_f1
    })

    HISTORY_PATH.parent.mkdir(exist_ok=True)

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False
    )


    # ---------------- SAVE BEST MODEL ----------------

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1
        epochs_without_improvement = 0

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_f1,
                "val_loss": val_loss
            },
            BEST_MODEL_PATH
        )

        print("Best improved model saved!")

    else:

        epochs_without_improvement += 1
        print(
            "No validation Macro F1 improvement:",
            epochs_without_improvement
        )


    # Scheduler updates using validation Macro F1
    scheduler.step(val_f1)


    # ---------------- EARLY STOPPING ----------------

    if epochs_without_improvement >= early_stopping_patience:

        print("\nEarly stopping triggered.")
        break


print("\nTraining completed!")
print("Best Validation Macro F1:", best_val_f1)
print("New model saved at:", BEST_MODEL_PATH)
print("Training history saved at:", HISTORY_PATH)
