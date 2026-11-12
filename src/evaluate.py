
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from dataset import RetinalDataset
from model import DRModel


# ---------------- PATHS ----------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

VAL_CSV = PROJECT_DIR / "data" / "processed" / "val.csv"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")
BATCH_SIZE = 4

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

# Compare both models
CHECKPOINTS = {
    "Old Model": MODEL_DIR / "best_model_finetuned.pth",
    "New Model": MODEL_DIR / "best_model_improved.pth"
}


# ---------------- VALIDATION DATASET ----------------

val_dataset = RetinalDataset(
    VAL_CSV,
    image_size=224,
    is_training=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ---------------- EVALUATION FUNCTION ----------------

def evaluate_model(model_name, checkpoint_path):

    print("\n" + "=" * 50)
    print("Evaluating:", model_name)
    print("=" * 50)

    if not checkpoint_path.exists():
        print("Checkpoint not found:", checkpoint_path)
        return None

    model = DRModel(num_classes=5)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    accuracy = accuracy_score(all_labels, all_predictions)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    print("Validation Accuracy:", round(accuracy * 100, 2), "%")
    print("Validation Macro F1:", round(macro_f1, 4))

    print("\nClassification Report:\n")

    report = classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3, 4],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print(report)

 # Save separate confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3, 4]
    )

    print("\nConfusion Matrix:")
    print(cm)

    safe_name = model_name.lower().replace(" ", "_")

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.xlabel("Predicted Grade")
    plt.ylabel("Actual Grade")
    plt.title(f"{model_name} - Validation Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{safe_name}_validation_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("Confusion matrix saved.")

    return {
        "Model": model_name,
        "Validation Accuracy (%)": round(accuracy * 100, 2),
        "Validation Macro F1": round(macro_f1, 4)
    }


# ---------------- COMPARE MODELS ----------------

results = []

for model_name, checkpoint_path in CHECKPOINTS.items():

    result = evaluate_model(model_name, checkpoint_path)

    if result is not None:
        results.append(result)


# ---------------- SAVE COMPARISON ----------------

if results:

    comparison = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    comparison.to_csv(
        RESULTS_DIR / "model_comparison_validation.csv",
        index=False
    )

    print("\nComparison saved in results/model_comparison_validation.csv")

else:
    print("No model was evaluated.")
