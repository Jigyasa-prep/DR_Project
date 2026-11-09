import torch
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import RetinalDataset
from model import DRModel

# Paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

TEST_CSV = PROJECT_DIR / "data" / "processed" / "test.csv"
CHECKPOINT = PROJECT_DIR / "models" / "best_model_finetuned.pth"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Configuration
DEVICE = torch.device("cpu")
BATCH_SIZE = 4

# Load test dataset
test_dataset = RetinalDataset(
    TEST_CSV,
    image_size=224,
    is_training=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Load trained model
model = DRModel(num_classes=5)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

# Predictions
all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())

# Calculate accuracy
accuracy = accuracy_score(all_labels, all_predictions)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:\n")

report = classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1, 2, 3, 4],
    target_names=[
        "No DR",
        "Mild",
        "Moderate",
        "Severe",
        "Proliferative DR"
    ],
    zero_division=0
)

print(report)

# Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1, 2, 3, 4]
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No DR", "Mild", "Moderate", "Severe", "Proliferative"],
    yticklabels=["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
)

plt.xlabel("Predicted Grade")
plt.ylabel("Actual Grade")
plt.title("Diabetic Retinopathy Confusion Matrix")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300
)

print("\nConfusion matrix saved in results/confusion_matrix.png")