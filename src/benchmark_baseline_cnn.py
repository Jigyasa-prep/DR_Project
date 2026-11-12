
import sys
import time
import torch
import psutil
import pandas as pd

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR / "src"))

from dataset import RetinalDataset
from baseline_cnn import BaselineCNN


# Settings
DEVICE = torch.device("cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 1

MODEL_PATH = PROJECT_DIR / "models" / "baseline_cnn.pth"
TEST_CSV = PROJECT_DIR / "data" / "processed" / "test.csv"

print("Device:", DEVICE)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")


# Load test dataset
test_dataset = RetinalDataset(
    TEST_CSV,
    image_size=IMAGE_SIZE,
    is_training=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test images:", len(test_dataset))


# Load Baseline CNN
model = BaselineCNN(num_classes=5).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Baseline CNN model loaded successfully!")


# Model file size
model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)


# Warm-up
dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)

with torch.no_grad():
    for _ in range(5):
        model(dummy_input)


# Measure memory and inference time
process = psutil.Process()

memory_before = process.memory_info().rss / (1024 * 1024)

predictions = []
true_labels = []
latencies = []

with torch.no_grad():

    for index, (images, labels) in enumerate(test_loader):

        images = images.to(DEVICE)

        start_time = time.perf_counter()
        outputs = model(images)
        end_time = time.perf_counter()

        latency_ms = (end_time - start_time) * 1000
        latencies.append(latency_ms)

        predicted = outputs.argmax(dim=1)

        predictions.extend(predicted.tolist())
        true_labels.extend(labels.tolist())

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{len(test_loader)} images")


memory_after = process.memory_info().rss / (1024 * 1024)

memory_change_mb = max(0, memory_after - memory_before)


# Calculate metrics
accuracy = accuracy_score(true_labels, predictions)

macro_f1 = f1_score(
    true_labels,
    predictions,
    average="macro",
    zero_division=0
)

qwk = cohen_kappa_score(
    true_labels,
    predictions,
    weights="quadratic"
)

average_latency = sum(latencies) / len(latencies)


# Display results
print("\n========== BASELINE CNN RESULTS ==========")

print(f"Model Size: {model_size_mb:.2f} MB")
print(f"Process Memory Change: {memory_change_mb:.2f} MB")
print(f"Average Latency: {average_latency:.2f} ms/image")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Macro F1: {macro_f1:.4f}")
print(f"Quadratic Weighted Kappa: {qwk:.4f}")


# Save results
results = pd.DataFrame([{
    "Model": "Baseline CNN",
    "Model_Size_MB": model_size_mb,
    "Process_Memory_Change_MB": memory_change_mb,
    "Latency_ms": average_latency,
    "Accuracy": accuracy,
    "Macro_F1": macro_f1,
    "QWK": qwk
}])

results_path = PROJECT_DIR / "results" / "benchmark_baseline_cnn.csv"
results_path.parent.mkdir(exist_ok=True)

results.to_csv(results_path, index=False)

print("\nResults saved to:", results_path)
print("Baseline CNN benchmark completed!")
