
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"

files = [
    RESULTS_DIR / "benchmark_fp32.csv",
    RESULTS_DIR / "benchmark_int8.csv",
    RESULTS_DIR / "benchmark_baseline_cnn.csv"
]

dataframes = []

for file in files:
    if not file.exists():
        raise FileNotFoundError(f"Missing benchmark file: {file}")

    df = pd.read_csv(file)
    dataframes.append(df)

comparison = pd.concat(dataframes, ignore_index=True)

comparison.to_csv(
    RESULTS_DIR / "model_comparison_test.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(comparison.round(4).to_string(index=False))

print("\nMaster comparison saved successfully!")
print(RESULTS_DIR / "model_comparison_test.csv")
