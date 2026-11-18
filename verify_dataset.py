
import pandas as pd
from pathlib import Path

folder = Path("data/raw/aptos2019/train_images").resolve()

datasets = {}

for name in ["train", "val", "test"]:
    df = pd.read_csv(f"data/processed/{name}.csv")
    datasets[name] = df

    missing = sum(
        not (folder / Path(p).name).is_file()
        for p in df["image_path"]
    )

    print(f"\n{name.upper()}")
    print("Total images:", len(df))
    print("Missing images:", missing)
    print("Class distribution:")
    print(df["diagnosis"].value_counts().sort_index().to_string())

# Check ID overlap between splits
print("\n--- SPLIT OVERLAP CHECK ---")

for a, b in [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]:
    ids_a = set(datasets[a]["id_code"])
    ids_b = set(datasets[b]["id_code"])

    print(f"{a} vs {b}: {len(ids_a & ids_b)} common IDs")

print("\nDataset integrity check completed.")
