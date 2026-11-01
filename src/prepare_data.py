import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = PROJECT_DIR / "data" / "raw" / "aptos2019" / "train.csv"
IMAGE_DIR = PROJECT_DIR / "data" / "raw" / "aptos2019" / "train_images"

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(CSV_PATH)

print("Total images:", len(df))
print("\nOriginal class distribution:")
print(df["diagnosis"].value_counts().sort_index())

# Check image paths
df["image_path"] = df["id_code"].apply(
    lambda x: str(IMAGE_DIR / f"{x}.png")
)

df["image_exists"] = df["image_path"].apply(
    lambda x: Path(x).exists()
)

if not df["image_exists"].all():
    missing = df[~df["image_exists"]]
    raise FileNotFoundError(
        f"{len(missing)} image files are missing."
    )

# Remove temporary checking column
df = df.drop(columns=["image_exists"])

# First split: 70% train, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["diagnosis"]
)

# Second split: 15% validation, 15% test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["diagnosis"]
)

# Save CSV files
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "val.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

print("\nDataset split completed!")
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print("\nTraining class distribution:")
print(train_df["diagnosis"].value_counts().sort_index())

print("\nValidation class distribution:")
print(val_df["diagnosis"].value_counts().sort_index())

print("\nTesting class distribution:")
print(test_df["diagnosis"].value_counts().sort_index())

print("\nFiles saved in:", OUTPUT_DIR)