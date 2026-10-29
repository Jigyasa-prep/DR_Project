
from pathlib import Path
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "raw" / "aptos2019"
csv_path = data_dir / "train.csv"
images_dir = data_dir / "train_images"

if not csv_path.exists():
    print("ERROR: train.csv nahi mili:", csv_path)
elif not images_dir.exists():
    print("ERROR: train_images folder nahi mila:", images_dir)
else:
    df = pd.read_csv(csv_path)

    image_files = {
        file.stem
        for file in images_dir.iterdir()
        if file.is_file()
        and file.suffix.lower() in [".png", ".jpg", ".jpeg"]
    }

    csv_ids = set(df["id_code"].astype(str))
    matched = csv_ids & image_files
    missing = csv_ids - image_files

    print("CSV rows:", len(df))
    print("Images found:", len(image_files))
    print("CSV IDs matched:", len(matched))
    print("CSV IDs without image:", len(missing))

    print("\nImages per grade:")
    print(df["diagnosis"].value_counts().sort_index())
