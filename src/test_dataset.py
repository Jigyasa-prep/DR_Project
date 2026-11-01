from pathlib import Path
from torch.utils.data import DataLoader
from dataset import RetinalDataset

PROJECT_DIR = Path(__file__).resolve().parent.parent

train_csv = PROJECT_DIR / "data" / "processed" / "train.csv"

dataset = RetinalDataset(
    csv_file=train_csv,
    image_size=224,
    is_training=True
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

images, labels = next(iter(loader))

print("Dataset size:", len(dataset))
print("Image batch shape:", images.shape)
print("Label batch:", labels)
print("Dataset loader working successfully!")