
import torch
from pathlib import Path

MODEL_DIR = Path("models")

for path in sorted(MODEL_DIR.glob("*.pth")):
    print("\n" + "=" * 65)
    print("CHECKPOINT:", path.name)

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if isinstance(checkpoint, dict):
            print("Top-level keys:", list(checkpoint.keys()))

            if "model_state_dict" in checkpoint:
                state = checkpoint["model_state_dict"]
                print("Format: Training checkpoint")
            else:
                state = checkpoint
                print("Format: Direct state dictionary")

            if isinstance(state, dict):
                tensor_count = 0
                total_parameters = 0

                print("\nFirst 12 model entries:")

                for i, (key, value) in enumerate(state.items()):
                    if i < 12:
                        if isinstance(value, torch.Tensor):
                            print(
                                key,
                                "| Shape:", tuple(value.shape),
                                "| Dtype:", value.dtype
                            )
                        else:
                            print(key, "| Type:", type(value).__name__)

                    if isinstance(value, torch.Tensor):
                        tensor_count += 1
                        total_parameters += value.numel()

                print("\nTensor count:", tensor_count)
                print("Total tensor elements:", total_parameters)

                for metric in [
                    "epoch",
                    "val_accuracy",
                    "val_macro_f1",
                    "val_loss"
                ]:
                    if metric in checkpoint:
                        print(metric, ":", checkpoint[metric])

        else:
            print("Unexpected checkpoint type:", type(checkpoint))

    except Exception as e:
        print("Inspection error:", str(e))

print("\nCHECKPOINT INSPECTION COMPLETED")
