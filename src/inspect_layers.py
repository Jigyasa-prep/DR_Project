import torch
import torch.nn as nn

from model import DRModel

# Load model
model = DRModel(num_classes=5)
model.eval()

print("\nMobileViT Convolution Layers:\n")

# Find convolution layers
for name, layer in model.named_modules():

    if isinstance(layer, nn.Conv2d):
        print(name, "->", layer)

# Check feature map shapes
print("\nChecking feature map dimensions:\n")

hooks = []

def hook_fn(name):
    def hook(module, input, output):
        if isinstance(output, torch.Tensor):
            if output.ndim == 4:
                print(name, "->", tuple(output.shape))
    return hook

for name, layer in model.named_modules():

    if isinstance(layer, nn.Conv2d):
        hooks.append(
            layer.register_forward_hook(hook_fn(name))
        )

dummy_input = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    output = model(dummy_input)

print("\nFinal output shape:", output.shape)

for hook in hooks:
    hook.remove()