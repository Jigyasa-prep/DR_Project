
import torch
import torch.nn.functional as F
import numpy as np
import cv2

from pathlib import Path
from PIL import Image
from torchvision import transforms

from model import DRModel


CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(
            self.save_activation
        )

        self.backward_handle = target_layer.register_full_backward_hook(
            self.save_gradient
        )

    def save_activation(self, module, inputs, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, target_class=None):

        self.model.zero_grad(set_to_none=True)

        output = self.model(input_tensor)

        if output.shape[0] != 1:
            raise ValueError("Grad-CAM currently supports one image at a time.")

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        if not 0 <= target_class < output.shape[1]:
            raise ValueError("Invalid target class.")

        score = output[:, target_class]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM could not capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        cam = (weights * self.activations).sum(dim=1)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].detach().cpu().numpy()

        cam = cam - cam.min()

        if cam.max() > 0:
            cam = cam / cam.max()

        return cam, output.detach()

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


def create_gradcam(image_path, model_path):

    device = torch.device("cpu")

    image_path = Path(image_path)
    model_path = Path(model_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    model = DRModel(
        num_classes=5,
        pretrained=False
    )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint does not contain model_state_dict.")

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    target_layer = model.model.stages[4][1].conv_fusion.conv

    gradcam = GradCAM(model, target_layer)

    try:

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        image = Image.open(image_path).convert("RGB")

        input_tensor = transform(image).unsqueeze(0).to(device)

        cam, output = gradcam.generate(input_tensor)

        probabilities = torch.softmax(output, dim=1)[0]

        predicted_class = probabilities.argmax().item()

        original = image.resize((224, 224))
        original = np.array(original)

        heatmap = np.uint8(255 * cam)

        heatmap = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        heatmap = cv2.cvtColor(
            heatmap,
            cv2.COLOR_BGR2RGB
        )

        overlay = cv2.addWeighted(
            original,
            0.6,
            heatmap,
            0.4,
            0
        )

        return (
            predicted_class,
            probabilities.cpu().numpy(),
            overlay
        )

    finally:
        gradcam.close()
