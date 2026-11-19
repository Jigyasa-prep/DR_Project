
import torch
import torch.nn as nn
import timm


class DRModel(nn.Module):

    def __init__(self, num_classes=5, pretrained=True):
        super(DRModel, self).__init__()

        # Load MobileViT-S
        # pretrained=True  : Load ImageNet pretrained weights (training)
        # pretrained=False : Do not download weights (checkpoint evaluation)
        self.model = timm.create_model(
            "mobilevit_s",
            pretrained=pretrained,
            num_classes=num_classes
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":

    # Test model without downloading pretrained weights
    model = DRModel(
        num_classes=5,
        pretrained=False
    )

    dummy_input = torch.randn(2, 3, 224, 224)

    output = model(dummy_input)

    print("Model output shape:", output.shape)
    print("Expected output shape: (2, 5)")
    print("MobileViT-S model working successfully!")
