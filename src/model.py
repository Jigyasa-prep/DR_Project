import torch
import torch.nn as nn
import timm


class DRModel(nn.Module):

    def __init__(self, num_classes=5):
        super(DRModel, self).__init__()

        # Load pretrained MobileViT
        self.model = timm.create_model(
            "mobilevit_s",
            pretrained=True,
            num_classes=num_classes
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":

    model = DRModel(num_classes=5)

    # Test model
    dummy_input = torch.randn(2, 3, 224, 224)

    output = model(dummy_input)

    print("Model output shape:", output.shape)
    print("MobileViT model working successfully!")
