import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


def create_resnet18(num_classes=2, pretrained=True):

    # Load ResNet18
    weights = (
        ResNet18_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.resnet18(weights=weights)

    # Freeze the pretrained feature extractor
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Replace the final classification layer
    input_features = model.fc.in_features

    model.fc = nn.Linear(
        input_features,
        num_classes
    )

    return model
