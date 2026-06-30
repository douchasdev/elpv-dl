import torch.nn as nn
from torchvision import models


def create_resnet18_model(num_classes=2, freeze_backbone=True):
    weights = models.ResNet18_Weights.DEFAULT

    model = models.resnet18(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    num_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_features, num_classes)
    )

    return model