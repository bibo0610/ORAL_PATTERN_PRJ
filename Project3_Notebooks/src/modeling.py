"""Shared model and inference preprocessing definitions."""

import torch
from torch import nn
from torchvision import transforms, models


# Classification labels
CLASSES = (
    "calculus",
    "caries",
    "gingivitis",
    "hypodontia",
    "toothDiscoloration",
    "ulcers"
)

LABELS_VI = (
    "Cao răng",
    "Sâu răng",
    "Viêm nướu",
    "Thiếu răng bẩm sinh",
    "Đổi màu răng",
    "Loét miệng"
)

# Supported model architectures
ARCHS = (
    "custom_cnn",
    "resnet50",
    "crossvit_9_240"
)

NUM_CLASSES = len(CLASSES)

# Image preprocessing configuration
IMAGE_SIZE = 224
RESIZE_SIZE = 256

# ImageNet normalization statistics
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def image_transform(train=False):
    """Return the deterministic baseline preprocessing pipeline.

    The train argument is retained for compatibility.
    No data augmentation is applied in Baseline V1.
    """

    return transforms.Compose([
        transforms.Resize(RESIZE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])


class CustomCNN(nn.Module):
    """Custom convolutional neural network baseline."""

    def __init__(self):
        super().__init__()

        layers = []
        prev = 3

        # Convolutional feature extraction
        for channels in (32, 64, 128, 256):

            layers.extend([
                nn.Conv2d(
                    prev,
                    channels,
                    kernel_size=3,
                    padding=1,
                    bias=False
                ),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
                nn.MaxPool2d(2)
            ])

            prev = channels

        self.features = nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d(1)
        )

        # Classification head
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, x):

        features = self.features(x)
        logits = self.head(features)

        return logits


def build_model(arch, pretrained=False):
    """Build a supported classification model."""

    # Experiment 1: Custom CNN
    if arch == "custom_cnn":
        return CustomCNN()

    # Experiment 2: ResNet50
    if arch == "resnet50":

        weights = (
            models.ResNet50_Weights.DEFAULT
            if pretrained
            else None
        )

        model = models.resnet50(weights=weights)

        model.fc = nn.Linear(
            model.fc.in_features,
            NUM_CLASSES
        )

        return model

    # Experiment 3: CrossViT
    if arch == "crossvit_9_240":

        import timm

        return timm.create_model(
            arch,
            pretrained=pretrained,
            num_classes=NUM_CLASSES
        )

    raise ValueError(f"Unsupported model: {arch}")
