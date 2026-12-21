"""OpenPVSG object classifiers and the frozen inference adapter."""
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.layers(x)


class CustomCNN(nn.Module):
    """Custom CNN trained from scratch with a dataset-sized output layer."""
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32), ConvBlock(32, 64),
            ConvBlock(64, 128), ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.35), nn.Linear(256, 256),
            nn.ReLU(inplace=True), nn.Dropout(0.25), nn.Linear(256, num_classes),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_object_classifier(architecture, num_classes, pretrained=False):
    if architecture == "custom_cnn":
        return CustomCNN(num_classes)
    if architecture == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Unknown architecture: {architecture}")


def inference_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def _load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # Compatibility with older PyTorch releases.
        return torch.load(path, map_location=device)


def load_object_classifier(checkpoint_path: str | Path, device: torch.device | str) -> dict[str, Any]:
    checkpoint = _load_checkpoint(checkpoint_path, device)
    classes = checkpoint["classes"]
    model = build_object_classifier(checkpoint["architecture"], len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return {"model": model, "classes": classes, "transform": inference_transform(),
            "device": torch.device(device)}


def predict_crops(bundle, crops: list[np.ndarray], topk=5):
    """Return top-k category names for BGR crops from the existing video pipeline."""
    if not crops:
        return []
    batch_items = []
    for crop in crops:
        if not isinstance(crop, np.ndarray) or crop.size == 0:
            batch_items.append(torch.zeros(3, 224, 224))
        else:
            rgb = np.ascontiguousarray(crop[..., ::-1])
            batch_items.append(bundle["transform"](Image.fromarray(rgb.astype(np.uint8))))
    batch = torch.stack(batch_items).to(bundle["device"])
    with torch.inference_mode():
        probs = torch.softmax(bundle["model"](batch), dim=1)
        scores, indices = probs.topk(min(int(topk), probs.shape[1]), dim=1)
    return [[(bundle["classes"][int(i)], float(s)) for s, i in zip(row_s, row_i)]
            for row_s, row_i in zip(scores.cpu(), indices.cpu())]
