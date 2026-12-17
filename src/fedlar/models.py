from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def build_model(name: str, num_classes: int) -> nn.Module:
    from torchvision.models import resnet18, resnet50

    if name == "resnet18_cifar":
        backbone = resnet18(weights=None, num_classes=num_classes)
        backbone.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
    elif name == "resnet50_imagenet":
        backbone = resnet50(weights=None)
        backbone.fc = nn.Linear(2048, num_classes)
    else:
        raise ValueError(f"Unsupported model: {name}")
    return backbone


def initialize_pretrained_backbone(model: nn.Module, config: dict) -> dict:
    if not config.get("pretrained", False):
        return {"pretrained": False}
    if model.fc.in_features != 2048:
        raise ValueError("Pretrained initialization requires resnet50_imagenet")
    source = config.get("weights_path")
    if source:
        state = torch.load(Path(source), map_location="cpu", weights_only=True)
        source = str(Path(source).resolve())
    else:
        source = "https://download.pytorch.org/models/resnet50-0676ba61.pth"
        state = torch.hub.load_state_dict_from_url(source, map_location="cpu", check_hash=True)
    weights = {}
    for key, value in state.get("state_dict", state).items():
        if key.startswith("module."):
            key = key[len("module."):]
        if key.startswith("backbone."):
            key = key[len("backbone."):]
        if not key.startswith("fc."):
            weights[key] = value
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if set(missing) != {"fc.weight", "fc.bias"} or unexpected:
        raise ValueError(f"Incompatible ResNet-50 weights: missing={missing}, unexpected={unexpected}")
    return {"pretrained": True, "source": source, "classifier": "random_14_class_head"}
