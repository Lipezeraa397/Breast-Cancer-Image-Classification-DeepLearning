"""4 CNNs ImageNet + cabeça Linear–ReLU–Dropout–Linear. Sempre 224×224."""

from __future__ import annotations

from typing import Sequence

import torch.nn as nn

MODEL_KEYS = ("resnet50", "vgg19", "densenet161", "efficientnet_b3")


def normalize_model_key(key: str) -> str:
    k = str(key or "").strip().lower().replace("-", "_")
    aliases = {
        "resnet": "resnet50",
        "vgg": "vgg19",
        "densenet": "densenet161",
        "efficientnet": "efficientnet_b3",
        "efficientnetb3": "efficientnet_b3",
        "effb3": "efficientnet_b3",
        "phikon": "phikon",
        "phikon_probe": "phikon",
        "uni": "uni",
        "univ1": "uni",
        "uni_v1": "uni",
        "uni_probe": "uni",
    }
    k = aliases.get(k, k)
    if k in ("phikon", "uni"):
        return k
    if k not in MODEL_KEYS:
        raise ValueError(f"modelo inválido: {key!r}. Use {MODEL_KEYS}")
    return k


def _make_head(in_features: int, num_classes: int, dropout: float, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_features, hidden),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden, num_classes),
    )


def _load_backbone(factory, weights_enum, pretrained: bool):
    if pretrained and weights_enum is not None:
        try:
            return factory(weights=weights_enum)
        except TypeError:
            try:
                return factory(pretrained=True)
            except TypeError:
                pass
    try:
        return factory(weights=None)
    except TypeError:
        return factory(pretrained=False)


class TinyCNN(nn.Module):
    """Smoke CPU — não usar no treino oficial."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, 2, 1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.fc(x)


def build_model(
    model_key: str,
    num_classes: int = 5,
    *,
    dropout: float = 0.4,
    head_hidden: int = 512,
    pretrained: bool = True,
    tiny: bool = False,
) -> nn.Module:
    if tiny:
        return TinyCNN(num_classes)
    key = normalize_model_key(model_key)
    from torchvision import models

    if key == "resnet50":
        weights = getattr(models, "ResNet50_Weights", None)
        w = weights.IMAGENET1K_V2 if weights is not None else None
        m = _load_backbone(models.resnet50, w, pretrained)
        m.fc = _make_head(int(m.fc.in_features), num_classes, dropout, head_hidden)
    elif key == "vgg19":
        weights = getattr(models, "VGG19_Weights", None)
        w = weights.IMAGENET1K_V1 if weights is not None else None
        m = _load_backbone(models.vgg19, w, pretrained)
        m.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )
    elif key == "densenet161":
        weights = getattr(models, "DenseNet161_Weights", None)
        w = weights.IMAGENET1K_V1 if weights is not None else None
        m = _load_backbone(models.densenet161, w, pretrained)
        m.classifier = _make_head(int(m.classifier.in_features), num_classes, dropout, head_hidden)
    else:
        weights = getattr(models, "EfficientNet_B3_Weights", None)
        w = weights.IMAGENET1K_V1 if weights is not None else None
        m = _load_backbone(models.efficientnet_b3, w, pretrained)
        in_f = int(m.classifier[-1].in_features)
        m.classifier = _make_head(in_f, num_classes, dropout, head_hidden)
    return m


def backbone_parameters(model: nn.Module, model_key: str) -> list[nn.Parameter]:
    if isinstance(model, TinyCNN):
        return [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    key = normalize_model_key(model_key)
    if key == "resnet50":
        return [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    return [p for n, p in model.named_parameters() if not n.startswith("classifier.")]


def head_parameters(model: nn.Module, model_key: str) -> list[nn.Parameter]:
    if isinstance(model, TinyCNN):
        return list(model.fc.parameters())
    key = normalize_model_key(model_key)
    if key == "resnet50":
        return list(model.fc.parameters())
    return list(model.classifier.parameters())


def is_frozen_probe(model_key: str) -> bool:
    k = str(model_key or "").strip().lower().replace("-", "_")
    return k in {"phikon", "phikon_probe", "uni", "univ1", "uni_v1", "uni_probe"}


def gradcam_target_layer(model: nn.Module, model_key: str) -> nn.Module:
    key = normalize_model_key(model_key)
    if key in ("phikon", "uni"):
        raise ValueError(f"{key} é ViT — Grad-CAM de CNN não se aplica. Use o fluxo do probe.")
    if key == "resnet50":
        return model.layer4[-1].conv3
    if key == "vgg19":
        last = None
        for m in model.features.modules():
            if isinstance(m, nn.Conv2d):
                last = m
        if last is None:
            raise RuntimeError("VGG19 sem Conv2d em features")
        return last
    if key == "densenet161":
        return model.features.norm5
    return model.features[-1]


def short_class_names(class_names: Sequence[str]) -> list[str]:
    out = []
    for c in class_names:
        s = str(c)
        out.append(s.split(".")[-1] if "." in s else s)
    return out
