"""Networks: one shared 3D backbone, two heads (age in years, sex logit).

* ``resnet18_age_sex`` - grading point 6 (existing model): MONAI's 3D ResNet-18,
  optionally with MedicalNet weights (pretrained on 23 3D medical datasets). With
  ``pretrained=True`` MONAI downloads the weights from Hugging Face on first use.
* ``SFCNAgeSex`` - grading point 7 (own design), in the style of SFCN (Peng et al.,
  2021), a small fully convolutional network built for brain age: five blocks of
  3x3x3 convolution -> BatchNorm -> max-pool -> ReLU, then a 1x1x1 convolution,
  global average pooling and dropout. About 3 M parameters vs 33 M for ResNet-18.
"""

from __future__ import annotations

import torch
from monai.networks.nets import resnet18
from torch import nn


class AgeSexHeads(nn.Module):
    """Dropout, then one linear output for age and one for the sex logit."""

    def __init__(self, in_features: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.age = nn.Linear(in_features, 1)
        self.sex = nn.Linear(in_features, 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.dropout(features)
        return self.age(features).squeeze(1), self.sex(features).squeeze(1)


class ResNet18AgeSex(nn.Module):
    def __init__(self, pretrained: bool = False, dropout: float = 0.3) -> None:
        super().__init__()
        # The MedicalNet architecture (shortcut A, stride-2 first conv) in both cases,
        # so "pretrained vs. from scratch" compares weights, not two different nets.
        self.backbone = resnet18(
            pretrained=pretrained,
            spatial_dims=3,
            n_input_channels=1,
            feed_forward=False,
            shortcut_type="A",
            bias_downsample=True,
            conv1_t_stride=2,
        )
        self.heads = AgeSexHeads(512, dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.heads(self.backbone(x))


def resnet18_age_sex(pretrained: bool = False, dropout: float = 0.3) -> ResNet18AgeSex:
    return ResNet18AgeSex(pretrained=pretrained, dropout=dropout)


class SFCNAgeSex(nn.Module):
    """Own CNN in the style of SFCN; ``channels`` sets width and depth."""

    def __init__(self, channels=(32, 64, 128, 256, 256), head_channels: int = 64, dropout: float = 0.5) -> None:
        super().__init__()
        blocks, c_in = [], 1
        for c_out in channels:
            blocks += [
                nn.Conv3d(c_in, c_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(c_out),
                nn.MaxPool3d(2),
                nn.ReLU(inplace=True),
            ]
            c_in = c_out
        blocks += [
            nn.Conv3d(c_in, head_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(head_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        ]
        self.features = nn.Sequential(*blocks)
        self.heads = AgeSexHeads(head_channels, dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.heads(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def layer_table(model: nn.Module, input_shape=(1, 1, 96, 120, 88)) -> list[dict]:
    """Output shape and parameters of every main block, for the architecture tables."""
    parts = list(model.backbone.named_children()) if hasattr(model, "backbone") else []
    if hasattr(model, "features"):  # own model: group conv, BN, pool, ReLU into one block
        layers = list(model.features)
        parts, block, i = [], 1, 0
        while i < len(layers):
            if isinstance(layers[i], nn.Conv3d):
                end = i + 4 if i + 3 < len(layers) and isinstance(layers[i + 2], nn.MaxPool3d) else i + 3
                kind = "block" if end == i + 4 else "1x1 conv"
                name = f"block {block}" if kind == "block" else "1x1 conv + BN + ReLU"
                parts.append((name, nn.Sequential(*layers[i:end])))
                block += kind == "block"
                i = end
            else:
                parts.append((type(layers[i]).__name__, layers[i]))
                i += 1
    rows, x = [], torch.zeros(input_shape)
    model.eval()
    with torch.no_grad():
        for name, layer in parts:
            x = layer(x)
            rows.append({"layer": name, "output shape": tuple(x.shape[1:]),
                         "parameters": sum(p.numel() for p in layer.parameters())})
    rows.append({"layer": "heads (dropout, 2 x linear)", "output shape": "age, sex logit",
                 "parameters": sum(p.numel() for p in model.heads.parameters())})
    return rows

