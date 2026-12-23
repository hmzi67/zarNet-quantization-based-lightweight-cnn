"""ZarNet: a lightweight wheat-disease CNN designed to keep its predictions after static INT8 quantization.

Design choices:

* ReLU6 after every expansion and depthwise convolution (no hard-swish or SiLU), so every post-activation
  tensor lies in [0, 6] and has a fixed range for the quantizer.
* Inverted residual blocks with linear bottlenecks (MobileNetV2 style) and BatchNorm after every
  convolution, so BatchNorm folds into the convolution at export and the INT8 graph contains only
  Conv / Clip / Add / Mul / GlobalAveragePool / Gemm.
* A channel gate only in the last stage, built from average pooling, 1x1 convolutions, ReLU6 and a
  hard-sigmoid (no sigmoid).
* A stride-2 stem; the last stage keeps stride 1, so the final feature map is 14x14 for a 224x224 input.
* 1.21 M parameters and 0.357 GMACs for a 224x224 input; trained from scratch.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# (out channels, repeats, first stride, expansion) of the five stages
STAGES = [
    (32, 2, 2, 4),  # 56x56
    (56, 3, 2, 4),  # 28x28
    (96, 3, 2, 4),  # 14x14
    (128, 3, 1, 4),  # 14x14
    (160, 2, 1, 4),  # 14x14 (stride 1: the final map stays 14x14)
]


def conv_bn(
    cin: int, cout: int, k: int, stride: int = 1, groups: int = 1, act: bool = True
) -> nn.Sequential:
    layers = [
        nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
    ]
    if act:
        layers.append(nn.ReLU6(inplace=True))
    return nn.Sequential(*layers)


class ChannelGate(nn.Module):
    """Squeeze-and-excitation gate made of ops that quantize cleanly: avg-pool, 1x1 convs, ReLU6,
    hard-sigmoid."""

    def __init__(self, c: int, reduction: int = 16):
        super().__init__()
        r = max(8, c // reduction)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, r, 1),
            nn.ReLU6(inplace=True),
            nn.Conv2d(r, c, 1),
            nn.Hardsigmoid(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class InvertedResidual(nn.Module):
    """1x1 expand (ReLU6) -> 3x3 depthwise (ReLU6) [-> channel gate] -> 1x1 project (linear).
    Residual connection when the input and output shapes match."""

    def __init__(self, cin: int, cout: int, stride: int, expand: int, gate: bool = False):
        super().__init__()
        hid = cin * expand
        layers = []
        if expand != 1:
            layers.append(conv_bn(cin, hid, 1))
        layers.append(conv_bn(hid, hid, 3, stride, groups=hid))
        if gate:
            layers.append(ChannelGate(hid))
        layers.append(conv_bn(hid, cout, 1, act=False))
        self.block = nn.Sequential(*layers)
        self.residual = stride == 1 and cin == cout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        return x + y if self.residual else y


class ZarNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 5,
        stem_ch: int = 24,
        width_head: int = 640,
        dropout: float = 0.2,
        stages: list[tuple[int, int, int, int]] = STAGES,
    ):
        super().__init__()
        self.stem = conv_bn(3, stem_ch, 3, stride=2)
        self.block0 = InvertedResidual(stem_ch, stem_ch, 1, 1)
        blocks_per_stage, cin = [], stem_ch
        for k, (cout, n, s, e) in enumerate(stages):
            gate = k == len(stages) - 1  # channel gate in the last stage only
            blocks = [
                InvertedResidual(cin if i == 0 else cout, cout, s if i == 0 else 1, e, gate)
                for i in range(n)
            ]
            blocks_per_stage.append(nn.Sequential(*blocks))
            cin = cout
        self.stage1, self.stage2, self.stage3, self.stage4, self.stage5 = blocks_per_stage
        self.head = conv_bn(cin, width_head, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(width_head, num_classes)
        self._init()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
        # zero-init the last BatchNorm of each residual block, so the block starts as the identity
        for m in self.modules():
            if isinstance(m, InvertedResidual) and m.residual:
                nn.init.zeros_(m.block[-1][1].weight)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block0(self.stem(x))
        for stage in (self.stage1, self.stage2, self.stage3, self.stage4, self.stage5):
            x = stage(x)
        return self.head(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(torch.flatten(self.pool(self.features(x)), 1)))


def build_model(num_classes: int = 5) -> ZarNet:
    return ZarNet(num_classes=num_classes)


if __name__ == "__main__":
    from torch.utils.flop_counter import FlopCounterMode

    m = build_model().eval()
    print(f"parameters: {sum(p.numel() for p in m.parameters()) / 1e6:.3f} M")
    with FlopCounterMode(display=False) as fc:
        out = m(torch.zeros(1, 3, 224, 224))
    print(f"output {tuple(out.shape)}, {fc.get_total_flops() / 2e9:.3f} GMACs")
