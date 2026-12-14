"""
cnn_model.py
------------
A small custom convolutional network trained FROM SCRATCH (no pretrained weights)
on the PlantVillage split. It is deliberately compact so it trains on a 4 GB
GTX 1650 and runs fast on CPU.

Architecture (input 3 x 128 x 128):
    5 x [Conv3x3 -> BatchNorm -> ReLU -> Conv3x3 -> BatchNorm -> ReLU -> MaxPool2x2]
        channels 32 -> 64 -> 128 -> 256 -> 256   (spatial 128 -> 4)
    GlobalAveragePool -> Dropout(0.4) -> Linear(256, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 36)

Pure PyTorch. Checkpoint = a single .pt file (see ml/common/checkpoint.py).
"""

import torch
import torch.nn as nn

CNN_IMAGE_SIZE = 128
CNN_MEAN = (0.5, 0.5, 0.5)
CNN_STD = (0.5, 0.5, 0.5)


def _block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class PlantCNN(nn.Module):
    def __init__(self, num_classes=36, widths=(32, 64, 128, 256, 256), dropout=0.4):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers.append(_block(c_in, w))
            c_in = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.75), nn.Linear(128, num_classes))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight), nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu"), nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_cnn(num_classes=36):
    return PlantCNN(num_classes=num_classes)
