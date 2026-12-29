"""Small gated spatial-pooling model and a uniform-pooling control."""

import numpy as np
import torch
from torch import nn

SEED = 42


class TissueNet(nn.Module):
    def __init__(self, attention=True):
        super().__init__()
        blocks = []
        for i, o in [(3, 12), (12, 24), (24, 32)]:
            blocks.extend(
                [
                    nn.Conv2d(i, o, 3, padding=1),
                    nn.BatchNorm2d(o),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Linear(32, 1)
        self.attention = (
            nn.Sequential(nn.Conv2d(32, 12, 1), nn.Tanh(), nn.Conv2d(12, 1, 1))
            if attention
            else None
        )

    def forward(self, x, features=False):
        f = self.features(x)
        if self.attention is None:
            pooled = f.mean((2, 3))
        else:
            weights = self.attention(f).flatten(2).softmax(-1)
            pooled = (weights * f.flatten(2)).sum(-1)
        logits = self.classifier(pooled).flatten()
        return (logits, f) if features else logits


def prepare(images):
    x = np.stack([np.asarray(im.resize((96, 96))) for im in images])
    return torch.tensor(x, dtype=torch.float32).permute(0, 3, 1, 2).contiguous() / 255


def fit(x, y, attention, seed):
    torch.manual_seed(seed)
    net = TissueNet(attention)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(10):
        for idx in torch.randperm(len(y), generator=rng).split(24):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx]), y[idx])
            loss.backward()
            opt.step()
    return net.eval()
