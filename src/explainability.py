"""Deletion and insertion at fixed patch fractions targeting the positive logit."""

import torch
from torch.nn.functional import interpolate


def gradcam(net, x):
    scores, f = net(x, features=True)
    grad = torch.autograd.grad(scores.sum(), f)[0]
    heat = (f * grad.mean((2, 3), keepdim=True)).sum(1).relu().detach()
    return heat / heat.amax((1, 2), keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def curves(net, x, order):
    base = x.mean((2, 3), keepdim=True)
    out = []
    for n in range(0, 145, 36):
        mask = interpolate(
            (order < n).float().reshape(-1, 1, 12, 12), size=(96, 96), mode="nearest"
        )
        pair = torch.cat([x * (1 - mask) + base * mask, base * (1 - mask) + x * mask])
        out.append(net(pair).sigmoid().view(2, -1))
    return torch.stack(out, dim=-1).numpy()


def audit(net, x, seed):
    heat = gradcam(net, x)
    ranked = heat.flatten(1).argsort(descending=True, stable=True).argsort()
    control = torch.rand(
        ranked.shape, generator=torch.Generator().manual_seed(seed)
    ).argsort()
    return curves(net, x, ranked), curves(net, x, control), heat
