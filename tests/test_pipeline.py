import numpy as np
import torch

from src.data import ROWS
from src.evaluation import cases, score, splits
from src.explainability import audit
from src.models import TissueNet


def test_case_isolation():
    ids, g, y, _ = cases(ROWS)
    assert len(ids) == 70 and len(g) == 276
    test = []
    for tr, te, b in splits(ids, g, y):
        assert not set(g[tr]) & set(g[te]) and len(set(y[b])) == 2
        test.extend(te)
    assert sorted(test) == list(range(len(g)))


def test_calibration():
    y = np.arange(10) % 2
    assert score(y, y)["brier"] == 0
    assert score(y, y)["ci"] == [1.0, 1.0]
    assert score(y, np.ones(len(y)) * 0.5)["auc"] == 0.5


def test_perturbations():
    torch.manual_seed(42)
    net = TissueNet().eval()
    c, r, h = audit(net, torch.rand(3, 3, 96, 96), 42)
    assert h.shape == (3, 12, 12) and c.shape == (2, 3, 5)
    np.testing.assert_allclose(c[0, :, 0], c[1, :, -1], atol=1e-6)
    np.testing.assert_allclose(c[:, :, [0, -1]], r[:, :, [0, -1]], atol=1e-6)
