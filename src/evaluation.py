import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .models import SEED


def cases(rows):
    g = np.asarray([r["case"] for r in rows])
    labels = np.array([r["label"] for r in rows])
    ids = np.unique(g)
    if any(len(set(labels[g == i])) != 1 for i in ids):
        raise ValueError("Inconsistent case")
    y = np.array([labels[g == i][0] for i in ids])
    return ids, g, y, labels


def splits(ids, g, y):
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(ids, y):
        tr = np.flatnonzero(np.isin(g, ids[a]))
        te = np.flatnonzero(np.isin(g, ids[b]))
        if set(g[tr]) & set(g[te]):
            raise ValueError("Case overlap")
        yield tr, te, b


def score(y, p):
    rng = np.random.default_rng(SEED)
    idx = np.hstack(
        [
            rng.choice(j, (2000, len(j)))
            for j in [np.flatnonzero(y == k) for k in [0, 1]]
        ]
    )
    # Mann–Whitney form of AUC, with ties counted as one half.
    neg = (y == 0).sum()
    v = p[idx]
    diff = v[:, neg:, None] - v[:, None, :neg]
    auc = ((diff > 0) + 0.5 * (diff == 0)).mean((1, 2))
    bins = []
    ece = 0
    for j in range(5):
        keep = np.minimum((p * 5).astype(int), 4) == j
        if not keep.any():
            continue
        prob = float(p[keep].mean())
        freq = float(y[keep].mean())
        ece += float(keep.mean()) * abs(prob - freq)
        bins.append(dict(lower=j / 5, n=int(keep.sum()), predicted=prob, observed=freq))
    return dict(
        auc=roc_auc_score(y, p),
        ci=np.quantile(auc, [0.025, 0.975]).tolist(),
        brier=float(((p - y) ** 2).mean()),
        ece=ece,
        bins=bins,
    )
