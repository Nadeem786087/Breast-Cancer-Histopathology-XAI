"""Five-fold out-of-case predictions and image-level perturbation checks."""

import argparse
import json
import time

import numpy as np
import torch

from src.data import ROOT, ROWS, images
from src.evaluation import cases, score, splits
from src.explainability import audit
from src.models import SEED, fit, prepare


def run():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    ids, g, y, labels = cases(ROWS)
    x = prepare(images())
    start = time.perf_counter()
    result = dict(
        images=len(x), cases=len(ids), positive_cases=int(y.sum()), scores={}, folds=[]
    )
    preds = {name: np.full(len(y), np.nan) for name in ("Uniform", "Attention")}
    cams = []
    controls = []
    flat = 0
    for k, (tr, te, b) in enumerate(splits(ids, g, y)):
        print(k, len(tr), len(te), flush=True)
        result["folds"].append(
            dict(cases=len(b), images=len(te), positives=int(y[b].sum()))
        )
        for name, probs in preds.items():
            net = fit(
                x[tr], torch.FloatTensor(labels[tr]), name == "Attention", SEED + k
            )
            with torch.no_grad():
                p = net(x[te]).sigmoid().numpy()
            for j in b:
                probs[j] = p[g[te] == ids[j]].mean()
            if name == "Attention":
                cam, control, heat = audit(net, x[te], SEED + k)
                flat += int((heat.amax((1, 2)) == 0).sum())
                cams.append(cam)
                controls.append(control)
    for name, p in preds.items():
        result["scores"][name] = score(y, p)
    for name, values in [("Grad-CAM", cams), ("Random", controls)]:
        mean = np.concatenate(values, axis=1).mean(1)
        result[name] = dict(
            deletion=mean[0].tolist(),
            insertion=mean[1].tolist(),
            areas=np.trapezoid(mean, dx=0.25).tolist(),
        )
    result.update(flat_maps=flat, seconds=time.perf_counter() - start)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=ROOT / "metrics.json")
    args = parser.parse_args()
    report = run()
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report)
