"""How much does the CNN's test accuracy move between training runs?

Training a CNN from scratch is random (initial weights, crop order). This trains it with three
seeds on the artist-filtered split, with nothing else changed, and records each test accuracy.
Run after src.run (it reuses the cached features).   Usage:  python -m src.cnn_seeds
"""

import json
from pathlib import Path

import numpy as np
import torch

from src import models
from src.data import index

ROOT = Path(__file__).resolve().parent.parent


def main(seeds=(0, 1, 2)):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = index()
    z = np.load(ROOT / "data" / "features.npz")
    mel, ok = z["mel"], z["ok"]
    df.loc[~ok, "filtered_split"] = np.nan
    y = df.label.to_numpy()
    tr, va, te = (np.flatnonzero(df.filtered_split == s) for s in ["train", "valid", "test"])
    runs = []
    for s in seeds:
        m, norm, info = models.train_cnn(mel[tr], y[tr], mel[va], y[va], dev, seed=s,
                                         log=lambda r, s=s: print("seed", s, r, flush=True))
        acc = float((models.cnn_predict_proba(m, mel[te], norm, dev).argmax(1) == y[te]).mean())
        runs.append({"seed": s, "best_epoch": info["best_epoch"], "valid_acc": info["valid_acc"], "test_acc": round(acc, 4)})
        print(runs[-1], flush=True)
    acc = [r["test_acc"] for r in runs]
    out = {"runs": runs, "test_acc_mean": round(float(np.mean(acc)), 4),
           "test_acc_min": min(acc), "test_acc_max": max(acc)}
    (ROOT / "results" / "cnn_seeds.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    main()
