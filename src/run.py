"""Train and evaluate everything on the artist-filtered split, then repeat on random splits.

Usage:  python -m src.run      (SMOKE=1: few clips and epochs)
Writes results/metrics.json, results/test_predictions.csv and assets/.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

from src import models
from src.data import GENRES, index, random_split

ROOT = Path(__file__).resolve().parent.parent
SMOKE = os.environ.get("SMOKE") == "1"
PROMPT = "This is a {} song."
NAMES = {"blues": "blues", "classical": "classical", "country": "country", "disco": "disco", "hiphop": "hip-hop",
         "jazz": "jazz", "metal": "metal", "pop": "pop", "reggae": "reggae", "rock": "rock"}


def features(df, dev):
    cache = ROOT / "data" / "features.npz"
    if cache.exists():
        z = np.load(cache)
        return z["hand"], z["mel"], z["clap"], list(z["ok"])
    import librosa
    t0 = time.time()
    hand, mel, clap, ok = [], [], [], []
    clap_model = models.Clap(dev)
    for p in df.path:
        try:
            y = models.load(p)
        except Exception as e:                      # GTZAN has a known unreadable file in some copies
            print("unreadable", p, e, flush=True)
            y = None
        ok.append(y is not None)
        y = y if y is not None else np.zeros(int(models.SR * 30), np.float32)
        hand.append(models.handmade(y))
        mel.append(models.log_mel(y))
        clap.append(clap_model.audio_embed([librosa.resample(y, orig_sr=models.SR, target_sr=48000)])[0])
    hand, mel, clap = np.stack(hand), np.stack(mel), np.stack(clap)
    np.savez_compressed(cache, hand=hand, mel=mel, clap=clap, ok=np.array(ok))
    print("features", hand.shape, mel.shape, clap.shape, round(time.time() - t0), "s", flush=True)
    return hand, mel, clap, ok


def evaluate(split, df, hand, mel, clap, text_emb, dev, seed=0, with_cnn=True):
    y = df.label.to_numpy()
    tr, va, te = (np.flatnonzero(split == s) for s in ["train", "valid", "test"])
    res, pred = {}, {}
    m, info = models.fit_svm(hand[tr], y[tr], hand[va], y[va])
    pred["handmade_svm"], res["handmade_svm"] = m.predict(hand[te]), info
    m, info = models.fit_logreg(clap[tr], y[tr], clap[va], y[va])
    pred["clap_probe"], res["clap_probe"] = m.predict(clap[te]), info
    pred["clap_zero_shot"], res["clap_zero_shot"] = (clap[te] @ text_emb.T).argmax(1), {}
    if with_cnn:
        model, norm, info = models.train_cnn(mel[tr], y[tr], mel[va], y[va], dev, epochs=2 if SMOKE else 60,
                                             seed=seed, log=lambda r: print("cnn", r, flush=True))
        pred["cnn"], res["cnn"] = models.cnn_predict_proba(model, mel[te], norm, dev).argmax(1), info
    for k in pred:
        res[k]["test_acc"] = round(float((pred[k] == y[te]).mean()), 4)
    return res, pred, te


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = index()
    hand, mel, clap, ok = features(df, dev)
    df["readable"] = ok
    df.loc[~df.readable, "filtered_split"] = np.nan   # jazz.00054 is corrupt: keep it out of every part
    text_emb = models.Clap(dev).text_embed([PROMPT.format(NAMES[g]) for g in GENRES])
    torch.cuda.empty_cache()                      # CLAP is no longer needed on the GPU
    if SMOKE:
        keep = df.groupby(["filtered_split", "genre"]).head(3).index
        df.loc[~df.index.isin(keep), "filtered_split"] = np.nan

    out = {"clips": len(df), "unreadable": [df.id[i] for i in range(len(df)) if not ok[i]],
           "filtered_split_sizes": df.filtered_split.value_counts().to_dict(),
           "not_used": int(df.filtered_split.isna().sum())}
    out["artist_filtered"], pred, te = evaluate(df.filtered_split.to_numpy(), df, hand, mel, clap, text_emb, dev)
    print("filtered", {k: v["test_acc"] for k, v in out["artist_filtered"].items()}, flush=True)

    y = df.label.to_numpy()
    best = max(pred, key=lambda k: out["artist_filtered"][k]["valid_acc"] if "valid_acc" in out["artist_filtered"][k] else -1)
    out["best_by_validation"] = best
    out["confusion_best"] = confusion_matrix(y[te], pred[best], labels=range(10)).tolist()
    out["per_genre_recall_best"] = {g: round(float((pred[best][y[te] == i] == i).mean()), 4)
                                    for i, g in enumerate(GENRES) if (y[te] == i).any()}

    runs = []
    for seed in range(2 if SMOKE else 5):
        r, _, _ = evaluate(random_split(df, seed=seed).to_numpy(), df, hand, mel, clap, text_emb, dev,
                           seed=seed, with_cnn=seed < (1 if SMOKE else 3))
        runs.append({k: v["test_acc"] for k, v in r.items()})
        print("random", seed, runs[-1], flush=True)
    out["random_splits"] = {k: {"mean": round(float(np.mean([r[k] for r in runs if k in r])), 4),
                                "min": round(float(np.min([r[k] for r in runs if k in r])), 4),
                                "max": round(float(np.max([r[k] for r in runs if k in r])), 4),
                                "runs": int(sum(k in r for r in runs))} for k in runs[0]}

    d = ROOT / "results"
    d.mkdir(exist_ok=True)
    sfx = "_smoke" if SMOKE else ""
    (d / f"metrics{sfx}.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame({"id": df.id.iloc[te].values, "genre": df.genre.iloc[te].values,
                  **{f"pred_{k}": [GENRES[i] for i in v] for k, v in pred.items()}}).to_csv(d / f"test_predictions{sfx}.csv", index=False)
    if not SMOKE:
        from src.plots import confusion, split_chart
        split_chart(out, ROOT / "assets" / "filtered_vs_random.png")
        confusion(out, ROOT / "assets" / "confusion.png")
    print(json.dumps({k: out[k] for k in ["artist_filtered", "random_splits", "best_by_validation"]}, indent=1))
    print("MGC_DONE", flush=True)


if __name__ == "__main__":
    main()
