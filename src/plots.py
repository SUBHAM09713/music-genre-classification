import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import GENRES

NAMES = {"handmade_svm": "hand-made features\n+ SVM", "cnn": "CNN on log-mel\n(from scratch)",
         "clap_zero_shot": "CLAP zero-shot\n(no training)", "clap_probe": "CLAP embeddings\n+ logistic reg."}


def split_chart(res, path):
    path.parent.mkdir(exist_ok=True)
    ms = [m for m in NAMES if m in res["artist_filtered"]]
    f = [res["artist_filtered"][m]["test_acc"] * 100 for m in ms]
    r = [res["random_splits"][m]["mean"] * 100 for m in ms]
    lo = [res["random_splits"][m]["min"] * 100 for m in ms]
    hi = [res["random_splits"][m]["max"] * 100 for m in ms]
    x = np.arange(len(ms))
    fig, ax = plt.subplots(figsize=(7, 3.9), dpi=120)
    b1 = ax.bar(x - 0.2, r, 0.4, color="#cccccc", label="random split, same clips (mean; bar = min-max)",
                yerr=[np.array(r) - lo, np.array(hi) - r], capsize=3, error_kw={"lw": 1, "ecolor": "#777"})
    b2 = ax.bar(x + 0.2, f, 0.4, color="#2a6fb0", label="artist-filtered split (no shared artists)")
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.0f}", (b.get_x() + b.get_width() / 2, 2), ha="center",
                        fontsize=8, color="white" if bars is b2 else "black")
    ax.axhline(10, color="#999", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES[m] for m in ms], fontsize=8)
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def confusion(res, path):
    cm = np.array(res["confusion_best"], dtype=float)
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.8, 5), dpi=120)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if cm[i, j] >= 0.005:
                ax.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xticks(range(10))
    ax.set_xticklabels(GENRES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(10))
    ax.set_yticklabels(GENRES, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{NAMES[res['best_by_validation']].replace(chr(10), ' ')}: artist-filtered test set (%)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
