"""GTZAN: 1,000 30-second clips, 10 genres x 100 (Tzanetakis & Cook, 2002).

GTZAN has well-documented faults (Sturm, 2013): exact and near-duplicate clips, several clips
from the same artist or album spread across the dataset, and a few mislabelled or distorted
clips. A random split therefore puts the same song or artist on both sides, and scores look
better than they are.

The headline split here is the "fault-filtered" artist-aware split of Kereliuk, Sigtia & Sturm
(2015), from https://github.com/coreyker/dnn-mgr (copied in splits/): 443 train, 197 validation,
290 test clips, no artist shared across parts, 70 faulty clips removed. For comparison, the same
930 clips are also split at random with the same sizes.
"""

import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz"
ROOT = Path(__file__).resolve().parent.parent
GENRES = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]


def download():
    out = ROOT / "data" / "gtzan"
    if not out.exists():
        tgz = ROOT / "data" / "gtzan.tar.gz"
        if not tgz.exists():
            import urllib.request
            tgz.parent.mkdir(exist_ok=True)
            urllib.request.urlretrieve(URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(out, filter="data")
    return out


def clip_id(path: str) -> str:
    """'blues/blues.00029.wav' or '.../blues.00029.au' -> 'blues.00029'."""
    name = Path(path).name
    return name.rsplit(".", 1)[0] if name.count(".") >= 2 else name


def read_split(name: str):
    return [clip_id(l.strip()) for l in (ROOT / "splits" / f"{name}_filtered.txt").read_text().splitlines() if l.strip()]


def index() -> pd.DataFrame:
    # the archive was made on a Mac: skip its hidden "._name" metadata files
    files = {clip_id(str(f)): str(f) for f in download().rglob("*")
             if f.suffix in (".au", ".wav") and not f.name.startswith(".")}
    rows = [{"id": k, "path": v, "genre": k.split(".")[0], "label": GENRES.index(k.split(".")[0])}
            for k, v in sorted(files.items())]
    df = pd.DataFrame(rows)
    assert len(df) == 1000, len(df)
    part = {c: s for s in ["train", "valid", "test"] for c in read_split(s)}
    df["filtered_split"] = df.id.map(part)          # NaN = excluded as faulty
    return df


def random_split(df: pd.DataFrame, seed=0):
    """Same clips and part sizes as the filtered split, assigned at random (stratified by genre)."""
    from sklearn.model_selection import train_test_split
    d = df[df.filtered_split.notna()]
    sizes = [int((d.filtered_split == s).sum()) for s in ["train", "valid", "test"]]
    tr, rest = train_test_split(d.index, train_size=sizes[0], stratify=d.label, random_state=seed)
    va, te = train_test_split(rest, train_size=sizes[1], stratify=d.label[rest], random_state=seed)
    s = pd.Series(np.nan, index=df.index, dtype=object)
    s[tr], s[va], s[te] = "train", "valid", "test"
    return s
