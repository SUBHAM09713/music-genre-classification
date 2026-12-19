import numpy as np
import pandas as pd

from src.data import GENRES, clip_id, random_split, read_split


def test_clip_id():
    assert clip_id("blues/blues.00029.wav") == "blues.00029"
    assert clip_id("/x/genres/jazz/jazz.00054.au") == "jazz.00054"


def test_filtered_split_files_are_disjoint_and_sized():
    parts = {s: read_split(s) for s in ["train", "valid", "test"]}
    assert [len(parts[s]) for s in ["train", "valid", "test"]] == [443, 197, 290]
    assert not set(parts["train"]) & set(parts["test"])
    assert not set(parts["train"]) & set(parts["valid"])
    assert not set(parts["valid"]) & set(parts["test"])
    assert {p.split(".")[0] for p in parts["test"]} == set(GENRES)


def test_random_split_same_sizes_on_filtered_clips():
    ids = [f"{g}.{i:05d}" for g in GENRES for i in range(100)]
    df = pd.DataFrame({"id": ids, "label": [GENRES.index(i.split(".")[0]) for i in ids]})
    part = {c: s for s in ["train", "valid", "test"] for c in read_split(s)}
    df["filtered_split"] = df.id.map(part)
    s = random_split(df, seed=1)
    assert s.value_counts().to_dict() == {"train": 443, "test": 290, "valid": 197}
    assert s[df.filtered_split.isna()].isna().all()
