from pathlib import Path
from urllib.request import urlopen
from io import BytesIO
from zipfile import ZipFile
import pandas as pd
import numpy as np

URL = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
NAMES = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]
COLS = ["engine", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"sensor_{i}" for i in range(1, 22)]

def download(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if all((root / n).exists() for n in NAMES):
        return
    with urlopen(URL, timeout=90) as response:
        archive = ZipFile(BytesIO(response.read()))
    nested = [n for n in archive.namelist() if n.endswith("CMAPSSData.zip")]
    if nested:
        archive = ZipFile(BytesIO(archive.read(nested[0])))
    for name in NAMES:
        member = next(n for n in archive.namelist() if Path(n).name == name)
        (root / name).write_bytes(archive.read(member))

def load(root="data/raw"):
    download(root)
    root = Path(root)
    train, test = [pd.read_csv(root / n, sep=r"\s+", header=None, names=COLS) for n in NAMES[:2]]
    labels = pd.read_csv(root / NAMES[2], sep=r"\s+", header=None)[0]
    for frame, count in [(train, 20631), (test, 13096)]:
        assert frame.shape == (count, 26)
        assert frame.engine.nunique() == 100
        assert not frame.isna().any().any()
        assert not frame.duplicated(["engine", "cycle"]).any()
    assert len(labels) == 100
    train = train.sort_values(["engine", "cycle"]).reset_index(drop=True)
    test = test.sort_values(["engine", "cycle"]).reset_index(drop=True)
    train["rul"] = train.groupby("engine").cycle.transform("max") - train.cycle
    endpoints = pd.Series(labels.to_numpy(), index=sorted(test.engine.unique()))
    test["rul"] = test.groupby("engine").cycle.transform("max") - test.cycle + test.engine.map(endpoints)
    return train, test

def features(frame, signals, rolling=False):
    out = frame[["cycle"] + signals].copy()
    if rolling:
        for col in signals:
            grouped = frame.groupby("engine")[col]
            out[col + "_mean5"] = grouped.transform(lambda s: s.rolling(5, min_periods=1).mean())
            out[col + "_mean15"] = grouped.transform(lambda s: s.rolling(15, min_periods=1).mean())
            out[col + "_delta5"] = frame[col] - grouped.shift(5).fillna(frame[col])
    return out
