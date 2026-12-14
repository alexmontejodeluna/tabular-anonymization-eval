"""The UCI Adult census extract, the public schema, and the fixed train/attack/test split."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Original UCI file (Becker & Kohavi, 1996, CC BY 4.0), mirrored in the SHAP repository at a pinned commit.
URL = "https://raw.githubusercontent.com/shap/shap/f2ce12ae88a83ce8d90ee20082f0ec0e6ba3d603/data/adult.data"
SHA256 = "df25a4e32ed6f1bd4b3910d21a7bd661a09061eced7cb45555a519d9667cc87b"
ROOT = Path(os.environ.get("TABANON_HOME", Path(__file__).resolve().parents[2]))
DATA_FILE = ROOT / "data" / "adult.data"

RAW_COLUMNS = (
    "age workclass fnlwgt education education_num marital_status occupation relationship "
    "race sex capital_gain capital_loss hours_per_week native_country income"
).split()
# fnlwgt is a survey weight, not a person attribute, and is close to unique per row; education_num duplicates education.
DROPPED = ["fnlwgt", "education_num"]
COLUMNS = [c for c in RAW_COLUMNS if c not in DROPPED]
NUMERIC = ["age", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = [c for c in COLUMNS if c not in NUMERIC]
TARGET = "income"

# What an outsider could plausibly know about a person: the classic quasi-identifiers available in this table.
QUASI_IDENTIFIERS = ["age", "sex", "race", "marital_status", "native_country", "education"]

# Fixed, data-independent bins (public knowledge), used by the binned release and by the DP synthesizer.
BINS = {
    "age": [16, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90],
    "hours_per_week": [0, 20, 30, 39, 40, 45, 50, 60, 99],
    "capital_gain": [-1, 0, 3000, 5000, 10000, 20000, 99999],
    "capital_loss": [-1, 0, 1500, 2000, 5000],
}

# Sizes of the three disjoint parts of the 32,561 rows.
N_MEMBERS = 16_000  # the table a company would want to share
N_NONMEMBERS = 6_000  # people known NOT to be in that table, used only by the membership attack
# the remaining 10,561 rows are the test set for downstream utility


def fetch(path: Path = DATA_FILE) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"unexpected checksum for {path}: {digest}")
    return path


def load(path: Path = DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, names=RAW_COLUMNS, skipinitialspace=True)
    df = df.drop(columns=DROPPED)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str)
    for c in NUMERIC:
        df[c] = df[c].astype(int)
    return df


def public_categories(df: pd.DataFrame) -> dict[str, list[str]]:
    """Category lists of the categorical columns. In Adult they match the published codebook."""
    return {c: sorted(df[c].unique()) for c in CATEGORICAL}


def bin_labels(col: str) -> list[str]:
    edges = BINS[col]
    return [f"{lo + 1}-{hi}" for lo, hi in zip(edges[:-1], edges[1:])]


def to_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Replace every numeric column by its fixed public bin."""
    out = df.copy()
    for c in NUMERIC:
        out[c] = pd.cut(df[c], BINS[c], labels=bin_labels(c)).astype(str)
    return out


@dataclass(frozen=True)
class Split:
    members: pd.DataFrame
    nonmembers: pd.DataFrame
    test: pd.DataFrame


def split(df: pd.DataFrame, seed: int = 0) -> Split:
    idx = np.random.default_rng(seed).permutation(len(df))
    a, b = N_MEMBERS, N_MEMBERS + N_NONMEMBERS
    part = lambda ix: df.iloc[ix].reset_index(drop=True)  # noqa: E731
    return Split(part(idx[:a]), part(idx[a:b]), part(idx[b:]))
