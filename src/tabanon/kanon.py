"""k-anonymity by full-domain generalisation (global recoding) plus record suppression.

Each quasi-identifier has a small hierarchy, from exact values (level 0) to fully hidden ("*").
The search tries every combination of levels, keeps those where at most `max_suppression` of the
rows fall in groups smaller than k, and picks the one with the lowest information loss, measured with
Iyengar's loss metric (2002): a value generalised into a group covering g of the column's G distinct
values costs (g - 1) / (G - 1), and a suppressed row costs 1 on every quasi-identifier.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

MARRIED = {"Married-civ-spouse", "Married-AF-spouse", "Married-spouse-absent"}
EDUCATION_GROUP = {
    **{e: "No HS diploma" for e in ["Preschool", "1st-4th", "5th-6th", "7th-8th", "9th", "10th", "11th", "12th"]},
    "HS-grad": "HS-grad",
    **{e: "Some college or associate" for e in ["Some-college", "Assoc-acdm", "Assoc-voc"]},
    "Bachelors": "Bachelors",
    **{e: "Postgraduate" for e in ["Masters", "Prof-school", "Doctorate"]},
}
LATIN_AMERICA = {
    "Mexico", "Puerto-Rico", "Cuba", "Jamaica", "Dominican-Republic", "El-Salvador", "Guatemala", "Columbia",
    "Haiti", "Nicaragua", "Peru", "Ecuador", "Trinadad&Tobago", "Honduras", "Outlying-US(Guam-USVI-etc)",
}
EUROPE = {
    "England", "Germany", "Italy", "Poland", "Portugal", "Greece", "France", "Ireland", "Yugoslavia",
    "Hungary", "Scotland", "Holand-Netherlands",
}
ASIA = {"Philippines", "India", "China", "Vietnam", "Japan", "Taiwan", "Iran", "Hong", "Thailand", "Cambodia", "Laos", "South"}


def _band(width: int) -> Callable[[pd.Series], pd.Series]:
    def f(s: pd.Series) -> pd.Series:
        lo = (s.astype(int) // width) * width
        return lo.astype(str) + "-" + (lo + width - 1).astype(str)

    return f


def _region(c: str) -> str:
    if c == "United-States":
        return "United-States"
    if c in LATIN_AMERICA:
        return "Latin America"
    if c in EUROPE:
        return "Europe"
    if c in ASIA:
        return "Asia"
    return "Other or unknown"


STAR = lambda s: pd.Series("*", index=s.index)  # noqa: E731
EXACT = lambda s: s.astype(str)  # noqa: E731

HIERARCHIES: dict[str, list[Callable[[pd.Series], pd.Series]]] = {
    "age": [EXACT, _band(5), _band(10), _band(20), STAR],
    "sex": [EXACT, STAR],
    "race": [EXACT, lambda s: s.where(s == "White", "Non-white"), STAR],
    "marital_status": [EXACT, lambda s: s.map(lambda v: "Married" if v in MARRIED else "Not married"), STAR],
    "native_country": [
        EXACT,
        lambda s: s.map(_region),
        lambda s: s.where(s == "United-States", "Outside US or unknown"),
        STAR,
    ],
    "education": [EXACT, lambda s: s.map(EDUCATION_GROUP), STAR],
}


def generalise(df: pd.DataFrame, levels: dict[str, int]) -> pd.DataFrame:
    out = df.copy()
    for col, lvl in levels.items():
        out[col] = HIERARCHIES[col][lvl](df[col])
    return out


def class_sizes(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Size of the equivalence class (rows sharing every value in cols) that each row belongs to."""
    codes = np.column_stack([pd.factorize(df[c])[0] for c in cols]).astype(np.int64)
    _, inverse, counts = np.unique(codes, axis=0, return_inverse=True, return_counts=True)
    return counts[inverse.ravel()]


@dataclass(frozen=True)
class KAnonResult:
    k: int
    levels: dict[str, int]
    release: pd.DataFrame
    suppressed: int
    information_loss: float

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generalise other records (test set, attack targets) the same way as the release."""
        return generalise(df, self.levels)


def anonymise(
    df: pd.DataFrame,
    k: int,
    qis: list[str],
    max_suppression: float = 0.02,
) -> KAnonResult:
    best = None
    n = len(df)
    codes, losses = {}, {}
    for q in qis:
        codes[q], losses[q] = [], []
        distinct = df[q].nunique()
        for h in HIERARCHIES[q]:
            gen = h(df[q])
            codes[q].append(pd.factorize(gen)[0])
            group = df.groupby(gen)[q].transform("nunique").to_numpy()
            losses[q].append((group - 1) / max(distinct - 1, 1))
    for combo in itertools.product(*[range(len(HIERARCHIES[q])) for q in qis]):
        key = np.column_stack([codes[q][lvl] for q, lvl in zip(qis, combo)]).astype(np.int64)
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        small = counts[inverse.ravel()] < k
        n_sup = int(small.sum())
        if n_sup > max_suppression * n:
            continue
        row_loss = np.mean([losses[q][lvl] for q, lvl in zip(qis, combo)], axis=0)
        loss = float((row_loss[~small].sum() + n_sup) / n)
        cand = (loss, n_sup, combo)
        if best is None or cand[:2] < best[:2]:
            best = cand
    if best is None:
        raise ValueError(f"no generalisation reaches k={k} within {max_suppression:.0%} suppression")
    loss, n_sup, combo = best
    levels = dict(zip(qis, combo))
    gen = generalise(df, levels)
    keep = class_sizes(gen, qis) >= k
    return KAnonResult(k, levels, gen[keep].reset_index(drop=True), n_sup, loss)
