"""Utility and privacy measurements that apply to every kind of release."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from .data import COLUMNS, TARGET

# Distance scale for numeric columns left exact in a release: a difference of a full public range counts as 1.
SCALES = {
    "age": lambda v: v / 73.0,
    "hours_per_week": lambda v: v / 98.0,
    "capital_gain": lambda v: np.log1p(v) / np.log1p(99_999),
    "capital_loss": lambda v: np.log1p(v) / np.log1p(4_356),
}


def _numeric(df: pd.DataFrame) -> list[str]:
    return [c for c in COLUMNS if c != TARGET and pd.api.types.is_numeric_dtype(df[c])]


def utility(release: pd.DataFrame, test: pd.DataFrame, seed: int = 0) -> dict:
    """Train on the release, score on real held-out people expressed in the release's format."""
    feats = [c for c in COLUMNS if c != TARGET]
    num = set(_numeric(release))
    X_tr, X_te = pd.DataFrame(index=release.index), pd.DataFrame(index=test.index)
    for c in feats:
        if c in num:
            X_tr[c], X_te[c] = release[c].astype(float), test[c].astype(float)
        else:
            cats = pd.Index(sorted(set(release[c]) | set(test[c])))
            X_tr[c] = cats.get_indexer(release[c])
            X_te[c] = cats.get_indexer(test[c])
    y_tr = (release[TARGET] == ">50K").to_numpy()
    y_te = (test[TARGET] == ">50K").to_numpy()
    model = HistGradientBoostingClassifier(
        categorical_features=[c not in num for c in feats], random_state=seed, max_iter=300
    )
    model.fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    return {"auc": round(float(roc_auc_score(y_te, p)), 4), "accuracy": round(float(accuracy_score(y_te, p >= 0.5)), 4)}


def _encode(release: pd.DataFrame, targets: pd.DataFrame):
    num = [c for c in _numeric(release)]
    cat = [c for c in COLUMNS if c not in num]
    rc = np.empty((len(release), len(cat)), dtype=np.int32)
    tc = np.empty((len(targets), len(cat)), dtype=np.int32)
    for j, c in enumerate(cat):
        cats = pd.Index(sorted(set(release[c].astype(str)) | set(targets[c].astype(str))))
        rc[:, j] = cats.get_indexer(release[c].astype(str))
        tc[:, j] = cats.get_indexer(targets[c].astype(str))
    rn = np.column_stack([SCALES[c](release[c].to_numpy(float)) for c in num]).astype(np.float32) if num else None
    tn = np.column_stack([SCALES[c](targets[c].to_numpy(float)) for c in num]).astype(np.float32) if num else None
    return rc, tc, rn, tn


def closest_distance(release: pd.DataFrame, targets: pd.DataFrame, chunk: int = 200) -> np.ndarray:
    """Distance from each target to its nearest released row: mismatched categorical columns
    plus scaled absolute differences on numeric columns (capped at 1 per column)."""
    rc, tc, rn, tn = _encode(release, targets)
    out = np.empty(len(targets), dtype=np.float32)
    for i in range(0, len(targets), chunk):
        d = (tc[i : i + chunk, None, :] != rc[None, :, :]).sum(axis=2).astype(np.float32)
        if rn is not None:
            d += np.minimum(np.abs(tn[i : i + chunk, None, :] - rn[None, :, :]), 1.0).sum(axis=2)
        out[i : i + chunk] = d.min(axis=1)
    return out


def membership_attack(release: pd.DataFrame, members: pd.DataFrame, nonmembers: pd.DataFrame, seed: int = 0) -> dict:
    """Attacker holds a person's full record and asks: is this person in the shared table?
    Score = minus the distance to the closest released row. AUC 0.5 means the release gives no signal."""
    dm = closest_distance(release, members)
    dn = closest_distance(release, nonmembers)
    y = np.r_[np.ones(len(dm)), np.zeros(len(dn))]
    s = -np.r_[dm, dn]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(500):
        im = rng.integers(0, len(dm), len(dm))
        inn = rng.integers(0, len(dn), len(dn))
        boot.append(roc_auc_score(np.r_[np.ones(len(im)), np.zeros(len(inn))], -np.r_[dm[im], dn[inn]]))
    return {
        "auc": round(float(roc_auc_score(y, s)), 4),
        "auc_ci95": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
        "exact_copy_members": round(float((dm == 0).mean()), 4),
        "exact_copy_nonmembers": round(float((dn == 0).mean()), 4),
    }


def singled_out(release: pd.DataFrame, qis: list[str], n_members: int) -> dict:
    """Share of the original people whose quasi-identifiers match exactly one released row.
    Only meaningful when every released row is a real person."""
    from .kanon import class_sizes

    sizes = class_sizes(release, qis)
    return {
        "unique_rows": int((sizes == 1).sum()),
        "share_of_people": round(float((sizes == 1).sum() / n_members), 4),
        "smallest_group": int(sizes.min()),
    }


QUERY_COLUMNS = ["education", "marital_status", "sex"]


def _coarse(df: pd.DataFrame) -> pd.DataFrame:
    """Express education and marital status at the group level every release can answer."""
    from .kanon import EDUCATION_GROUP, MARRIED

    out = pd.DataFrame(index=df.index)
    out["education"] = df["education"].map(lambda v: EDUCATION_GROUP.get(v, v))
    out["marital_status"] = df["marital_status"].map(
        lambda v: v if v in ("Married", "Not married") else ("Married" if v in MARRIED else "Not married")
    )
    out["sex"] = df["sex"]
    out["high_income"] = (df[TARGET] == ">50K").astype(float)
    return out


def analyst_queries(release: pd.DataFrame, members: pd.DataFrame) -> dict:
    """Share earning over 50K by education group, by married/not married and by sex, in the release
    versus the 16,000 real people it was made from. Error in percentage points."""
    rel, real = _coarse(release), _coarse(members)
    rates, errors = {}, []
    for col in QUERY_COLUMNS:
        r_real = real.groupby(col)["high_income"].mean()
        r_rel = rel.groupby(col)["high_income"].mean().reindex(r_real.index)
        for g in r_real.index:
            rates[f"{col}={g}"] = {"real": round(float(r_real[g]), 4), "release": round(float(r_rel[g]), 4)}
            errors.append(abs(r_rel[g] - r_real[g]) * 100)
    return {"mean_abs_error_pp": round(float(np.mean(errors)), 2), "max_abs_error_pp": round(float(np.max(errors)), 2), "rates": rates}


def attribute_inference(release: pd.DataFrame, members: pd.DataFrame, nonmembers: pd.DataFrame, qis: list[str]) -> dict:
    """Attacker knows a person's quasi-identifiers and reads the release to guess whether they earn over 50K:
    majority income among released rows with the same quasi-identifiers (overall majority if none match).
    The advantage is accuracy on people in the table minus accuracy on people who are not."""
    key = lambda d: d[qis].astype(str).agg("|".join, axis=1)  # noqa: E731
    rate = (release[TARGET] == ">50K").groupby(key(release)).mean()
    fallback = float((release[TARGET] == ">50K").mean())

    def acc(d: pd.DataFrame) -> float:
        guess = key(d).map(rate).fillna(fallback).to_numpy() > 0.5
        return float((guess == (d[TARGET] == ">50K").to_numpy()).mean())

    am, an = acc(members), acc(nonmembers)
    return {"accuracy_members": round(am, 4), "accuracy_nonmembers": round(an, 4), "advantage_pp": round((am - an) * 100, 2)}
