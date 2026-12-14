"""A quick re-identification risk report for any CSV, before it leaves the company."""

from __future__ import annotations

import pandas as pd

from .kanon import class_sizes


def risk_report(df: pd.DataFrame, qis: list[str], k: int = 5, near_unique: float = 0.5) -> dict:
    missing = [q for q in qis if q not in df.columns]
    if missing:
        raise ValueError(f"columns not found: {', '.join(missing)}")
    sizes = class_sizes(df.astype(str), qis)
    n = len(df)
    distinct = {c: df[c].nunique() / n for c in df.columns}
    return {
        "rows": n,
        "quasi_identifiers": qis,
        "unique_on_quasi_identifiers": int((sizes == 1).sum()),
        "unique_share": round(float((sizes == 1).mean()), 4),
        "smallest_group": int(sizes.min()),
        f"rows_in_groups_below_k{k}": int((sizes < k).sum()),
        f"share_below_k{k}": round(float((sizes < k).mean()), 4),
        # Columns with mostly distinct values behave like identifiers even if nobody labelled them as such.
        "near_unique_columns": {c: round(v, 3) for c, v in sorted(distinct.items(), key=lambda x: -x[1]) if v >= near_unique},
    }


def format_report(r: dict) -> str:
    k_key = next(key for key in r if key.startswith("rows_in_groups_below_k"))
    k = k_key.rsplit("k", 1)[1]
    lines = [
        f"Rows: {r['rows']:,}",
        f"Quasi-identifiers: {', '.join(r['quasi_identifiers'])}",
        f"Unique on those columns: {r['unique_on_quasi_identifiers']:,} rows ({r['unique_share']:.1%})",
        f"Smallest group: {r['smallest_group']}",
        f"Rows in groups smaller than {k}: {r[k_key]:,} ({r['share_below_k' + k]:.1%})",
    ]
    if r["near_unique_columns"]:
        cols = ", ".join(f"{c} ({v:.0%} distinct)" for c, v in r["near_unique_columns"].items())
        lines.append(f"Columns that are almost unique per row: {cols}")
    return "\n".join(lines)
