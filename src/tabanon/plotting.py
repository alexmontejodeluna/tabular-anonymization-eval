from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import ROOT  # noqa: E402

LABELS = {
    "raw": "Original rows",
    "binned": "Numbers in bands",
    "k5": "k-anonymity, k = 5",
    "k20": "k-anonymity, k = 20",
    "mst_eps1": "DP synthetic (MST), ε = 1",
    "mst_eps3": "DP synthetic (MST), ε = 3",
    "mst_eps10": "DP synthetic (MST), ε = 10",
    "aim_eps1": "DP synthetic (AIM), ε = 1",
    "aim_eps3": "DP synthetic (AIM), ε = 3",
    "aim_eps10": "DP synthetic (AIM), ε = 10",
}
COLORS = {"raw": "#9aa0a6", "binned": "#9aa0a6", "k": "#257de0", "mst": "#f47230", "aim": "#7c4dbd"}


def _color(name: str) -> str:
    if name in ("raw", "binned"):
        return COLORS["raw"]
    return COLORS[name.split("_")[0][:3] if not name.startswith("k") else "k"]


def plot() -> str:
    rows = json.loads((ROOT / "results" / "metrics.json").read_text())["rows"]
    rows = rows[::-1]
    names = [LABELS.get(r["release"], r["release"]) for r in rows]
    colors = [_color(r["release"]) for r in rows]
    panels = [
        ("Membership attack AUC\n(0.5 = no signal)", "attack_auc", "attack_auc_sd", (0.4, 1.0), "{:.2f}"),
        ("Income model AUC on real\nheld-out people", "utility_auc", "utility_auc_sd", (0.5, 1.0), "{:.3f}"),
        ("Error in share over 50K\nby group (points, mean)", "query_error_pp", None, (0, 14), "{:.1f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.48 * len(rows) + 1.6), sharey=True)
    for ax, (title, key, sd, lim, fmt) in zip(axes, panels):
        vals = [r[key] for r in rows]
        errs = [r[sd] if sd and r["runs"] > 1 else 0 for r in rows]
        ax.barh(names, vals, color=colors)
        for i, (v, e) in enumerate(zip(vals, errs)):
            if e:
                ax.errorbar(v, i, xerr=e, color="#202124", lw=1, capsize=2)
            ax.text(v + e + (lim[1] - lim[0]) * 0.012, i, fmt.format(v), va="center", fontsize=9)
        ax.set_xlim(*lim)
        ax.set_title(title, fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].axvline(0.5, color="#5f6368", lw=0.8, ls="--")
    fig.suptitle(
        "Sharing 16,000 census records: what each release keeps and what it gives away",
        x=0.01, ha="left", fontsize=12, fontweight="bold",
    )
    fig.text(
        0.01, 0.005,
        "UCI Adult (CC BY 4.0). Attack: 2,000 members vs 2,000 non-members, distance to the closest released row. "
        "Error bars: SD over 3 synthesis runs.",
        fontsize=8, color="#5f6368",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out = ROOT / "assets" / "anonymization_overview.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    return str(out)
