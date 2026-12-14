"""Build every release from the same 16,000 people and measure it the same way."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import kanon, metrics
from .data import QUASI_IDENTIFIERS, ROOT, Split, load, public_categories, split, to_bins

RESULTS = ROOT / "results"
N_TARGETS = 2_000  # members and non-members each, for the membership attack
EPSILONS = [1.0, 3.0, 10.0]
RUNS = [0, 1, 2]  # MST noise comes from a secure generator that cannot be seeded, so each run differs
K_VALUES = [5, 20]


def releases() -> list[str]:
    names = ["raw", "binned"] + [f"k{k}" for k in K_VALUES]
    names += [f"mst_eps{e:g}_run{r}" for e in EPSILONS for r in RUNS]
    return names


def _targets(sp: Split) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(1)
    m = sp.members.iloc[rng.choice(len(sp.members), N_TARGETS, replace=False)].reset_index(drop=True)
    n = sp.nonmembers.iloc[rng.choice(len(sp.nonmembers), N_TARGETS, replace=False)].reset_index(drop=True)
    return m, n


def build(name: str, sp: Split, categories: dict):
    """Return (released table, function mapping real records into the release's format, extra info)."""
    if name == "raw":
        return sp.members, (lambda d: d), {}
    if name == "binned":
        return to_bins(sp.members), to_bins, {}
    if name.startswith("k"):
        res = kanon.anonymise(sp.members, int(name[1:]), QUASI_IDENTIFIERS)
        info = {"levels": res.levels, "suppressed_rows": res.suppressed, "information_loss": round(res.information_loss, 4)}
        return res.release, res.transform, info
    if name.startswith("mst_"):
        from .synth import DELTA, mst_release, public_domain

        eps = float(name.split("_")[1][3:])
        run = int(name.split("_")[2][3:])
        rel = mst_release(sp.members, public_domain(categories), eps, run)
        return rel, to_bins, {"epsilon": eps, "delta": DELTA, "run": run}
    raise ValueError(name)


def run_one(name: str, force: bool = False) -> dict:
    out = RESULTS / "releases" / f"{name}.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    df = load()
    sp = split(df)
    categories = public_categories(df)
    t0 = time.time()
    rel, transform, info = build(name, sp, categories)
    build_s = time.time() - t0
    m_t, n_t = _targets(sp)
    rec = {
        "release": name,
        "rows": len(rel),
        "build_seconds": round(build_s, 1),
        **info,
        "utility": metrics.utility(rel, transform(sp.test)),
        "membership_attack": metrics.membership_attack(rel, transform(m_t), transform(n_t)),
        "attribute_inference": metrics.attribute_inference(rel, transform(m_t), transform(n_t), QUASI_IDENTIFIERS),
        "analyst_queries": metrics.analyst_queries(rel, sp.members),
    }
    if not name.startswith("mst_"):
        rec["singled_out"] = metrics.singled_out(rel, QUASI_IDENTIFIERS, len(sp.members))
    if name == "mst_eps1_run0":
        sample = RESULTS / "samples" / "mst_eps1_run0.csv.gz"
        sample.parent.mkdir(parents=True, exist_ok=True)
        rel.to_csv(sample, index=False, compression={"method": "gzip", "mtime": 0})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def summarise() -> dict:
    recs = {p.stem: json.loads(p.read_text()) for p in sorted((RESULTS / "releases").glob("*.json"))}
    rows = []
    groups: dict[str, list[dict]] = {}
    for name, r in recs.items():
        key = name.rsplit("_run", 1)[0] if name.startswith("mst_") else name
        groups.setdefault(key, []).append(r)
    order = ["raw", "binned"] + [f"k{k}" for k in K_VALUES] + [f"mst_eps{e:g}" for e in EPSILONS]
    for key in [k for k in order if k in groups]:
        g = groups[key]
        val = lambda f: [f(r) for r in g]  # noqa: E731
        row = {
            "release": key,
            "runs": len(g),
            "rows": int(np.mean(val(lambda r: r["rows"]))),
            "utility_auc": round(float(np.mean(val(lambda r: r["utility"]["auc"]))), 4),
            "utility_auc_sd": round(float(np.std(val(lambda r: r["utility"]["auc"]))), 4),
            "utility_accuracy": round(float(np.mean(val(lambda r: r["utility"]["accuracy"]))), 4),
            "attack_auc": round(float(np.mean(val(lambda r: r["membership_attack"]["auc"]))), 4),
            "attack_auc_sd": round(float(np.std(val(lambda r: r["membership_attack"]["auc"]))), 4),
            "attack_auc_ci95": g[0]["membership_attack"]["auc_ci95"] if len(g) == 1 else None,
            "exact_copy_members": round(float(np.mean(val(lambda r: r["membership_attack"]["exact_copy_members"]))), 4),
            "exact_copy_nonmembers": round(
                float(np.mean(val(lambda r: r["membership_attack"]["exact_copy_nonmembers"]))), 4
            ),
            "inference_advantage_pp": round(float(np.mean(val(lambda r: r["attribute_inference"]["advantage_pp"]))), 2),
            "query_error_pp": round(float(np.mean(val(lambda r: r["analyst_queries"]["mean_abs_error_pp"]))), 2),
            "query_max_error_pp": round(float(np.mean(val(lambda r: r["analyst_queries"]["max_abs_error_pp"]))), 2),
            "singled_out_share": g[0].get("singled_out", {}).get("share_of_people"),
            "suppressed_rows": g[0].get("suppressed_rows"),
            "epsilon": g[0].get("epsilon"),
        }
        rows.append(row)
    summary = {"rows": rows, "releases": recs}
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.DataFrame(rows).drop(columns=["attack_auc_ci95"]).to_csv(RESULTS / "summary.csv", index=False)
    return summary
