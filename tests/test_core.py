import json

import numpy as np
import pandas as pd
import pytest

from tabanon import kanon, metrics
from tabanon.check import format_report, risk_report
from tabanon.cli import main
from tabanon.data import COLUMNS, DATA_FILE, N_MEMBERS, N_NONMEMBERS, QUASI_IDENTIFIERS, ROOT


def toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(17, 90, n),
            "workclass": rng.choice(["Private", "State-gov", "Self-emp-inc"], n),
            "education": rng.choice(["HS-grad", "Bachelors", "Masters", "11th", "Some-college"], n),
            "marital_status": rng.choice(["Never-married", "Married-civ-spouse", "Divorced"], n),
            "occupation": rng.choice(["Sales", "Exec-managerial", "Craft-repair"], n),
            "relationship": rng.choice(["Husband", "Wife", "Not-in-family"], n),
            "race": rng.choice(["White", "Black", "Asian-Pac-Islander"], n),
            "sex": rng.choice(["Male", "Female"], n),
            "capital_gain": rng.choice([0, 0, 0, 5000], n),
            "capital_loss": np.zeros(n, dtype=int),
            "hours_per_week": rng.integers(10, 70, n),
            "native_country": rng.choice(["United-States", "Mexico", "Germany", "India"], n),
            "income": rng.choice(["<=50K", ">50K"], n, p=[0.75, 0.25]),
        }
    )[COLUMNS]


def test_kanon_every_group_has_k_rows_and_suppression_is_bounded():
    df = toy()
    res = kanon.anonymise(df, k=5, qis=QUASI_IDENTIFIERS, max_suppression=0.05)
    assert kanon.class_sizes(res.release, QUASI_IDENTIFIERS).min() >= 5
    assert res.suppressed <= 0.05 * len(df)
    assert len(res.release) == len(df) - res.suppressed
    # The same scheme must apply to records outside the release.
    assert set(res.transform(toy(50, seed=1))["age"]) <= set(kanon.HIERARCHIES["age"][res.levels["age"]](df["age"]).unique()) | set(
        kanon.HIERARCHIES["age"][res.levels["age"]](toy(50, seed=1)["age"]).unique()
    )


def test_class_sizes():
    df = pd.DataFrame({"a": ["x", "x", "y"], "b": [1, 1, 2]})
    assert kanon.class_sizes(df, ["a", "b"]).tolist() == [2, 2, 1]


def test_closest_distance_is_zero_for_copies_and_counts_mismatches():
    df = toy(50)
    assert np.all(metrics.closest_distance(df, df) == 0)
    other = df.copy()
    other["workclass"] = "Never-seen"
    assert np.all(metrics.closest_distance(df, other) >= 1)


def test_membership_attack_detects_a_verbatim_release():
    members, nonmembers = toy(300, seed=0), toy(300, seed=1)
    res = metrics.membership_attack(members, members, nonmembers)
    assert res["auc"] > 0.9 and res["exact_copy_members"] == 1.0


def test_attribute_inference_and_queries_on_identical_release():
    members, nonmembers = toy(300, seed=0), toy(300, seed=1)
    inf = metrics.attribute_inference(members, members, nonmembers, QUASI_IDENTIFIERS)
    assert inf["accuracy_members"] > inf["accuracy_nonmembers"]
    assert metrics.analyst_queries(members, members)["max_abs_error_pp"] == 0


def test_risk_report_flags_unique_rows_and_identifier_like_columns(tmp_path, capsys):
    df = toy(200)
    df["customer_ref"] = np.arange(len(df))
    rep = risk_report(df, ["age", "sex", "native_country"], k=5)
    assert rep["unique_on_quasi_identifiers"] > 0
    assert "customer_ref" in rep["near_unique_columns"]
    assert "almost unique" in format_report(rep)
    path = tmp_path / "t.csv"
    df.to_csv(path, index=False)
    assert main(["check", str(path), "--qi", "age,sex", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["rows"] == 200


def test_committed_summary_matches_per_release_results():
    from tabanon.bench import summarise

    committed = json.loads((ROOT / "results" / "metrics.json").read_text())["rows"]
    assert summarise()["rows"] == committed
    assert {r["release"] for r in committed} == {"raw", "binned", "k5", "k20", "mst_eps1", "mst_eps3", "mst_eps10"}


@pytest.mark.skipif(not DATA_FILE.exists(), reason="run `tabanon download` first")
def test_deterministic_releases_reproduce_committed_results():
    """raw and k-anonymous releases involve no randomness: rebuilding them must give the committed numbers."""
    from tabanon import bench
    from tabanon.data import load, split

    sp = split(load())
    assert len(sp.members) == N_MEMBERS and len(sp.nonmembers) == N_NONMEMBERS
    for name in ["raw", "k5"]:
        committed = json.loads((ROOT / "results" / "releases" / f"{name}.json").read_text())
        rel, transform, info = bench.build(name, sp, {})
        m_t, n_t = bench._targets(sp)
        assert len(rel) == committed["rows"]
        assert info.get("levels") == committed.get("levels")
        assert metrics.membership_attack(rel, transform(m_t), transform(n_t)) == committed["membership_attack"]
        assert metrics.singled_out(rel, QUASI_IDENTIFIERS, N_MEMBERS) == committed["singled_out"]
        # Gradient boosting can move in the last digit across scikit-learn versions.
        assert metrics.utility(rel, transform(sp.test))["auc"] == pytest.approx(committed["utility"]["auc"], abs=0.005)
