"""check_fidelity: the surrogate against the caller's model, on the caller's rows, locally."""
import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, r2_score

import proxyml
import proxyml.client as client
from tests.test_local_inference import EXPORT, server  # noqa: F401  (fails if a row is posted)


def frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"income": rng.normal(50000, 10000, n), "city": rng.choice(["a", "b"], n)})


def model(threshold=55000):
    return lambda f: np.where(f["income"] >= threshold, "yes", "no")


@pytest.fixture
def export(monkeypatch):
    """A private copy of the export the fake server returns."""
    changed = copy.deepcopy(EXPORT)
    for key in changed:
        monkeypatch.setitem(EXPORT, key, changed[key])
    monkeypatch.setitem(EXPORT, "metrics", {"f1": 0.95, "accuracy": 0.95})
    return EXPORT


def test_matches_sklearn_and_reports_the_difference(export):
    df = frame()
    result = proxyml.check_fidelity(df, model())
    expected, answers = model()(df), client.predict_batch(df.values.tolist())["predictions"]
    assert result["metrics"]["accuracy"] == pytest.approx(accuracy_score(expected, answers))
    assert result["metrics"]["f1"] == pytest.approx(f1_score(expected, answers, average="weighted"))
    assert result["reported_metrics"] == {"f1": 0.95, "accuracy": 0.95}
    assert result["difference"]["f1"] == pytest.approx(result["metrics"]["f1"] - 0.95)
    assert (result["n_rows"], result["n_skipped"]) == (200, 0)
    assert result["majority_share"] == pytest.approx(np.mean(expected == "no"))


def test_model_gets_the_callers_columns_and_only_scorable_rows(export):
    df = frame(100)
    df.insert(0, "note", "x")
    df["approved"] = 1
    df.index = [7] * 100
    df.iloc[3, df.columns.get_loc("income")] = np.nan
    df = df[["approved", "city", "note", "income"]]
    seen = []

    def spy(f):
        seen.append(f)
        return model()(f)

    result = proxyml.check_fidelity(df, spy, target_col="approved")
    assert list(seen[0].columns) == ["city", "note", "income"] and len(seen[0]) == 99
    assert (result["n_rows"], result["n_skipped"]) == (99, 1)
    assert "income" in result["warnings"][0]
    clean = proxyml.check_fidelity(df.iloc[[i for i in range(100) if i != 3]], model())
    assert result["metrics"] == clean["metrics"]


def test_reads_a_csv(export, tmp_path):
    frame().to_csv(tmp_path / "d.csv", index=False)
    assert proxyml.check_fidelity(tmp_path / "d.csv", model())["n_rows"] == 200


@pytest.mark.parametrize("classes, convert", [
    (["0", "1"], int), (["0", "1"], float), (["False", "True"], bool), (["0", "1"], str),
])
def test_labels_are_matched_whatever_their_type(export, monkeypatch, classes, convert):
    monkeypatch.setitem(export, "classes", classes)

    def answers(f):  # exactly the surrogate's rule
        score = 2 * (f["income"] - 50000) / 10000 + np.where(f["city"] == "a", 0.5, -0.5)
        return [convert(int(s > 0)) for s in score]

    assert proxyml.check_fidelity(frame(), answers)["metrics"] == {"f1": 1.0, "accuracy": 1.0}


def test_an_unknown_class_is_a_disagreement_and_the_wrong_labels_an_error(export):
    result = proxyml.check_fidelity(frame(), lambda f: ["maybe"] * 50 + ["no"] * 150)
    assert result["metrics"]["accuracy"] <= 0.75
    assert any("maybe" in w for w in result["warnings"])
    with pytest.raises(ValueError, match="None of the model's answers"):
        proxyml.check_fidelity(frame(), lambda f: ["approve"] * len(f))


def test_warns_when_no_better_than_the_majority(export):
    result = proxyml.check_fidelity(frame(), model(65000))
    assert result["majority_share"] > 0.9
    assert any("no better than always answering 'no'" in w for w in result["warnings"])


def test_failures_are_not_hidden(export):
    def broken(f):
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        proxyml.check_fidelity(frame(), broken)
    with pytest.raises(ValueError, match="3 predictions for 200 rows"):
        proxyml.check_fidelity(frame(), lambda f: ["no"] * 3)
    with pytest.raises(ValueError, match="city"):
        proxyml.check_fidelity(frame()[["income"]], model())
    with pytest.raises(ValueError, match="No row can be scored"):
        proxyml.check_fidelity(frame().assign(income=np.nan), model())
    with pytest.raises(ValueError, match="empty"):
        proxyml.check_fidelity(frame(0), model())


def test_missing_reported_metrics_and_unavailable_model(export, monkeypatch):
    monkeypatch.setitem(export, "metrics", None)
    result = proxyml.check_fidelity(frame(), model())
    assert result["reported_metrics"] is None and result["difference"] == {}
    monkeypatch.setattr(client, "_load_surrogate", lambda version: None)
    assert proxyml.check_fidelity(frame(), model()) is None


@pytest.fixture
def regression(export, monkeypatch):
    monkeypatch.setitem(export, "task", "regression")
    monkeypatch.setitem(export, "classes", None)
    monkeypatch.setitem(export, "metrics", {"r2": 0.9})
    return export


def test_regression(regression):
    df = frame()
    result = proxyml.check_fidelity(df, lambda f: f["income"] / 5000 - 10)
    answers = client.predict_batch(df.values.tolist())["predictions"]
    assert result["metrics"]["r2"] == pytest.approx(r2_score(df["income"] / 5000 - 10, answers))
    assert "majority_share" not in result and result["difference"]["r2"] == pytest.approx(result["metrics"]["r2"] - 0.9)
    flat = proxyml.check_fidelity(df, lambda f: np.full(len(f), 0.1))
    assert flat["metrics"] == {"r2": None} and flat["difference"] == {}
    assert any("undefined" in w for w in flat["warnings"])
    with pytest.raises(ValueError, match="missing or infinite"):
        proxyml.check_fidelity(df, lambda f: np.full(len(f), np.nan))


def test_array_columns_reach_the_model_but_not_the_surrogate(export, monkeypatch):
    schema = export["schema_definition"] + [
        {"name": "emb", "type": "array", "width": 2, "mean": [0.0, 0.0], "std": [1.0, 1.0], "rms_radius": 1.4}]
    monkeypatch.setitem(export, "schema_definition", schema)
    df = frame(50)
    df["emb"] = [np.ones(2) for _ in range(49)] + [None]
    seen = []
    result = proxyml.check_fidelity(df, lambda f: seen.append(f) or model()(f))
    assert result["n_rows"] == 50 and isinstance(seen[0]["emb"].iloc[0], np.ndarray)


def test_counts_categories_the_surrogate_has_not_seen(export):
    df = frame()
    assert proxyml.check_fidelity(df, model())["unseen_categories"] == {}
    df.loc[:4, "city"] = ["west", "west", "B", "east", "west"]  # "B" is the known "b"
    result = proxyml.check_fidelity(df, model())
    assert result["unseen_categories"] == {"city": 4}
    assert "4 of 200 scored rows have a value of 'city'" in result["warnings"][0]
    assert "'west', 'east'" in result["warnings"][0]
