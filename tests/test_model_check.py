"""find_counterfactual(..., model=...): push until the caller's own model agrees."""
import copy

import numpy as np
import pytest

import proxyml.client as client
from tests.test_local_inference import EXPORT, ROW, server  # noqa: F401

# surrogate: "yes" above 52,500 for city b; the first counterfactual aims at 57,500


class Model:
    """A stand-in for the caller's model: "yes" from ``threshold`` upwards."""

    classes_ = np.array(["no", "yes"])

    def __init__(self, threshold):
        self.threshold, self.frames = threshold, []

    def predict(self, frame):
        self.frames.append(frame.copy())
        return np.where(frame["income"] >= self.threshold, "yes", "no")

    def predict_proba(self, frame):
        p = 1 / (1 + np.exp(-(frame["income"].to_numpy(float) - self.threshold) / 10000))
        return np.column_stack([1 - p, p])


def check(threshold, row=ROW, **kwargs):
    model = Model(threshold)
    result = client.find_counterfactual(row, "yes", as_df=False, model=model, **kwargs)
    return model, result, result["model_check"]


def test_without_a_model_nothing_changes():
    assert "model_check" not in client.find_counterfactual(ROW, "yes", as_df=False)
    assert client.find_counterfactual(ROW, "yes").attrs == {}


def test_no_push_when_the_first_counterfactual_works():
    model, result, outcome = check(55000)
    assert outcome["reached_target"] and outcome["attempts"] == 1
    assert result["counterfactual"] == client.find_counterfactual(ROW, "yes", as_df=False)["counterfactual"]
    assert len(model.frames) == 2  # the sample, then the counterfactual


def test_pushes_until_the_model_agrees():
    model, result, outcome = check(70000)
    assert outcome["reached_target"] and outcome["attempts"] == 3
    assert result["counterfactual"][0] >= 70000
    assert outcome["probability"] > outcome["probability_before"]
    assert outcome["prediction_before"] == "no" and outcome["prediction"] == "yes"


def test_reports_a_model_that_never_agrees(caplog):
    model, result, outcome = check(150000)  # above the schema's maximum income
    assert outcome["reached_target"] is False and outcome["attempts"] == 4
    assert len(model.frames) == 5
    assert "not the target" in result["warning"] and "rose" in result["warning"]
    frame = client.find_counterfactual(ROW, "yes", model=Model(150000))
    assert frame.attrs["model_check"]["reached_target"] is False
    assert "not the target" in caplog.text


def test_surrogate_already_says_yes_but_the_model_does_not():
    model, result, outcome = check(80000, row=[60000.0, "b"])
    assert outcome["reached_target"] and result["counterfactual"][0] >= 80000


def test_label_only_function_keeps_the_smallest_change_when_nothing_flips():
    result = client.find_counterfactual(ROW, "yes", as_df=False, model=lambda f: ["no"] * len(f))
    plain = client.find_counterfactual(ROW, "yes", as_df=False)
    assert result["counterfactual"] == plain["counterfactual"]
    assert result["model_check"]["probability"] is None


def test_unreachable_margins_stop_the_push(monkeypatch):
    schema = copy.deepcopy(EXPORT["schema_definition"])
    schema[0]["max"] = 70000.0  # at most 4.5 logits past the boundary, so a margin of 8 cannot be met
    monkeypatch.setitem(EXPORT, "schema_definition", schema)
    model, result, outcome = check(150000)
    assert result["counterfactual"] is not None and outcome["reached_target"] is False
    assert outcome["attempts"] < 4


def test_model_errors_and_foreign_labels_are_raised():
    def broken(frame):
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        client.find_counterfactual(ROW, "yes", model=broken)
    with pytest.raises(ValueError, match="surrogate's classes"):
        client.find_counterfactual(ROW, "yes", model=lambda f: [0.7] * len(f))
    with pytest.raises(TypeError):
        client.find_counterfactual(ROW, "yes", model=["not", "a", "model"])


def test_batch_calls_the_model_once_per_step():
    model = Model(70000)
    rows = [ROW, [20000.0, "a"], [90000.0, "a"]]
    frames = client.find_counterfactuals(rows, "yes", model=model)
    assert [f.attrs["model_check"]["reached_target"] for f in frames] == [True, True, True]
    assert [f.attrs["model_check"]["already_target"] for f in frames] == [False, False, True]
    assert len(model.frames) <= 5


def test_the_model_sees_the_callers_values_and_types():
    emb = np.array([0.1, 0.2])
    sample = [True, 3, "low", emb, 10, 5]
    normalized = ["true", 3, "low", None, 10, 5]
    changed = ["false", 3, "high", None, 12, 6.5]
    row = client._model_row(changed, sample, normalized)
    assert row[0] is False and row[1] == 3 and row[2] == "high" and row[3] is emb
    assert row[4] == 12 and isinstance(row[4], int) and row[5] == 6.5
    assert client._model_row(normalized, sample, normalized)[0] is True


def test_bool_features_reach_the_model_as_bools(monkeypatch):
    export = copy.deepcopy(EXPORT)
    export["features"][1] = {"name": "member", "type": "categorical",
                             "ohe_categories": ["false", "true"], "category_coefficients": [-2.0, 2.0]}
    export["schema_definition"][1] = {"name": "member", "type": "categorical",
                                      "valid_categories": {"false": 0.5, "true": 0.5}}
    monkeypatch.setitem(EXPORT, "features", export["features"])
    monkeypatch.setitem(EXPORT, "schema_definition", export["schema_definition"])
    seen = []

    def model(frame):
        seen.append(frame["member"].dtype)
        return np.where(frame["member"], "yes", "no")

    result = client.find_counterfactual([50000.0, False], "yes", as_df=False, model=model)
    assert result["model_check"]["reached_target"]
    assert all(dtype == bool for dtype in seen)
