"""Predict, explain and counterfactual calls must not send the caller's rows anywhere."""
from unittest.mock import MagicMock, patch

import pytest

import proxyml.client as client

EXPORT = {
    "task": "classification", "classes": ["no", "yes"], "intercept": 0.0, "version": "v1",
    "features": [
        {"name": "income", "type": "continuous", "scaler_mean": 50000.0, "scaler_scale": 10000.0, "coefficient": 2.0},
        {"name": "city", "type": "categorical", "ohe_categories": ["a", "b"], "category_coefficients": [0.5, -0.5]},
    ],
    "schema_definition": [
        {"name": "income", "type": "continuous", "mean": 50000.0, "std": 10000.0, "min": 0.0, "max": 100000.0},
        {"name": "city", "type": "categorical", "valid_categories": {"a": 0.5, "b": 0.5}},
    ],
}
ROW = [41234.0, "b"]


def _response(body):
    return MagicMock(status_code=200, json=MagicMock(return_value=body))


@pytest.fixture(autouse=True)
def server(monkeypatch):
    monkeypatch.setenv("PROXYML_API_KEY", "test-key")
    client._surrogate_cache.clear()

    def get(endpoint, params):
        if endpoint == "/surrogate/models":
            return _response({"models": [{"version": "v1"}], "total": 1})
        if endpoint == "/surrogate/models/v1/export":
            return _response(EXPORT)
        return _response({"features": EXPORT["schema_definition"]})

    def forbidden(*args, **kwargs):
        raise AssertionError("a row was about to leave the machine")

    with patch.object(client, "get", get), patch.object(client, "post", forbidden), patch.object(client, "put", forbidden):
        yield


def test_predict_and_explain_run_locally():
    assert client.predict(ROW)["prediction"] == "no"
    assert client.predict_batch([ROW, [90000.0, "a"]])["predictions"] == ["no", "yes"]
    explained = client.explain_local(ROW)
    assert explained["feature_contributions"][0]["feature"] == "income"
    batch = client.explain_local_batch([ROW])
    assert len(batch["results"]) == 1
    # predicted "no", yet a positive contribution still points at "yes"
    assert explained["prediction"] == "no" and 'push towards "yes"' in explained["direction"] == batch["direction"]


def test_counterfactuals_run_locally():
    found = client.find_counterfactual(ROW, "yes", perturbation_scale=1.0)
    assert client.predict([found.iloc[0]["income"], found.iloc[0]["city"]])["prediction"] == "yes"
    assert len(client.find_counterfactuals([ROW], "yes", perturbation_scale=1.0)) == 1


def test_blended_synthesis_runs_locally():
    frame = client.synthesize_data(num_points=20, sample=ROW, schema_name="s")
    assert len(frame) == 20 and list(frame.columns) == ["income", "city"]


def test_bad_input_returns_none_without_falling_back_to_the_server():
    assert client.predict([1.0]) is None
    assert client.find_counterfactual(ROW, "maybe") is None


@pytest.mark.parametrize("batch", [False, True])
def test_counterfactual_warning_is_logged_when_a_result_is_returned(batch, caplog):
    found = {"counterfactual": ROW, "outlier_score": 0.0, "warning": "widened the search"}
    with patch.object(client.LocalSurrogate, "counterfactuals", return_value=[found]):
        if batch:
            client.find_counterfactuals([ROW], "yes")
        else:
            client.find_counterfactual(ROW, "yes")
    assert "widened the search" in caplog.text


def test_a_model_is_downloaded_once():
    calls = []
    original = client.export_surrogate
    with patch.object(client, "export_surrogate", lambda v: calls.append(v) or original(v)):
        client.predict(ROW)
        client.predict(ROW, version="v1")
    assert calls == ["v1"]


def test_values_that_cannot_be_scored_are_refused(monkeypatch):
    from proxyml import client as c
    from proxyml_core.export import FeatureExportEntry, SurrogateExport
    from proxyml_core.inference import LocalSurrogate
    from proxyml_core.schema import CountFeature

    export = SurrogateExport(
        task="classification", classes=["approve", "decline"], version="v", intercept=0.0,
        features=[FeatureExportEntry(name="late", type="count", scaler_mean=0.0, scaler_scale=1.0, coefficient=1.0)],
        schema_definition=[CountFeature(name="late", lambda_=2).to_dict()],
    )
    monkeypatch.setattr(c, "_load_surrogate", lambda version: (LocalSurrogate(export), None))
    assert c.predict([2])["prediction"] == "decline"
    for bad in (float("nan"), -3):
        assert c.predict([bad]) is None
        assert c.predict_batch([[2], [bad]]) is None
        assert c.explain_local([bad]) is None
        assert c.find_counterfactual([bad], "approve") is None
