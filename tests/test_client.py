import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

from proxyml_core.export import SurrogateExport
from proxyml.schema_builder import get_schema
from proxyml_core.schema import FeatureSchema

from proxyml.client import (
    _cast_column,
    _base_url,
    _ci_headers,
    _headers,
    get_challenger_summary,
    health_check,
    delete_model,
    delete_schema,
    diff_models,
    explain_local,
    explain_local_batch,
    export_surrogate,
    fetch_schema,
    find_counterfactual,
    find_counterfactuals,
    get_feature_importances,
    get_model_schema,
    get_model_summary,
    get_usage,
    interpret_counterfactual,
    list_models,
    list_schemas,
    predict,
    predict_batch,
    put_schema,
    rotate_key,
    synthesize_data,
    train_surrogate,
    train_auto_surrogate,
    update_model,
    upload_challenger,
    check_data_drift,
    list_drift_checks,
    get_drift_check,
    delete_drift_check,
)


# ---------------------------------------------------------------------------
# health_check
# ---------------------------------------------------------------------------

@patch("proxyml.client.requests.get")
def test_health_check_success(mock_get):
    mock_get.return_value = _mock_response(200, {"status": "ok", "model_loaded": True, "version": "0.1.0"})
    result = health_check()
    assert result == {"status": "ok", "model_loaded": True, "version": "0.1.0"}
    mock_get.assert_called_once()
    assert mock_get.call_args.kwargs["url"].endswith("/health")
    assert "headers" not in mock_get.call_args.kwargs  # no auth header


@patch("proxyml.client.requests.get")
def test_health_check_failure_returns_none(mock_get):
    mock_get.return_value = _mock_response(503, {"detail": "unavailable"})
    assert health_check() is None


@patch("proxyml.client.requests.get", side_effect=requests.exceptions.ConnectionError("connection refused"))
def test_health_check_network_error_returns_none(mock_get):
    assert health_check() is None


# ---------------------------------------------------------------------------
# _headers
# ---------------------------------------------------------------------------

def test_base_url_default(monkeypatch):
    monkeypatch.delenv("PROXYML_BASE_URL", raising=False)
    assert _base_url() == "https://api.proxyml.ai/api/v1"


def test_base_url_reads_env_at_call_time(monkeypatch):
    monkeypatch.setenv("PROXYML_BASE_URL", "https://custom.example.com/api/v1")
    assert _base_url() == "https://custom.example.com/api/v1"


def test_headers_raises_without_api_key(monkeypatch):
    monkeypatch.delenv("PROXYML_API_KEY", raising=False)
    with pytest.raises(EnvironmentError, match="PROXYML_API_KEY"):
        _headers()


def test_headers_returns_correct_dict(monkeypatch):
    monkeypatch.setenv("PROXYML_API_KEY", "test-key")
    h = _headers()
    assert h["X-API-KEY"] == "test-key"
    assert h["Content-Type"] == "application/json"


# ---------------------------------------------------------------------------
# _cast_column
# ---------------------------------------------------------------------------

def test_cast_column_continuous():
    s = pd.Series(["1.5", "2.5", "3.5"])
    result = _cast_column(s, "continuous")
    assert result.dtype == float


def test_cast_column_count():
    s = pd.Series([1.0, 2.0, 3.0])
    result = _cast_column(s, "count")
    assert result.dtype == int


def test_cast_column_numeric_ordinal():
    s = pd.Series([1.0, 2.0, 3.0])
    result = _cast_column(s, "numeric_ordinal")
    assert result.dtype == int


def test_cast_column_categorical_bool_strings():
    s = pd.Series(["true", "false", "true"])
    result = _cast_column(s, "categorical")
    assert result.tolist() == [True, False, True]


def test_cast_column_categorical_bool_strings_capitalized():
    s = pd.Series(["True", "False", "True"])
    result = _cast_column(s, "categorical")
    assert result.tolist() == [True, False, True]


def test_cast_column_categorical_python_bools():
    s = pd.Series([True, False, True])
    result = _cast_column(s, "categorical")
    assert result.tolist() == [True, False, True]


def test_cast_column_categorical_passthrough():
    s = pd.Series(["a", "b", "c"])
    result = _cast_column(s, "categorical")
    assert result.tolist() == ["a", "b", "c"]


def test_cast_column_unknown_type_passthrough():
    s = pd.Series([1, 2, 3])
    result = _cast_column(s, "unknown_type")
    assert result.tolist() == [1, 2, 3]


# ---------------------------------------------------------------------------
# interpret_counterfactual
# ---------------------------------------------------------------------------

def test_interpret_counterfactual_prediction_changed():
    result = interpret_counterfactual(
        sample={"age": 30, "income": 50000},
        counterfactual={"age": 30, "income": 75000},
        prediction_changed=True,
        exclude_from_diff=None,
    )
    assert "income from 50000 to 75000" in result
    assert "different prediction" in result
    assert "surrogate model" in result


def test_interpret_counterfactual_prediction_unchanged():
    result = interpret_counterfactual(
        sample={"age": 30, "income": 50000},
        counterfactual={"age": 30, "income": 75000},
        prediction_changed=False,
        exclude_from_diff=None,
    )
    assert "income from 50000 to 75000" in result
    assert "did not change" in result


def test_interpret_counterfactual_no_diffs():
    result = interpret_counterfactual(
        sample={"age": 30},
        counterfactual={"age": 30},
        prediction_changed=True,
        exclude_from_diff=None,
    )
    assert result == "No meaningful differences found between sample and counterfactual."


def test_interpret_counterfactual_exclude_from_diff():
    result = interpret_counterfactual(
        sample={"age": 30, "id": 999},
        counterfactual={"age": 35, "id": 888},
        prediction_changed=True,
        exclude_from_diff=["id"],
    )
    assert "id" not in result
    assert "age from 30 to 35" in result


# ---------------------------------------------------------------------------
# API functions (mocked HTTP)
# ---------------------------------------------------------------------------

def _mock_response(status_code, json_body):
    r = MagicMock()
    r.status_code = status_code
    r.json.return_value = json_body
    r.text = str(json_body)
    return r


@patch("proxyml.client.put")
def test_put_schema_success(mock_put):
    mock_put.return_value = _mock_response(200, {"features": []})
    result = put_schema(FeatureSchema(features=[]), name="myschema")
    assert result == FeatureSchema(features=[])
    mock_put.assert_called_once_with(endpoint="/schema/myschema", payload={"features": []})


@patch("proxyml.client.put")
def test_put_schema_named(mock_put):
    mock_put.return_value = _mock_response(200, {"features": []})
    put_schema(FeatureSchema(features=[]), name="credit")
    mock_put.assert_called_once_with(endpoint="/schema/credit", payload={"features": []})


@patch("proxyml.client.put")
def test_put_schema_failure(mock_put):
    mock_put.return_value = _mock_response(422, {"detail": "invalid"})
    result = put_schema(FeatureSchema(features=[]), name="myschema")
    assert result is None


# ---------------------------------------------------------------------------
# fetch_schema / list_schemas / delete_schema
# ---------------------------------------------------------------------------

@patch("proxyml.client.get")
def test_fetch_schema_success(mock_get):
    mock_get.return_value = _mock_response(200, {"features": [
        {"type": "continuous", "name": "age", "mean": 35.0, "std": 10.0, "min": 18.0, "max": 90.0}
    ]})
    result = fetch_schema(name="myschema")
    assert result.features[0].name == "age"
    mock_get.assert_called_once_with(endpoint="/schema/myschema", params={})


@patch("proxyml.client.get")
def test_fetch_schema_named(mock_get):
    mock_get.return_value = _mock_response(200, {"features": []})
    fetch_schema(name="credit")
    mock_get.assert_called_once_with(endpoint="/schema/credit", params={})


@patch("proxyml.client.get")
def test_fetch_schema_not_found_returns_none(mock_get):
    mock_get.return_value = _mock_response(404, {"detail": "not found"})
    assert fetch_schema("missing") is None


@patch("proxyml.client.get")
def test_list_schemas_success(mock_get):
    schemas = [{"name": "default", "updated_at": "2026-04-22T10:00:00"},
               {"name": "credit", "updated_at": "2026-04-22T11:00:00"}]
    mock_get.return_value = _mock_response(200, {"schemas": schemas})
    result = list_schemas()
    assert result == schemas
    mock_get.assert_called_once_with(endpoint="/schemas", params={})


@patch("proxyml.client.get")
def test_list_schemas_failure_returns_none(mock_get):
    mock_get.return_value = _mock_response(401, {"detail": "unauthorized"})
    assert list_schemas() is None


@patch("proxyml.client.delete")
def test_delete_schema_success(mock_del):
    mock_del.return_value = _mock_response(204, None)
    assert delete_schema("credit") is True
    mock_del.assert_called_once_with(endpoint="/schema/credit")


@patch("proxyml.client.delete")
def test_delete_schema_not_found(mock_del):
    mock_del.return_value = _mock_response(404, {"detail": "not found"})
    assert delete_schema("no-such-schema") is False


@patch("proxyml.client.post")
def test_predict_success(mock_post):
    mock_post.return_value = _mock_response(200, {"prediction": 1, "probability": 0.9})
    result = predict(sample=[1.0, 2.0, 3.0], version=None)
    assert result == {"prediction": 1, "probability": 0.9}
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["inputs"] == [1.0, 2.0, 3.0]
    assert "version" not in payload


@patch("proxyml.client.post")
def test_predict_with_version(mock_post):
    mock_post.return_value = _mock_response(200, {"prediction": 0})
    uid = "550e8400-e29b-41d4-a716-446655440000"
    predict(sample=[1.0, 2.0], version=uid)
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["version"] == uid


@patch("proxyml.client.post")
def test_predict_failure_returns_none(mock_post):
    mock_post.return_value = _mock_response(422, {"detail": "bad input"})
    result = predict(sample=[1.0, 2.0], version=None)
    assert result is None


@patch("proxyml.client.post")
def test_synthesize_data_no_sample(mock_post):
    mock_post.return_value = _mock_response(200, {
        "samples": [[1.0, "true"], [2.5, "false"]],
        "feature_names": ["f_cont", "f_cat"],
        "feature_types": ["continuous", "categorical"],
    })
    df = synthesize_data(num_points=2, sample=None, schema_name="myschema")
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["f_cont", "f_cat"]
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["n"] == 2
    assert payload["schema_name"] == "myschema"


@patch("proxyml.client.post")
def test_synthesize_data_named_schema(mock_post):
    mock_post.return_value = _mock_response(200, {
        "samples": [[1.0]], "feature_names": ["x"], "feature_types": ["continuous"],
    })
    synthesize_data(num_points=1, schema_name="credit")
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["schema_name"] == "credit"


@patch("proxyml.client.post")
def test_synthesize_data_failure_returns_none(mock_post):
    mock_post.return_value = _mock_response(500, {})
    result = synthesize_data(num_points=10, sample=None, schema_name="myschema")
    assert result is None


@patch("proxyml.client.post")
def test_train_surrogate_with_metadata(mock_post):
    mock_post.return_value = _mock_response(200, {
        "version": "abc-123", "trained_at": "2026-04-19T12:00:00",
        "task": "regression", "name": "v1", "comments": "test run",
        "feature_names": None, "metrics": {"r2": 0.95}, "warnings": [],
    })
    result = train_surrogate(
        samples=[[1.0, 2.0]], predictions=[3.0],
        feature_names=None, schema_name="myschema", name="v1", comments="test run",
    )
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["name"] == "v1"
    assert payload["comments"] == "test run"
    assert payload["schema_name"] == "myschema"
    assert result["version"] == "abc-123"
    assert result["trained_at"] == "2026-04-19T12:00:00"


@patch("proxyml.client.post")
def test_train_surrogate_named_schema(mock_post):
    mock_post.return_value = _mock_response(200, {"version": "abc-123"})
    train_surrogate(samples=[[1.0]], predictions=[1.0], feature_names=None, schema_name="credit")
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["schema_name"] == "credit"


@patch("proxyml.client.post")
def test_train_surrogate_omits_none_metadata(mock_post):
    mock_post.return_value = _mock_response(200, {"version": "abc-123"})
    train_surrogate(samples=[[1.0]], predictions=[1.0], feature_names=None, schema_name="myschema")
    payload = mock_post.call_args.kwargs["payload"]
    assert "name" not in payload


# ---------------------------------------------------------------------------
# train_auto_surrogate
# ---------------------------------------------------------------------------

def _labeled_df():
    return pd.DataFrame({
        "age": [20.0, 30.0, 40.0, 50.0],
        "income": [10000.0, 20000.0, 30000.0, 40000.0],
        "approved": [True, False, True, False],
    })


@patch("proxyml.client.post")
@patch("proxyml.client.put")
def test_train_auto_surrogate_from_dataframe(mock_put, mock_post):
    mock_put.return_value = _mock_response(200, {"features": []})
    mock_post.return_value = _mock_response(200, {"version": "abc-123"})

    df = _labeled_df()
    result = train_auto_surrogate(df, "approved", schema_name="myschema")

    assert result["version"] == "abc-123"
    put_payload = mock_put.call_args.kwargs["payload"]
    assert [f["name"] for f in put_payload["features"]] == ["age", "income"]

    train_payload = mock_post.call_args.kwargs["payload"]
    assert train_payload["schema_name"] == "myschema"
    assert train_payload["predictions"] == [True, False, True, False]
    assert train_payload["samples"] == [[20.0, 10000.0], [30.0, 20000.0], [40.0, 30000.0], [50.0, 40000.0]]


@patch("proxyml.client.post")
@patch("proxyml.client.put")
def test_train_auto_surrogate_from_csv_path(mock_put, mock_post, tmp_path):
    mock_put.return_value = _mock_response(200, {"features": []})
    mock_post.return_value = _mock_response(200, {"version": "abc-123"})

    csv_path = tmp_path / "data.csv"
    _labeled_df().to_csv(csv_path, index=False)

    result = train_auto_surrogate(csv_path, "approved", schema_name="myschema")

    assert result["version"] == "abc-123"
    mock_put.assert_called_once()
    mock_post.assert_called_once()


@patch("proxyml.client.post")
@patch("proxyml.client.put")
def test_train_auto_surrogate_returns_none_and_skips_training_on_schema_upload_failure(mock_put, mock_post):
    mock_put.return_value = _mock_response(422, {"detail": "invalid schema"})

    result = train_auto_surrogate(_labeled_df(), "approved", schema_name="myschema")

    assert result is None
    mock_post.assert_not_called()


@patch("proxyml.client.post")
@patch("proxyml.client.put")
def test_train_auto_surrogate_passes_metadata_and_feature_names(mock_put, mock_post):
    mock_put.return_value = _mock_response(200, {"features": []})
    mock_post.return_value = _mock_response(200, {"version": "abc-123"})

    train_auto_surrogate(
        _labeled_df(), "approved",
        schema_name="myschema", feature_names=["age"], name="v1", comments="test run",
    )

    train_payload = mock_post.call_args.kwargs["payload"]
    assert train_payload["feature_names"] == ["age"]
    assert train_payload["name"] == "v1"
    assert train_payload["comments"] == "test run"


@patch("proxyml.client.get")
def test_list_models_success(mock_get):
    models = [{"version": "abc-123", "task": "regression", "name": "v1",
               "comments": None, "feature_names": None, "metrics": {"r2": 0.9},
               "trained_at": "2026-04-19T12:00:00", "mlflow_run_id": None}]
    mock_get.return_value = _mock_response(200, {"models": models, "total": 1})
    result = list_models()
    assert result == {"models": models, "total": 1}
    mock_get.assert_called_once_with(endpoint="/surrogate/models", params={"limit": 50, "offset": 0})


@patch("proxyml.client.get")
def test_list_models_pagination(mock_get):
    models = [{"version": f"v{i}", "task": "regression", "name": None,
               "comments": None, "feature_names": None, "metrics": None,
               "trained_at": "2026-05-01T00:00:00", "mlflow_run_id": None}
              for i in range(10)]
    mock_get.return_value = _mock_response(200, {"models": models, "total": 42})
    result = list_models(limit=10, offset=20)
    assert result["total"] == 42
    assert len(result["models"]) == 10
    mock_get.assert_called_once_with(endpoint="/surrogate/models", params={"limit": 10, "offset": 20})


@patch("proxyml.client.get")
def test_list_models_failure_returns_none(mock_get):
    mock_get.return_value = _mock_response(401, {"detail": "unauthorized"})
    assert list_models() is None


@patch("proxyml.client.delete")
def test_delete_model_success(mock_delete):
    mock_delete.return_value = _mock_response(204, None)
    assert delete_model("abc-123") is True
    mock_delete.assert_called_once_with(endpoint="/surrogate/models/abc-123")


@patch("proxyml.client.delete")
def test_delete_model_not_found(mock_delete):
    mock_delete.return_value = _mock_response(404, {"detail": "not found"})
    assert delete_model("no-such-id") is False


# ---------------------------------------------------------------------------
# predict_batch
# ---------------------------------------------------------------------------

@patch("proxyml.client.post")
def test_predict_batch_success(mock_post):
    mock_post.return_value = _mock_response(200, {
        "predictions": [0.74, 0.31],
        "model_version": "surrogate-abc-regression",
    })
    result = predict_batch(samples=[[1.0, 2.0], [3.0, 4.0]])
    assert result["predictions"] == [0.74, 0.31]
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["inputs"] == [[1.0, 2.0], [3.0, 4.0]]
    assert "version" not in payload


@patch("proxyml.client.post")
def test_predict_batch_with_version(mock_post):
    mock_post.return_value = _mock_response(200, {"predictions": [1], "model_version": "surrogate-abc-classification"})
    uid = "550e8400-e29b-41d4-a716-446655440000"
    predict_batch(samples=[[1.0]], version=uid)
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["version"] == uid


@patch("proxyml.client.post")
def test_predict_batch_failure_returns_none(mock_post):
    mock_post.return_value = _mock_response(422, {"detail": "bad input"})
    assert predict_batch(samples=[[1.0, 2.0]]) is None


# ---------------------------------------------------------------------------
# find_counterfactuals
# ---------------------------------------------------------------------------

_BATCH_CF_RESPONSE = {
    "results": [
        {"counterfactual": [1.5, "yes"], "outlier_score": 0.1, "warning": None},
        {"counterfactual": None, "outlier_score": 0.9, "warning": "no CF found"},
    ],
    "feature_names": ["f_cont", "f_cat"],
    "feature_types": ["continuous", "categorical"],
    "task": "classification",
    "target_label": "high",
    "model_version": "surrogate-abc-classification",
}


@patch("proxyml.client.post")
def test_find_counterfactuals_as_df(mock_post):
    mock_post.return_value = _mock_response(200, _BATCH_CF_RESPONSE)
    results = find_counterfactuals(samples=[[1.0, "no"], [2.0, "no"]], target="high")
    assert len(results) == 2
    assert isinstance(results[0], pd.DataFrame)
    assert results[0]["f_cont"].iloc[0] == 1.5
    assert results[1] is None  # no counterfactual for second instance


@patch("proxyml.client.post")
def test_find_counterfactuals_raw(mock_post):
    mock_post.return_value = _mock_response(200, _BATCH_CF_RESPONSE)
    result = find_counterfactuals(samples=[[1.0, "no"]], target="high", as_dfs=False)
    assert result == _BATCH_CF_RESPONSE


@patch("proxyml.client.post")
def test_find_counterfactuals_payload(mock_post):
    mock_post.return_value = _mock_response(200, _BATCH_CF_RESPONSE)
    uid = "550e8400-e29b-41d4-a716-446655440000"
    find_counterfactuals(
        samples=[[1.0, "no"]], target="high",
        n_neighbors=500, perturbation_scale=0.2, version=uid, as_dfs=False,
    )
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["instances"] == [[1.0, "no"]]
    assert payload["target_label"] == "high"
    assert payload["n_neighbors"] == 500
    assert payload["perturbation_scale"] == 0.2
    assert payload["version"] == uid


@patch("proxyml.client.post")
def test_find_counterfactuals_failure_returns_none(mock_post):
    mock_post.return_value = _mock_response(404, {"detail": "no surrogate"})
    assert find_counterfactuals(samples=[[1.0]], target="high") is None


# ---------------------------------------------------------------------------
# get_model_summary
# ---------------------------------------------------------------------------

_SUMMARY_RESPONSE = {
    "model_version": "abc-123",
    "task": "regression",
    "trained_at": "2026-04-20T10:00:00",
    "name": "v2",
    "comments": None,
    "feature_names": ["MedInc", "Latitude"],
    "metrics": {"r2": 0.92},
    "feature_importances": [
        {"feature": "MedInc", "coefficient": 0.82, "abs_coefficient": 0.82},
        {"feature": "Latitude", "coefficient": -0.61, "abs_coefficient": 0.61},
    ],
    "per_class_importances": None,
    "note": "Coefficients are in the scaled feature space.",
}


@patch("proxyml.client.get")
def test_get_model_summary_success(mock_get):
    mock_get.return_value = _mock_response(200, _SUMMARY_RESPONSE)
    result = get_model_summary()
    assert result == _SUMMARY_RESPONSE
    mock_get.assert_called_once_with(endpoint="/explain/summary", params={})


@patch("proxyml.client.get")
def test_get_model_summary_with_version(mock_get):
    mock_get.return_value = _mock_response(200, _SUMMARY_RESPONSE)
    get_model_summary(version="abc-123")
    mock_get.assert_called_once_with(endpoint="/explain/summary", params={"version": "abc-123"})


@patch("proxyml.client.get")
def test_get_model_summary_failure_returns_none(mock_get):
    mock_get.return_value = _mock_response(404, {"detail": "not found"})
    assert get_model_summary() is None


# ---------------------------------------------------------------------------
# diff_models
# ---------------------------------------------------------------------------

_DIFF_RESPONSE = {
    "version_a": "aaa-111",
    "version_b": "bbb-222",
    "task": "regression",
    "metric_diff": {"r2": {"a": 0.87, "b": 0.92, "delta": 0.05}},
    "coefficient_diff": [
        {"feature": "MedInc", "a": 0.82, "b": 0.76, "delta": -0.06},
    ],
    "features_added": [],
    "features_removed": ["Population"],
}


@patch("proxyml.client.get")
def test_diff_models_success(mock_get):
    mock_get.return_value = _mock_response(200, _DIFF_RESPONSE)
    result = diff_models(version_a="aaa-111", version_b="bbb-222")
    assert result == _DIFF_RESPONSE
    mock_get.assert_called_once_with(
        endpoint="/explain/diff",
        params={"version_a": "aaa-111", "version_b": "bbb-222"},
    )


@patch("proxyml.client.get")
def test_diff_models_failure_returns_none(mock_get):
    mock_get.return_value = _mock_response(422, {"detail": "different tasks"})
    assert diff_models(version_a="aaa-111", version_b="bbb-222") is None


# ---------------------------------------------------------------------------
# get_usage
# ---------------------------------------------------------------------------

_USAGE_RESPONSE = {
    "tier": "hobbyist",
    "period": "2026-04",
    "calls_this_period": 42,
    "calls_limit": 1000,
    "calls_remaining": 958,
    "surrogates_trained": 2,
    "surrogate_limit": 3,
}


@patch("proxyml.client.get")
def test_get_usage_success(mock_get):
    mock_get.return_value = _mock_response(200, _USAGE_RESPONSE)
    result = get_usage()
    assert result == _USAGE_RESPONSE
    mock_get.assert_called_once_with(endpoint="/account/usage", params={})


@patch("proxyml.client.get")
def test_get_usage_failure_returns_none(mock_get):
    mock_get.return_value = _mock_response(401, {"detail": "unauthorized"})
    assert get_usage() is None


# ---------------------------------------------------------------------------
# rotate_key
# ---------------------------------------------------------------------------

@patch("proxyml.client.post")
def test_rotate_key_success(mock_post):
    mock_post.return_value = _mock_response(201, {"api_key": "proxyml_new_secret_key"})
    result = rotate_key()
    assert result == "proxyml_new_secret_key"
    mock_post.assert_called_once_with(endpoint="/account/keys/rotate", payload={})


@patch("proxyml.client.post")
def test_rotate_key_failure_returns_none(mock_post):
    mock_post.return_value = _mock_response(403, {"detail": "Key rotation is not available for test accounts"})
    assert rotate_key() is None


# ---------------------------------------------------------------------------
# export_surrogate
# ---------------------------------------------------------------------------

_EXPORT_RESPONSE = {
    "version": "abc-123",
    "task": "regression",
    "trained_at": "2026-01-01T00:00:00",
    "schema_name": "default",
    "name": None,
    "comments": None,
    "metrics": {"r2": 0.9},
    "hyperparameters": None,
    "run_id": "run-1",
    "classes": None,
    "intercept": 0.5,
    "per_class_intercepts": None,
    "features": [
        {
            "name": "age",
            "type": "continuous",
            "scaler_mean": 35.0,
            "scaler_scale": 10.0,
            "ohe_categories": None,
            "ordinal_categories": None,
            "coefficient": 1.2,
            "category_coefficients": None,
            "per_class_coefficients": None,
        }
    ],
    "schema_definition": [],
    "schema_warning": None,
    "note": "some note",
    "export_schema_version": 1,
}


@patch("proxyml.client.get")
def test_export_surrogate_success(mock_get):
    mock_get.return_value = _mock_response(200, _EXPORT_RESPONSE)
    result = export_surrogate(version="abc-123")
    assert result == SurrogateExport.from_dict(_EXPORT_RESPONSE)
    assert result.features[0].name == "age"


@patch("proxyml.client.get")
def test_export_surrogate_calls_correct_endpoint(mock_get):
    mock_get.return_value = _mock_response(200, _EXPORT_RESPONSE)
    export_surrogate(version="abc-123")
    mock_get.assert_called_once_with(endpoint="/surrogate/models/abc-123/export", params={})


@patch("proxyml.client.get")
def test_export_surrogate_failure_returns_none(mock_get):
    mock_get.return_value = _mock_response(404, {"detail": "model not found"})
    assert export_surrogate(version="no-such-version") is None


# ---------------------------------------------------------------------------
# find_counterfactual
# ---------------------------------------------------------------------------

_CF_RESPONSE = {
    "counterfactual": [1.5, "yes"],
    "feature_names": ["f_cont", "f_cat"],
    "feature_types": ["continuous", "categorical"],
    "outlier_score": 0.1,
    "warning": None,
    "task": "classification",
    "target_label": "high",
    "model_version": "surrogate-abc-classification",
}

_CF_RESPONSE_NONE = {
    "counterfactual": None,
    "feature_names": ["f_cont", "f_cat"],
    "feature_types": ["continuous", "categorical"],
    "outlier_score": 0.9,
    "warning": "no counterfactual found",
    "task": "classification",
    "target_label": "high",
    "model_version": "surrogate-abc-classification",
}


@patch("proxyml.client.post")
def test_find_counterfactual_as_df(mock_post):
    mock_post.return_value = _mock_response(200, _CF_RESPONSE)
    result = find_counterfactual(sample=[1.0, "no"], target="high")
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["f_cont", "f_cat"]
    assert result["f_cont"].iloc[0] == 1.5


@patch("proxyml.client.post")
def test_find_counterfactual_raw(mock_post):
    mock_post.return_value = _mock_response(200, _CF_RESPONSE)
    result = find_counterfactual(sample=[1.0, "no"], target="high", as_df=False)
    assert result == _CF_RESPONSE


@patch("proxyml.client.post")
def test_find_counterfactual_none_returns_none(mock_post):
    mock_post.return_value = _mock_response(200, _CF_RESPONSE_NONE)
    result = find_counterfactual(sample=[1.0, "no"], target="high")
    assert result is None


@patch("proxyml.client.post")
def test_find_counterfactual_payload(mock_post):
    mock_post.return_value = _mock_response(200, _CF_RESPONSE)
    uid = "550e8400-e29b-41d4-a716-446655440000"
    find_counterfactual(
        sample=[1.0, "no"], target="high",
        n_neighbors=500, perturbation_scale=0.2, version=uid,
    )
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["instance"] == [1.0, "no"]
    assert payload["target_label"] == "high"
    assert payload["n_neighbors"] == 500
    assert payload["perturbation_scale"] == 0.2
    assert payload["version"] == uid


@patch("proxyml.client.post")
def test_find_counterfactual_no_version_in_payload(mock_post):
    mock_post.return_value = _mock_response(200, _CF_RESPONSE)
    find_counterfactual(sample=[1.0, "no"], target="high")
    payload = mock_post.call_args.kwargs["payload"]
    assert "version" not in payload


@patch("proxyml.client.post")
def test_find_counterfactual_failure_returns_none(mock_post):
    mock_post.return_value = _mock_response(404, {"detail": "no surrogate"})
    assert find_counterfactual(sample=[1.0, "no"], target="high") is None


# ---------------------------------------------------------------------------
# get_feature_importances
# ---------------------------------------------------------------------------

_IMPORTANCES_RESPONSE = {
    "feature_importances": [
        {"feature": "MedInc", "coefficient": 0.82, "abs_coefficient": 0.82},
        {"feature": "Latitude", "coefficient": -0.61, "abs_coefficient": 0.61},
    ],
    "per_class_importances": None,
    "model_version": "abc-123",
    "task": "regression",
    "note": "Coefficients are in the scaled feature space.",
}


@patch("proxyml.client.get")
def test_get_feature_importances_success(mock_get):
    mock_get.return_value = _mock_response(200, _IMPORTANCES_RESPONSE)
    result = get_feature_importances()
    assert result == _IMPORTANCES_RESPONSE
    mock_get.assert_called_once_with(endpoint="/explain/importance", params={})


@patch("proxyml.client.get")
def test_get_feature_importances_with_version(mock_get):
    mock_get.return_value = _mock_response(200, _IMPORTANCES_RESPONSE)
    get_feature_importances(version="abc-123")
    mock_get.assert_called_once_with(endpoint="/explain/importance", params={"version": "abc-123"})


@patch("proxyml.client.get")
def test_get_feature_importances_failure_returns_none(mock_get):
    mock_get.return_value = _mock_response(404, {"detail": "not found"})
    assert get_feature_importances() is None


# ---------------------------------------------------------------------------
# get_model_schema
# ---------------------------------------------------------------------------

_MODEL_SCHEMA_RESPONSE = {
    "features": [
        {"type": "continuous", "name": "age", "mean": 35.0, "std": 10.0, "min": 18.0, "max": 90.0},
        {"type": "categorical", "name": "gender", "valid_categories": {"M": 0.5, "F": 0.5}},
    ]
}


@patch("proxyml.client.get")
def test_get_model_schema_success(mock_get):
    mock_get.return_value = _mock_response(200, _MODEL_SCHEMA_RESPONSE)
    result = get_model_schema(version="abc-123")
    assert result == FeatureSchema.from_dict(_MODEL_SCHEMA_RESPONSE)
    mock_get.assert_called_once_with(endpoint="/surrogate/models/abc-123/schema", params={})


@patch("proxyml.client.get")
def test_get_model_schema_failure_returns_none(mock_get):
    mock_get.return_value = _mock_response(404, {"detail": "not found"})
    assert get_model_schema(version="no-such-version") is None


# ---------------------------------------------------------------------------
# explain_local
# ---------------------------------------------------------------------------

_EXPLAIN_LOCAL_RESPONSE = {
    "prediction": 1,
    "feature_contributions": [
        {"feature": "MedInc", "contribution": 0.5, "abs_contribution": 0.5},
        {"feature": "Latitude", "contribution": -0.2, "abs_contribution": 0.2},
    ],
    "intercept": 0.1,
    "probabilities": [0.2, 0.8],
    "per_class_contributions": None,
}


@patch("proxyml.client.post")
def test_explain_local_success(mock_post):
    mock_post.return_value = _mock_response(200, _EXPLAIN_LOCAL_RESPONSE)
    result = explain_local(instance=[1.0, 2.0])
    assert result == _EXPLAIN_LOCAL_RESPONSE
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["instance"] == [1.0, 2.0]
    assert "version" not in payload


@patch("proxyml.client.post")
def test_explain_local_with_version(mock_post):
    mock_post.return_value = _mock_response(200, _EXPLAIN_LOCAL_RESPONSE)
    uid = "550e8400-e29b-41d4-a716-446655440000"
    explain_local(instance=[1.0, 2.0], version=uid)
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["version"] == uid


@patch("proxyml.client.post")
def test_explain_local_failure_returns_none(mock_post):
    mock_post.return_value = _mock_response(422, {"detail": "bad input"})
    assert explain_local(instance=[1.0, 2.0]) is None


# ---------------------------------------------------------------------------
# explain_local_batch
# ---------------------------------------------------------------------------

_EXPLAIN_LOCAL_BATCH_RESPONSE = {
    "results": [_EXPLAIN_LOCAL_RESPONSE, _EXPLAIN_LOCAL_RESPONSE],
    "model_version": "surrogate-abc-regression",
    "task": "regression",
    "schema_warning": None,
}


@patch("proxyml.client.post")
def test_explain_local_batch_success(mock_post):
    mock_post.return_value = _mock_response(200, _EXPLAIN_LOCAL_BATCH_RESPONSE)
    instances = [[1.0, 2.0], [3.0, 4.0]]
    result = explain_local_batch(instances=instances)
    assert result == _EXPLAIN_LOCAL_BATCH_RESPONSE
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["instances"] == instances
    assert "version" not in payload


@patch("proxyml.client.post")
def test_explain_local_batch_with_version(mock_post):
    mock_post.return_value = _mock_response(200, _EXPLAIN_LOCAL_BATCH_RESPONSE)
    uid = "550e8400-e29b-41d4-a716-446655440000"
    explain_local_batch(instances=[[1.0, 2.0]], version=uid)
    payload = mock_post.call_args.kwargs["payload"]
    assert payload["version"] == uid


@patch("proxyml.client.post")
def test_explain_local_batch_failure_returns_none(mock_post):
    mock_post.return_value = _mock_response(422, {"detail": "bad input"})
    assert explain_local_batch(instances=[[1.0, 2.0]]) is None


# ---------------------------------------------------------------------------
# update_model
# ---------------------------------------------------------------------------

@patch("proxyml.client.patch")
def test_update_model_name(mock_patch):
    meta = {"version": "abc-123", "task": "regression", "name": "new name",
            "comments": None, "feature_names": None, "metrics": None,
            "trained_at": "2026-05-07T00:00:00", "mlflow_run_id": None}
    mock_patch.return_value = _mock_response(200, meta)
    result = update_model("abc-123", name="new name")
    assert result == meta
    payload = mock_patch.call_args.kwargs["payload"]
    assert payload == {"name": "new name"}


@patch("proxyml.client.patch")
def test_update_model_comments(mock_patch):
    mock_patch.return_value = _mock_response(200, {})
    update_model("abc-123", comments="some notes")
    payload = mock_patch.call_args.kwargs["payload"]
    assert payload == {"comments": "some notes"}


@patch("proxyml.client.patch")
def test_update_model_both_fields(mock_patch):
    mock_patch.return_value = _mock_response(200, {})
    update_model("abc-123", name="prod", comments="v2 data")
    payload = mock_patch.call_args.kwargs["payload"]
    assert payload == {"name": "prod", "comments": "v2 data"}


@patch("proxyml.client.patch")
def test_update_model_clear_field(mock_patch):
    mock_patch.return_value = _mock_response(200, {})
    update_model("abc-123", comments=None)
    payload = mock_patch.call_args.kwargs["payload"]
    assert payload == {"comments": None}


def test_update_model_no_fields_raises():
    with pytest.raises(ValueError):
        update_model("abc-123")


@patch("proxyml.client.patch")
def test_update_model_failure_returns_none(mock_patch):
    mock_patch.return_value = _mock_response(404, {"detail": "not found"})
    assert update_model("abc-123", name="x") is None


# ---------------------------------------------------------------------------
# _ci_headers
# ---------------------------------------------------------------------------

def test_ci_headers_raises_without_token(monkeypatch):
    monkeypatch.delenv("PROXYML_CI_TOKEN", raising=False)
    with pytest.raises(EnvironmentError, match="PROXYML_CI_TOKEN"):
        _ci_headers()


def test_ci_headers_reads_env(monkeypatch):
    monkeypatch.setenv("PROXYML_CI_TOKEN", "test-ci-token")
    h = _ci_headers()
    assert h["X-CI-TOKEN"] == "test-ci-token"
    assert h["Content-Type"] == "application/json"


def test_ci_headers_explicit_token_overrides_env(monkeypatch):
    monkeypatch.setenv("PROXYML_CI_TOKEN", "env-token")
    h = _ci_headers(ci_token="explicit-token")
    assert h["X-CI-TOKEN"] == "explicit-token"


# ---------------------------------------------------------------------------
# upload_challenger / get_challenger_summary
# ---------------------------------------------------------------------------

@patch("proxyml.client.post")
def test_upload_challenger_success(mock_post, monkeypatch):
    monkeypatch.setenv("PROXYML_CI_TOKEN", "test-ci-token")
    mock_post.return_value = _mock_response(202, {"status": "ok", "challenger_version": "v1", "task": "regression"})
    payload = {"export": {}, "challenger_metrics": {"r2": 0.9}, "champion_metrics": {"r2": 0.8}}

    result = upload_challenger(payload)

    assert result == {"status": "ok", "challenger_version": "v1", "task": "regression"}
    mock_post.assert_called_once_with(
        endpoint="/ci/challenger", payload=payload, headers={"Content-Type": "application/json", "X-CI-TOKEN": "test-ci-token"},
    )


@patch("proxyml.client.post")
def test_upload_challenger_failure_returns_none(mock_post, monkeypatch):
    monkeypatch.setenv("PROXYML_CI_TOKEN", "test-ci-token")
    mock_post.return_value = _mock_response(401, {"detail": "invalid token"})
    assert upload_challenger({}) is None


def test_upload_challenger_raises_without_ci_token(monkeypatch):
    monkeypatch.delenv("PROXYML_CI_TOKEN", raising=False)
    with pytest.raises(EnvironmentError, match="PROXYML_CI_TOKEN"):
        upload_challenger({})


@patch("proxyml.client.get")
def test_get_challenger_summary_success(mock_get, monkeypatch):
    monkeypatch.setenv("PROXYML_CI_TOKEN", "test-ci-token")
    summary = {"winner": "challenger", "primary_metric": "r2", "markdown_summary": "**ProxyML challenger beats champion**"}
    mock_get.return_value = _mock_response(200, summary)

    result = get_challenger_summary()

    assert result == summary
    mock_get.assert_called_once_with(
        endpoint="/ci/challenger/summary", headers={"Content-Type": "application/json", "X-CI-TOKEN": "test-ci-token"},
    )


@patch("proxyml.client.get")
def test_get_challenger_summary_failure_returns_none(mock_get, monkeypatch):
    monkeypatch.setenv("PROXYML_CI_TOKEN", "test-ci-token")
    mock_get.return_value = _mock_response(404, {"detail": "no challenger uploaded"})
    assert get_challenger_summary() is None


# ---------------------------------------------------------------------------
# data drift
# ---------------------------------------------------------------------------

@patch("proxyml.client.get", return_value=_mock_response(404, {}))
@patch("proxyml.client.post")
def test_check_data_drift_sends_summary_not_rows(mock_post, _get):
    verdict = {"status": "pass", "passed": True, "summary": {"drifted": 0}, "features": []}
    mock_post.return_value = _mock_response(200, verdict)
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "x"]})

    result = check_data_drift("m1", df, label="nightly", thresholds={"mean_shift": 0.5}, baseline_n_samples=900)

    assert result == verdict
    kwargs = mock_post.call_args.kwargs
    assert kwargs["endpoint"] == "/surrogate/m1/data-drift"
    payload = kwargs["payload"]
    assert payload["n_samples"] == 3
    assert [f["name"] for f in payload["features"]] == ["a", "b"]
    assert payload["label"] == "nightly"
    assert payload["thresholds"] == {"mean_shift": 0.5}
    assert payload["baseline_n_samples"] == 900
    assert "covariance_matrix" not in payload
    assert set(payload["features"][0]) <= {"name", "type", "immutable", "mean", "std", "min", "max"}  # statistics only


@patch("proxyml.client.get", return_value=_mock_response(404, {}))
@patch("proxyml.client.post")
def test_check_data_drift_omits_optional_fields(mock_post, _get):
    mock_post.return_value = _mock_response(200, {"status": "pass", "summary": {}})
    check_data_drift("m1", pd.DataFrame({"a": [1.0, 2.0]}))
    assert set(mock_post.call_args.kwargs["payload"]) == {"n_samples", "features"}


@patch("proxyml.client.get", return_value=_mock_response(404, {}))
@patch("proxyml.client.post")
def test_check_data_drift_failure_returns_none(mock_post, _get):
    mock_post.return_value = _mock_response(404, {"detail": "Model not found"})
    assert check_data_drift("nope", pd.DataFrame({"a": [1.0]})) is None


def _ordinal_baseline() -> dict:
    return {"features": [
        {"type": "numeric_ordinal", "name": "grade", "categories": [1, 2, 3], "mean": 2.0, "std": 0.8},
        {"type": "categorical_ordinal", "name": "size", "categories": ["S", "M", "L"], "probabilities": [0.3, 0.4, 0.3]},
        {"type": "count", "name": "visits", "lambda": 3.0, "max": 9},
        {"type": "continuous", "name": "score", "mean": 0.0, "std": 1.0, "min": -3.0, "max": 3.0},
    ]}


@patch("proxyml.client.get")
@patch("proxyml.client.post")
def test_check_data_drift_follows_the_models_types(mock_post, mock_get):
    mock_get.return_value = _mock_response(200, _ordinal_baseline())
    mock_post.return_value = _mock_response(200, {"status": "pass", "summary": {}})
    df = pd.DataFrame({
        "grade": [1, 2, 3, 2, 2, 1],
        "size": ["S", "M", "M", "L", "M", "XL"],
        "visits": [1, 2, 3, 4, 5, 6],
        "score": [1, 0, 2, -1, 0, 1],  # integer dtype, but the model says continuous
    })
    check_data_drift("m1", df)
    mock_get.assert_called_once_with(endpoint="/surrogate/models/m1/schema", params={})
    types = {f["name"]: f["type"] for f in mock_post.call_args.kwargs["payload"]["features"]}
    assert types == {"grade": "numeric_ordinal", "size": "categorical_ordinal", "visits": "count", "score": "continuous"}
    size = next(f for f in mock_post.call_args.kwargs["payload"]["features"] if f["name"] == "size")
    assert size["categories"] == ["S", "M", "L", "XL"]  # baseline order first, new category appended
    assert sum(size["probabilities"]) == pytest.approx(1.0)


@patch("proxyml.client.get", return_value=_mock_response(404, {"detail": "nope"}))
@patch("proxyml.client.post")
def test_check_data_drift_falls_back_to_inferred_types_if_baseline_unavailable(mock_post, _get):
    mock_post.return_value = _mock_response(200, {"status": "pass", "summary": {}})
    check_data_drift("m1", pd.DataFrame({"grade": [1, 2, 3]}))
    assert mock_post.call_args.kwargs["payload"]["features"][0]["type"] == "count"


@patch("proxyml.client.get", side_effect=RuntimeError("network down"))
@patch("proxyml.client.post")
def test_check_data_drift_survives_baseline_fetch_error(mock_post, _get):
    mock_post.return_value = _mock_response(200, {"status": "pass", "summary": {}})
    assert check_data_drift("m1", pd.DataFrame({"grade": [1, 2, 3]})) is not None


@patch("proxyml.client.get")
@patch("proxyml.client.post")
def test_check_data_drift_align_to_model_false_and_explicit_schema_skip_the_fetch(mock_post, mock_get):
    mock_post.return_value = _mock_response(200, {"status": "pass", "summary": {}})
    df = pd.DataFrame({"grade": [1, 2, 3]})
    check_data_drift("m1", df, align_to_model=False)
    check_data_drift("m1", df, schema=get_schema(df))
    mock_get.assert_not_called()


@patch("proxyml.client.get")
@patch("proxyml.client.post")
def test_check_data_drift_still_reports_a_real_type_change(mock_post, mock_get):
    mock_get.return_value = _mock_response(200, _ordinal_baseline())
    mock_post.return_value = _mock_response(200, {"status": "drift", "summary": {"type_changed": 1}})
    df = pd.DataFrame({"score": ["high", "low", "high"]})  # a continuous feature that turned into text
    check_data_drift("m1", df)
    assert mock_post.call_args.kwargs["payload"]["features"][0]["type"] == "categorical"


def test_check_data_drift_requires_rows():
    with pytest.raises(ValueError):
        check_data_drift("m1", None)
    with pytest.raises(ValueError):
        check_data_drift("m1", pd.DataFrame({"a": []}))


@patch("proxyml.client.get")
def test_list_and_get_drift_checks(mock_get):
    mock_get.return_value = _mock_response(200, {"snapshots": []})
    assert list_drift_checks("m1", limit=5) == {"snapshots": []}
    mock_get.assert_called_with(endpoint="/surrogate/m1/data-drift", params={"limit": 5})
    mock_get.return_value = _mock_response(200, {"snapshot_id": "s1"})
    assert get_drift_check("m1", "s1") == {"snapshot_id": "s1"}
    mock_get.return_value = _mock_response(404, {})
    assert get_drift_check("m1", "zz") is None


@patch("proxyml.client.put")
def test_put_schema_sends_n_samples_only_when_given(mock_put):
    mock_put.return_value = _mock_response(200, {"features": []})
    put_schema(FeatureSchema(features=[]), name="s", n_samples=321)
    mock_put.assert_called_once_with(endpoint="/schema/s", payload={"features": [], "n_samples": 321})


@patch("proxyml.client.train_surrogate")
@patch("proxyml.client.put_schema")
def test_train_auto_surrogate_records_row_count(mock_put_schema, mock_train):
    mock_put_schema.return_value = FeatureSchema(features=[])
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 0, 1]})
    train_auto_surrogate(df, "y", schema_name="s")
    assert mock_put_schema.call_args.kwargs["n_samples"] == 4


@patch("proxyml.client.put")
def test_put_schema_sends_source_only_when_given(mock_put):
    mock_put.return_value = _mock_response(200, {"features": []})
    put_schema(FeatureSchema(features=[]), name="s")
    assert "source" not in mock_put.call_args.kwargs["payload"]
    put_schema(FeatureSchema(features=[]), name="s", source="hand_written")
    assert mock_put.call_args.kwargs["payload"]["source"] == "hand_written"
    with pytest.raises(ValueError):
        put_schema(FeatureSchema(features=[]), name="s", source="guess")


@patch("proxyml.client.train_surrogate")
@patch("proxyml.client.put_schema")
def test_train_auto_surrogate_declares_its_schema_as_data(mock_put_schema, mock_train):
    mock_put_schema.return_value = FeatureSchema(features=[])
    train_auto_surrogate(pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 0, 1]}), "y", schema_name="s")
    assert mock_put_schema.call_args.kwargs["source"] == "data"


@patch("proxyml.client.delete")
def test_delete_drift_check(mock_delete):
    mock_delete.return_value = _mock_response(204, None)
    assert delete_drift_check("m1", "s1") is True
    mock_delete.assert_called_once_with(endpoint="/surrogate/m1/data-drift/s1")
    mock_delete.return_value = _mock_response(404, {"detail": "Drift check not found"})
    assert delete_drift_check("m1", "zz") is False
    mock_delete.return_value = _mock_response(500, {})
    assert delete_drift_check("m1", "s1") is False


@pytest.mark.parametrize("batch", [False, True])
@patch("proxyml.client.post")
def test_counterfactual_warning_logged_when_result_returned(mock_post, batch, caplog):
    item = {"counterfactual": [1.5, "yes"], "warning": "search was widened"}
    names = {"feature_names": ["x", "flag"], "feature_types": ["numeric_continuous", "categorical_nominal"]}
    body = {"results": [item], **names} if batch else {**item, **names}
    mock_post.return_value = MagicMock(status_code=200, json=lambda: body)
    if batch:
        result = find_counterfactuals([[1.0, "no"]], target="good")[0]
    else:
        result = find_counterfactual([1.0, "no"], target="good")
    assert result is not None
    assert "Counterfactual warning: search was widened" in caplog.text
