import logging
import os
from pathlib import Path
from typing import Any

import orjson
import numpy as np
import pandas as pd
import requests
from pandas.api.types import is_float_dtype, is_integer_dtype

from proxyml.schema_builder import get_schema, get_schema_like
from proxyml_core.export import ExportError, SurrogateExport
from proxyml_core.inference import CONTRIBUTION_NOTE, LocalSurrogate
from proxyml_core.inputs import InputError, normalize_values
from proxyml_core.neighbors import row_neighbors
from proxyml_core.schema import FeatureSchema, match_category

logger = logging.getLogger(__name__)

_BOOL_STRINGS = {"true", "false"}
_TIMEOUT = 120


# ── array values never leave the machine ─────────────────────────────────────
# An array feature (embedding etc.) is summarized in the schema and sent as null in
# every instance/sample; the server rejects anything else. These helpers null array
# values on the way out and restore the caller's local values in results.

def _is_array_value(v: Any) -> bool:
    return isinstance(v, (list, tuple, np.ndarray))


def _strip_arrays(row: Any) -> list:
    """A row with every array value (list/tuple/ndarray) replaced by None."""
    return [None if _is_array_value(v) else v for v in row]


def _strip_rows(rows: Any) -> list[list]:
    return [_strip_arrays(r) for r in rows]


def _restore_arrays(counterfactual: list | None, sample: Any) -> list | None:
    """Put the caller's array values back into a result row the server returned with nulls."""
    if counterfactual is None:
        return None
    out = list(counterfactual)
    for i, v in enumerate(sample):
        if _is_array_value(v) and i < len(out):
            out[i] = np.asarray(v, dtype=float).tolist()
    return out


def _frame_from_row(row: list, feature_names: list[str], feature_types: list[str]) -> pd.DataFrame:
    """One-row DataFrame; array cells hold a numpy vector (object dtype)."""
    df = pd.DataFrame([[None if t == "array" else v for v, t in zip(row, feature_types)]], columns=feature_names)
    for col, ftype, v in zip(feature_names, feature_types, row):
        if ftype == "array":
            df[col] = pd.Series([None if v is None else np.asarray(v, dtype=float)], dtype=object)
        else:
            df[col] = _cast_column(df[col], ftype)
    return df


class _ErrorResponse:
    """Returned by HTTP helpers when a network-level error occurs."""
    status_code = 0
    text = ""

    def json(self) -> dict:
        return {}


def _base_url() -> str:
    return os.getenv("PROXYML_BASE_URL", "https://api.proxyml.ai/api/v1")


def _headers() -> dict:
    """
    Constructs the request headers required for making calls to the ProxyML API.
    """
    api_key = os.getenv("PROXYML_API_KEY", "")
    if not api_key:
        raise EnvironmentError(
            "PROXYML_API_KEY is not set. "
            "Set the environment variable before using the SDK."
        )
    return {
        'Content-Type': 'application/json',
        'X-API-KEY': api_key,
    }


def _ci_headers(ci_token: str | None = None) -> dict:
    """
    Constructs request headers authenticated with a project-scoped CI token
    rather than the account-wide PROXYML_API_KEY — see upload_challenger()
    and get_challenger_summary().
    """
    token = ci_token or os.getenv("PROXYML_CI_TOKEN", "")
    if not token:
        raise EnvironmentError(
            "PROXYML_CI_TOKEN is not set and no ci_token was provided. "
            "Mint one from the ProxyML dashboard for this project, then set the "
            "environment variable or pass ci_token= explicitly."
        )
    return {
        'Content-Type': 'application/json',
        'X-CI-TOKEN': token,
    }


def post(
    endpoint: str, payload: dict, headers: dict | None = None
) -> requests.models.Response | _ErrorResponse:
    """
    POSTs a request to a ProxyML API endpoint.

    Args:
        endpoint (str): ProxyML API endpoint.  PROXYML_BASE_URL is prepended e.g. use endpoint='/schemas' not 'https://api.proxyml.ai/api/v1/schemas'.
        payload (dict): JSON payload to POST.
        headers (dict): overrides the default X-API-KEY auth headers, e.g. with _ci_headers().

    Returns:
        requests Response object.
    """
    try:
        return requests.post(
            url=f'{_base_url()}{endpoint}',
            data=orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY),
            headers=headers if headers is not None else _headers(),
            timeout=_TIMEOUT,
        )
    except requests.exceptions.RequestException as exc:
        logger.error("Network error POSTing to %s: %s", endpoint, exc)
        return _ErrorResponse()


def put(endpoint: str, payload: dict) -> requests.models.Response | _ErrorResponse:
    """
    PUTs a request to a ProxyML API endpoint.

    Args:
        endpoint (str): ProxyML API endpoint.  PROXYML_BASE_URL is prepended e.g. use endpoint='/schemas' not 'https://api.proxyml.ai/api/v1/schemas'.
        payload (dict): JSON payload to PUT.

    Returns:
        requests Response object.
    """
    try:
        return requests.put(
            url=f'{_base_url()}{endpoint}',
            data=orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY),
            headers=_headers(),
            timeout=_TIMEOUT,
        )
    except requests.exceptions.RequestException as exc:
        logger.error("Network error PUTting to %s: %s", endpoint, exc)
        return _ErrorResponse()


def get(
    endpoint: str, params: dict | None = None, headers: dict | None = None
) -> requests.models.Response | _ErrorResponse:
    """
    GETs a request to a ProxyML API endpoint.

    Args:
        endpoint (str): ProxyML API endpoint.  PROXYML_BASE_URL is prepended e.g. use endpoint='/schemas' not 'https://api.proxyml.ai/api/v1/schemas'.
        params (dict): query parameters.
        headers (dict): overrides the default X-API-KEY auth headers, e.g. with _ci_headers().

    Returns:
        requests Response object.
    """
    try:
        return requests.get(
            url=f'{_base_url()}{endpoint}',
            headers=headers if headers is not None else _headers(),
            params=params,
            timeout=_TIMEOUT,
        )
    except requests.exceptions.RequestException as exc:
        logger.error("Network error GETting %s: %s", endpoint, exc)
        return _ErrorResponse()


def patch(endpoint: str, payload: dict) -> requests.models.Response | _ErrorResponse:
    """
    PATCHes a request to a ProxyML API endpoint.

    Args:
        endpoint (str): ProxyML API endpoint.
        payload (dict): JSON payload to PATCH.

    Returns:
        requests Response object.
    """
    try:
        return requests.patch(
            url=f'{_base_url()}{endpoint}',
            data=orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY),
            headers=_headers(),
            timeout=_TIMEOUT,
        )
    except requests.exceptions.RequestException as exc:
        logger.error("Network error PATCHing %s: %s", endpoint, exc)
        return _ErrorResponse()


def delete(endpoint: str) -> requests.models.Response | _ErrorResponse:
    """
    DELETE request to a ProxyML API endpoint.

    Args:
        endpoint (str): ProxyML API endpoint.  PROXYML_BASE_URL is prepended e.g. use endpoint='/schemas' not 'https://api.proxyml.ai/api/v1/schemas'.

    Returns:
        requests Response object.
    """
    try:
        return requests.delete(
            url=f'{_base_url()}{endpoint}',
            headers=_headers(),
            timeout=_TIMEOUT,
        )
    except requests.exceptions.RequestException as exc:
        logger.error("Network error DELETEing %s: %s", endpoint, exc)
        return _ErrorResponse()


def put_schema(
    schema: FeatureSchema, name: str, n_samples: int | None = None, source: str | None = None,
) -> FeatureSchema | None:
    """
    Uploads a data schema.

    Args:
        schema (FeatureSchema): data schema object, e.g. from get_schema()
        name (str): name for the schema.
        n_samples (int): number of rows the schema's statistics were computed from,
            if known. Stored with surrogates trained on this schema so that data
            drift checks can allow for how noisy a small training set's statistics
            are. Needs alposit 0.4.0+; older servers ignore it.
        source (str): where the schema's statistics came from: "data" (computed
            from real rows, e.g. by get_schema() and not edited) or "hand_written".
            Leave it out if you are not sure. Recorded with surrogates trained on
            this schema and reported as ``baseline_source`` on data drift checks.
            Older servers ignore it.
    Returns:
        The stored FeatureSchema, or None if the return code was not 200.
    """
    if source is not None and source not in ("data", "hand_written"):
        raise ValueError("source must be 'data', 'hand_written' or None")
    payload = schema.to_dict()
    if n_samples is not None:
        payload['n_samples'] = int(n_samples)
    if source is not None:
        payload['source'] = source
    r = put(endpoint=f'/schema/{name}', payload=payload)
    if r.status_code == 200:
        logger.info("Schema '%s' uploaded successfully", name)
        return FeatureSchema.from_dict(r.json())
    logger.error(
        "Schema upload failed with status %s: %s",
        r.status_code,
        r.text
    )
    return None


def fetch_schema(name: str) -> FeatureSchema | None:
    """Retrieve a stored feature schema by name."""
    r = get(endpoint=f'/schema/{name}', params={})
    if r.status_code == 200:
        payload = r.json()
        if payload.get('schema_warning'):
            logger.warning(payload['schema_warning'])
        return FeatureSchema.from_dict(payload)
    logger.error(
        "Fetch schema failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def list_schemas() -> list[dict] | None:
    """Return all named schemas for the authenticated user."""
    r = get(endpoint='/schemas', params={})
    if r.status_code == 200:
        return r.json()['schemas']
    logger.error(
        "List schemas failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def delete_schema(name: str) -> bool:
    """Delete a named schema. Returns True on success, False if not found."""
    r = delete(endpoint=f'/schema/{name}')
    if r.status_code == 204:
        return True
    if r.status_code == 404:
        logger.warning("Schema '%s' not found", name)
        return False
    logger.error(
        "Delete schema failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return False


def _cast_column(series: pd.Series, ftype: str) -> pd.Series:
    """
    Casts a pandas Series to a Python type based on a specified ftype.

    Args:
        series (pd.Series): data to cast
        ftype (str): type of conversion, one of "continuous", "count", "numeric_ordinal", "categorical", or "categorical_ordinal".
    Returns:
        pd.Series cast to specific ftype.
    """
    if ftype in ("continuous",):
        return series.astype(float)
    if ftype in ("count", "numeric_ordinal"):
        return series.astype(int)
    if ftype in ("categorical", "categorical_ordinal"):
        # convert "true"/"false" strings back to booleans when appropriate
        unique = {str(v).lower() for v in series.dropna().unique()}
        if unique <= _BOOL_STRINGS:
            return series.map(lambda v: {"true": True, "false": False}.get(str(v).lower(), v))
    return series


class _LocalResponse:
    """A locally computed result, shaped like the API response it replaces."""
    def __init__(self, status_code: int, body: dict | None = None, text: str = ""):
        self.status_code, self._body, self.text = status_code, body, text

    def json(self) -> dict:
        return self._body


def _blend_locally(n: int, sample: list, schema_name: str, perturbation_scale: float | None) -> _LocalResponse:
    """Perturb a real row on this machine; only the schema is downloaded."""
    scale = 0.1 if perturbation_scale is None else perturbation_scale
    if not 0 < scale <= 1:
        return _LocalResponse(422, text="perturbation_scale must be greater than 0 and at most 1")
    schema = fetch_schema(schema_name)
    if schema is None:
        return _LocalResponse(404, text=f"Schema '{schema_name}' could not be fetched")
    features = schema.features
    try:
        instance = normalize_values(_strip_arrays(sample), features)
        rows = row_neighbors(instance, features, n, scale)
    except (ValueError, TypeError) as e:
        return _LocalResponse(422, text=str(e))
    return _LocalResponse(200, {
        'feature_names': [f.name for f in features],
        'feature_types': [f.type for f in features],
        'samples': [[v.item() if hasattr(v, "item") else v for v in row] for row in rows],
    })


def synthesize_data(
    num_points: int = 100,
    sample: list | None = None,
    as_df: bool = True,
    *,
    schema_name: str,
    array_source: pd.DataFrame | None = None,
    perturbation_scale: float | None = None,
) -> Any:
    """
    Synthesizes data based on a data schema.

    Args:
        num_points (int): number of samples to synthesize, defaults to 100.
        sample (list): if specified, returns variations of this sample only, generated on your machine
            from the downloaded schema; the sample is not sent. They are close copies of it (immutable
            columns exactly), so training on them uploads rows like your own. If not specified (default),
            all synthesized data is sampled from the data schema.
        as_df (bool): if True (default), data are returned as a pandas DataFrame.
        schema_name (str): name of the data schema to use to generate the data.
        array_source (DataFrame): your own rows, used only to fill array features
            (embeddings etc.) when ``sample`` is not given. The server never synthesizes
            or receives array values, so a global draw has nothing to fill them with:
            each synthetic row gets the array of a randomly chosen row of this frame
            (never uploaded). The link between the array and the other features is lost.
            Without it the array columns are None. With ``sample``, every row carries
            the sample's own array value.
        perturbation_scale (float): only used with ``sample``. How far the local perturbations
            around the sample wander, as a fraction of each feature's standard deviation
            (0 < value <= 1). Left unset, the server's default (0.1) applies. If your model is
            very confident near the sample, every neighbour may get the same prediction and a
            surrogate trained on them has nothing to learn from: try 0.3 to 1.0.
    Returns:
        JSON object representing the synthesized data if as_df=False, a pandas DataFrame if as_df=True, or None if an error occurred.
    """
    if perturbation_scale is not None and sample is None:
        raise ValueError("perturbation_scale only applies when `sample` is given.")
    if sample is None:
        r = post(endpoint='/synthesize/neighbors', payload={'n': num_points, 'schema_name': schema_name})
    else:
        r = _blend_locally(num_points, sample, schema_name, perturbation_scale)
    if r.status_code == 200:
        payload = r.json()
        names, types = payload['feature_names'], payload['feature_types']
        for pos, (col, ftype) in enumerate(zip(names, types)):
            if ftype != "array":
                continue
            if sample is not None and _is_array_value(sample[pos]):
                vec = np.asarray(sample[pos], dtype=float).tolist()
                for row in payload['samples']:
                    row[pos] = list(vec)
            elif sample is None and array_source is not None and col in array_source.columns:
                pool = array_source[col].dropna().tolist()
                if pool:
                    picks = np.random.randint(0, len(pool), size=len(payload['samples']))
                    for row, k in zip(payload['samples'], picks):
                        row[pos] = np.asarray(pool[k], dtype=float).tolist()
            else:
                logger.warning(
                    "Array feature '%s' is returned as None: array values are never synthesized "
                    "server-side. Pass sample= or array_source= to fill it.", col,
                )
        if as_df:
            df = pd.DataFrame(payload['samples'], columns=names)
            for col, ftype in zip(names, types):
                if ftype == "array":
                    df[col] = pd.Series([None if v is None else np.asarray(v, dtype=float) for v in df[col]], dtype=object)
                else:
                    df[col] = _cast_column(df[col], ftype)
            return df
        return payload
    logger.error(
        "Data synthesis failed with status %s: %s",
        r.status_code,
        r.text
    )
    return None


def train_surrogate(
        samples: list,
        predictions: list,
        feature_names: list[str] | None,
        task: str = 'auto',
        test_size: float = 0.2,
        *,
        schema_name: str,
        name: str | None = None,
        comments: str | None = None,
    ) -> Any:
    """
    Trains a surrogate model to predict a "black box" model's predictions.

    The rows you pass are uploaded as they are: pass synthetic rows to keep real data local.

    Args:
        samples (list): list of samples that were provided to the black box for inference, e.g. the output from synthesize_data().
        predictions (list): the inferences on the samples, made by the black box model.
        feature_names (list): names of the features (columns) in the data.
        task (str): specifies the modeling task, one of "classification," "regression," or "auto" in which case ProxyML will attempt to automatically determine the modeling task.
        test_size (float): fraction of the data to set aside for test data, defaults to 0.2.
        schema_name (str): name of the data schema to use.
        name (str): an optional name for the surrogate.
        comments (str): an optional comment string for the surrogate.
    Returns:
        JSON object denoting surrogate training result, or None if an error occurred.
    """
    payload = {
        'samples': _strip_rows(samples),  # array values never leave this machine
        'predictions': predictions,
        'feature_names': feature_names,
        'task': task,
        'test_size': test_size,
        'schema_name': schema_name,
    }
    if name is not None:
        payload['name'] = name
    if comments is not None:
        payload['comments'] = comments
    r = post(endpoint='/surrogate/train', payload=payload)
    if r.status_code == 200:
        return r.json()
    logger.error(
        "Surrogate training failed with status %s: %s",
        r.status_code,
        r.text
    )
    return None


def _like_source(synthetic: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """Give synthetic columns the dtypes and category values of the caller's own frame,
    so their model sees 3 rather than 3.2 and 2 rather than "2"."""
    out = synthetic.copy()
    for col in source.columns:
        original = source[col].dtype
        if is_integer_dtype(original):
            out[col] = pd.to_numeric(out[col]).round().astype(original)
        elif is_float_dtype(original):
            continue
        elif original == object or isinstance(original, (pd.CategoricalDtype, pd.StringDtype)):
            values = list(source[col].dropna())
            if values and _is_array_value(values[0]):
                continue
            spelled = {str(v).lower(): v for v in values}
            out[col] = out[col].map(lambda v: spelled.get(str(v).lower(), v)).astype(original)
        elif original == bool:
            out[col] = out[col].map(lambda v: str(v).lower() == "true").astype(bool)
    return out[list(source.columns)]


def train_auto_surrogate(
        data: str | Path | pd.DataFrame,
        model: Any = None,
        feature_names: list[str] | None = None,
        task: str = 'auto',
        test_size: float = 0.2,
        *,
        schema_name: str,
        target_col: str | None = None,
        n_samples: int = 1000,
        immutable_cols: list[str] | None = None,
        allow_high_cardinality: list[str] | None = None,
        name: str | None = None,
        comments: str | None = None,
    ) -> Any:
    """
    Trains a surrogate of your model in one call, without your rows leaving the machine.

    A schema (summary statistics and category names) is inferred from ``data`` and
    uploaded, synthetic rows are generated from it, ``model`` labels them here, and
    the surrogate is trained on those synthetic rows and labels.

    Args:
        data (str | Path | DataFrame): your own rows (a CSV path or a DataFrame), in
            the columns your model takes. Used to infer the schema; never uploaded.
        model: your model: an object with ``predict``, or a function. It receives a
            DataFrame with the columns of ``data`` and returns one prediction per row.
        feature_names (list): subset of feature columns to train on; omit for all.
        task (str): "classification," "regression," or "auto".
        test_size (float): fraction of the synthetic data set aside for testing.
        schema_name (str): name to store the inferred schema under.
        target_col (str): a label column in ``data`` to leave out of the features.
        n_samples (int): number of synthetic rows to label and train on.
        immutable_cols (list): passed through to get_schema().
        allow_high_cardinality (list): passed through to get_schema().
        name (str): an optional name for the surrogate.
        comments (str): an optional comment string for the surrogate.
    Returns:
        JSON object denoting surrogate training result, or None if the schema upload,
        synthesis or training failed.
    """
    predict_fn = getattr(model, "predict", None) or model
    if not callable(predict_fn):
        raise TypeError(
            "train_auto_surrogate now takes your model (an object with predict, or a function) as its "
            "second argument, so that only synthetic rows are uploaded. It no longer trains on a column "
            "of answers: pass the model, and target_col='...' if the data has a label column to leave out."
        )
    df = data if isinstance(data, pd.DataFrame) else pd.read_csv(data)
    features_df = df if target_col is None else df.drop(columns=[target_col])

    schema = get_schema(features_df, immutable_cols=immutable_cols, allow_high_cardinality=allow_high_cardinality)
    if put_schema(schema, name=schema_name, n_samples=len(features_df), source="data") is None:
        return None
    synthetic = synthesize_data(n_samples, schema_name=schema_name, array_source=features_df)
    if synthetic is None:
        return None
    synthetic = _like_source(synthetic, features_df)

    predictions = np.asarray(predict_fn(synthetic)).ravel().tolist()
    if len(predictions) != len(synthetic):
        raise ValueError(f"The model returned {len(predictions)} predictions for {len(synthetic)} rows.")

    return train_surrogate(
        samples=synthetic.astype(object).values.tolist(),
        predictions=predictions,
        feature_names=feature_names,
        task=task,
        test_size=test_size,
        schema_name=schema_name,
        name=name,
        comments=comments,
    )


def export_surrogate(version: str) -> SurrogateExport | None:
    """
    Exports a surrogate model — classes, intercept, per_class_intercepts, features,
    scalers, etc.; everything required to reconstruct the surrogate. Score it locally,
    with zero sklearn, via proxyml_core.export.predict_from_export(export, sample).

    Args:
        version (str): name of the surrogate to export
    Returns:
        SurrogateExport, or None if an error occurred.
    """
    r = get(endpoint=f'/surrogate/models/{version}/export', params=dict())
    if r.status_code == 200:
        return SurrogateExport.from_dict(r.json())
    logger.error(
        "Surrogate export failed (version=%s, status=%s): %s",
        version, r.status_code, r.text,
    )
    return None


# ── local inference ──────────────────────────────────────────────────────────
# Predict, explain and counterfactual calls run on this machine from the model's
# export. Only the model is downloaded; the rows you ask about are never sent.

_surrogate_cache: dict[tuple, tuple[LocalSurrogate, str | None]] = {}


def _load_surrogate(version: str | None) -> tuple[LocalSurrogate, str | None] | None:
    """The requested (default: latest) model, ready to score, with its schema warning."""
    if version is None:
        listing = list_models(limit=1)
        if not listing or not listing.get('models'):
            logger.error("No surrogate model found. Train one first.")
            return None
        version = listing['models'][0]['version']
    key = (_base_url(), os.getenv("PROXYML_API_KEY", ""), version)
    if key not in _surrogate_cache:
        export = export_surrogate(version)
        if export is None:
            return None
        try:
            _surrogate_cache[key] = (LocalSurrogate(export), export.schema_warning)
        except ExportError as e:
            logger.error("Cannot run model %s locally: %s", version, e)
            return None
    return _surrogate_cache[key]


def _run_locally(what: str, version: str | None, call) -> Any:
    """call(model, schema_warning) on the local model; None (logged) if that is not possible."""
    loaded = _load_surrogate(version)
    if loaded is None:
        return None
    try:
        return call(*loaded)
    except (InputError, ExportError, ValueError, TypeError) as e:
        logger.error("%s failed: %s", what, e)
        return None


# ── checking counterfactuals against the caller's model ──────────────────────
# How far past the surrogate's boundary to aim, in logits. None is the usual
# counterfactual; the rest are tried only while the caller's model disagrees.
_MODEL_MARGINS = (None, 2.0, 4.0, 8.0)


def _predict_fn(model: Any) -> Any:
    fn = getattr(model, "predict", None) or model
    if not callable(fn):
        raise TypeError("model must be an object with predict, or a function")
    return fn


def _as_python(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _like_value(value: Any, original: Any) -> Any:
    """``value``, in the type the caller used for this feature."""
    if isinstance(original, bool):
        return str(value).lower() == "true"
    if isinstance(original, str):
        return str(value)
    if isinstance(original, int):
        number = float(value)
        return int(number) if number.is_integer() else number
    if isinstance(original, float):
        return float(value)
    return value


def _model_row(row: list, sample: list, normalized: Any) -> list:
    """``row`` as the caller's model should see it: unchanged values are exactly the sample's."""
    out = []
    for value, original, before in zip(row, sample, normalized):
        original = _as_python(original)
        if _is_array_value(original) or value == before:
            out.append(original)
        else:
            out.append(_like_value(value, original))
    return out


def _checked_counterfactuals(samples: list, target: Any, version: str | None, model: Any) -> tuple | None:
    """Counterfactuals pushed further until the caller's ``model`` reaches ``target``.

    Returns (surrogate, schema_warning, results), or None (logged) if the
    surrogate cannot be used. Errors from ``model`` itself are raised.
    """
    predict_fn = _predict_fn(model)
    loaded = _load_surrogate(version)
    if loaded is None:
        return None
    surrogate, schema_warning = loaded
    samples = [list(s) for s in samples]
    try:
        goal = surrogate.target(target)
        stripped = _strip_rows(samples)
        normalized = [normalize_values(row, surrogate.features) for row in stripped]
        results = surrogate.counterfactuals(stripped, target)
    except (InputError, ExportError, ValueError, TypeError) as e:
        logger.error("Counterfactual failed: %s", e)
        return None

    classify = surrogate.task != "regression"
    point_target = not classify and not isinstance(goal, tuple)
    proba_fn = getattr(model, "predict_proba", None)
    column = None
    if classify and proba_fn is not None and getattr(model, "classes_", None) is not None:
        match = match_category(goal, list(model.classes_))
        if match is not None:
            column = list(model.classes_).index(match)

    def score(rows: list) -> list[tuple]:
        """(prediction, reached the target, probability of the target) for each row."""
        frame = pd.DataFrame(rows, columns=surrogate.feature_names)
        predictions = [_as_python(p) for p in np.asarray(predict_fn(frame)).ravel().tolist()]
        if len(predictions) != len(rows):
            raise ValueError(f"The model returned {len(predictions)} predictions for {len(rows)} rows.")
        probabilities = [None] * len(rows)
        if column is not None:
            probabilities = [float(p) for p in np.asarray(proba_fn(frame))[:, column]]
        reached = []
        for prediction in predictions:
            if classify:
                label = match_category(prediction, list(surrogate.classes_))
                if label is None:
                    raise ValueError(
                        f"The model returned {prediction!r}, which is not one of the surrogate's classes "
                        f"{[_as_python(c) for c in surrogate.classes_]}. model must return class labels."
                    )
                reached.append(bool(label == goal))
            elif point_target:
                reached.append(None)
            else:
                reached.append(bool(goal[0] <= float(prediction) <= goal[1]))
        return list(zip(predictions, reached, probabilities))

    if not samples:
        return surrogate, schema_warning, results
    before = score([_model_row(list(n), s, n) for n, s in zip(normalized, samples)])
    checks = [
        {
            "reached_target": False, "already_target": reached, "prediction_before": prediction,
            "prediction": None, "probability_before": probability, "probability": None, "attempts": 0,
        }
        for prediction, reached, probability in before
    ]

    pending = list(range(len(samples)))
    found = results
    for step, margin in enumerate(_MODEL_MARGINS):
        if step:
            found = surrogate.counterfactuals([stripped[i] for i in pending], target, margin)
        tried = [(i, item) for i, item in zip(pending, found) if item["counterfactual"] is not None]
        if not tried:
            break
        scores = score([_model_row(item["counterfactual"], samples[i], normalized[i]) for i, item in tried])
        pending = []
        for (i, item), (prediction, reached, probability) in zip(tried, scores):
            check = checks[i]
            check["attempts"] += 1
            better = probability is not None and check["probability"] is not None \
                and probability > check["probability"]
            # keep the smallest change unless this one reaches the target or gets closer to it
            if step == 0 or reached or better:
                results[i] = item
                check.update(reached_target=reached, prediction=prediction, probability=probability)
            # nothing to push for: already there, reached, or regression (margins do not apply)
            if classify and not reached and not check["already_target"]:
                pending.append(i)
        if not pending:
            break

    for sample, item, check in zip(samples, results, checks):
        item["counterfactual"] = _restore_arrays(item["counterfactual"], sample)
        item["model_check"] = check
        notes = [item["warning"].replace("The model already", "The surrogate already")] if item["warning"] else []
        if item["counterfactual"] is not None and check["reached_target"] is False:
            notes.append(f"Your model predicts {check['prediction']!r} for this counterfactual, not the target.")
            was, now = check["probability_before"], check["probability"]
            if now is not None:
                moved = "rose" if now > was else "fell" if now < was else "did not change"
                notes.append(f"Its probability of the target {moved} ({was:.3f} to {now:.3f}).")
        item["warning"] = " ".join(notes) or None
    return surrogate, schema_warning, results


# ── fidelity on the caller's own rows ─────────────────────────────────────────

_LOW_FIDELITY = 0.7   # the server's own threshold for its low_fidelity warning
_FEW_ROWS = 30


def _agreement(expected: list, predicted: list) -> dict[str, float]:
    """Weighted F1 and accuracy, as the server computes them at training."""
    y, p = pd.factorize(np.array(expected + predicted, dtype=object))[0].reshape(2, -1)
    f1 = 0.0
    for label in np.unique(y):
        hits = np.sum((y == label) & (p == label))
        f1 += np.sum(y == label) * 2 * hits / (np.sum(y == label) + np.sum(p == label))
    return {"f1": float(f1 / len(y)), "accuracy": float(np.mean(y == p))}


def _r2(expected: np.ndarray, predicted: np.ndarray) -> float | None:
    """R², or None where it is undefined: a single row, or a model that always answers the same."""
    if len(expected) < 2 or np.ptp(expected) == 0:
        return None
    total = np.sum((expected - expected.mean()) ** 2)
    return float(1 - np.sum((expected - predicted) ** 2) / total)


def _model_classes(predictions: list, classes: list) -> list[str]:
    """The model's answers as the surrogate's class names; unknown answers keep their own."""
    names: dict = {}
    for value in set(predictions):
        match = match_category(value, classes)
        names[value] = f"{value} (unknown to the surrogate)" if match is None else str(match)
    if not any(match_category(value, classes) is not None for value in names):
        raise ValueError(
            f"None of the model's answers ({sorted(map(str, names))[:5]}) is a class of this surrogate "
            f"({classes}). Is this the model it was trained on?"
        )
    return [names[value] for value in predictions]


def check_fidelity(
        data: str | Path | pd.DataFrame,
        model: Any,
        version: str | None = None,
        *,
        target_col: str | None = None,
    ) -> dict | None:
    """
    Measures how often a surrogate agrees with your model on your own rows.

    The metrics reported at training come from synthetic rows. This runs both models
    on real ones, on this machine; nothing about the rows is sent anywhere. It compares
    the surrogate with your model, not with true outcomes. Prefer rows that resemble
    those you will ask the surrogate about.

    Args:
        data (str | Path | DataFrame): your own rows (a CSV path or a DataFrame), in
            the columns your model takes.
        model: your model: an object with ``predict``, or a function. It receives a
            DataFrame with the columns of ``data`` and returns one prediction per row.
        version (str): name of the surrogate to check; omit for the latest.
        target_col (str): a label column in ``data`` to leave out of the features.
    Returns:
        Dict with ``metrics`` (on your rows), ``reported_metrics`` (at training),
        ``difference`` (the first minus the second), row counts and ``warnings``; or
        None if the surrogate could not be loaded. Rows the surrogate cannot score,
        such as those with missing values, are skipped and counted. Errors from
        ``model`` itself are raised.
    """
    predict_fn = _predict_fn(model)
    df = data if isinstance(data, pd.DataFrame) else pd.read_csv(data)
    if target_col is not None:
        df = df.drop(columns=[target_col])
    loaded = _load_surrogate(version)
    if loaded is None:
        return None
    surrogate, schema_warning = loaded
    missing = [name for name in surrogate.feature_names if name not in df.columns]
    if missing:
        raise ValueError(f"The data lacks columns this surrogate was trained with: {missing}")

    columns = [
        [None] * len(df) if feature.type == "array" else df[feature.name].tolist()
        for feature in surrogate.features
    ]
    rows, kept, reason = [], np.zeros(len(df), dtype=bool), None
    for i, row in enumerate(zip(*columns)):
        try:
            normalize_values(list(row), surrogate.features)
        except InputError as e:
            reason = reason or str(e)
            continue
        kept[i] = True
        rows.append(list(row))
    n_skipped = len(df) - len(rows)
    if not rows:
        raise ValueError(f"No row can be scored by the surrogate. {reason or 'The data is empty.'}")

    predictions = [_as_python(p) for p in np.asarray(predict_fn(df[kept].copy())).ravel().tolist()]
    if len(predictions) != len(rows):
        raise ValueError(f"The model returned {len(predictions)} predictions for {len(rows)} rows.")
    answers, _ = surrogate.predict_rows(rows)

    warnings = [schema_warning] if schema_warning else []
    if n_skipped:
        warnings.append(f"{n_skipped} of {len(df)} rows were skipped. The first: {reason.rstrip('.')}.")
    if len(rows) < _FEW_ROWS:
        warnings.append(f"Only {len(rows)} rows were scored, so these metrics are rough.")
    result = {"model_version": surrogate.model_version, "task": surrogate.task}
    if surrogate.task == "regression":
        expected = np.asarray(predictions, dtype=float)
        if not np.isfinite(expected).all():
            raise ValueError("The model returned missing or infinite predictions.")
        metrics = {"r2": _r2(expected, np.asarray(answers, dtype=float))}
        headline = metrics["r2"]
        if headline is None:
            warnings.append("R² is undefined: it needs at least two rows and a model whose answers vary.")
    else:
        expected = _model_classes(predictions, list(surrogate.classes_))
        metrics = _agreement(expected, [str(a) for a in answers])
        headline = metrics["f1"]
        counts = pd.Series(expected).value_counts()
        result["majority_share"] = float(counts.iloc[0] / len(expected))
        unknown = sorted(set(expected) - {str(c) for c in surrogate.classes_})
        if unknown:
            warnings.append(f"Counted as disagreement, your model answered: {', '.join(unknown)}.")
        if len(counts) == 1:
            warnings.append(f"Your model answered {counts.index[0]!r} for every row, so this says little.")
        elif metrics["accuracy"] <= result["majority_share"]:
            warnings.append(
                f"The surrogate agrees with your model on {metrics['accuracy']:.0%} of rows, no better than "
                f"always answering {counts.index[0]!r} ({result['majority_share']:.0%})."
            )
    if headline is not None and headline < _LOW_FIDELITY:
        warnings.append(
            f"Fidelity on your rows is low ({'R²' if surrogate.task == 'regression' else 'F1'}={headline:.2f}). "
            "Explanations and counterfactuals may not reflect your model."
        )
    for warning in warnings:
        logger.warning("Fidelity check: %s", warning)
    reported = surrogate.export.metrics
    result.update(
        metrics=metrics,
        reported_metrics=reported,
        difference={k: v - reported[k] for k, v in metrics.items() if v is not None and k in (reported or {})},
        n_rows=len(rows),
        n_skipped=n_skipped,
        warnings=warnings,
    )
    return result


def predict(sample: list, version: str | None = None) -> Any:
    """
    Calls a surrogate model to make a single prediction.
    
    Args:
        sample (list): a single sample
        version (str): name of the surrogate model to use.
    Returns:
        JSON object denoting result of the surrogate prediction, or None if an error occurred.
    """
    def call(model, schema_warning):
        predictions, probabilities = model.predict_rows([_strip_arrays(sample)])
        return {
            'prediction': predictions[0],
            'model_version': model.model_version,
            'probabilities': None if probabilities is None else probabilities[0],
            'schema_warning': schema_warning,
            'usage': None,
        }

    return _run_locally("Surrogate prediction", version, call)


def find_counterfactual(sample, target, n_neighbors: int = 10000, perturbation_scale: float = 0.1, version: str | None = None, as_df: bool = True, *, model: Any = None) -> Any:
    """
    Attempts to find a counterfactual sample: a sample that is near to a given sample in featurespace, but with a specified prediction. Counterfactuals are
    not guaranteed i.e., it's possible to not be able to find a nearby sample with the desired label / target value.

    Args:
        sample (list): point around which neighbors will be found.
        target (Any): the desired prediction outcome, can be a string or number for classification or a target predicted value for regression.
        n_neighbors, perturbation_scale: ignored. Counterfactuals are solved directly from
            the model rather than searched for; accepted so that existing calls keep working.
        version (str): name of the surrogate model to run, defaults to "default."
        as_df (bool): if True, return the counterfactual as a dataframe. If False, returns JSON object.
        model: optional. Your own model: an object with ``predict``, or a function, taking a
            DataFrame of all the schema's features and returning class labels (or values, for
            regression). It runs here. While it disagrees with the surrogate, the counterfactual
            is pushed further, up to three more times; reaching the target is still not guaranteed.
            The outcome is in ``model_check`` (JSON) or ``df.attrs["model_check"]``. If the object
            also has ``predict_proba`` and ``classes_``, it includes the target's probability
            before and after. Regression counterfactuals are checked but not pushed.
    Returns:
        JSON counterfactual if as_df=False, pandas DataFrame if as_df=True, None if an error occurred.
    """
    def build(surrogate, schema_warning, found):
        return {
            'counterfactual': found['counterfactual'],
            'feature_names': surrogate.feature_names,
            'feature_types': [f.type for f in surrogate.features],
            'outlier_score': found['outlier_score'],
            'task': surrogate.task,
            'target_label': target,
            'warning': found['warning'],
            'schema_warning': schema_warning,
            'usage': None,
            **({'model_check': found['model_check']} if 'model_check' in found else {}),
        }

    def call(surrogate, schema_warning):
        found = surrogate.counterfactuals([_strip_arrays(sample)], target)[0]
        # array slots are null; the counterfactual holds them fixed at the sample's value
        found['counterfactual'] = _restore_arrays(found['counterfactual'], sample)
        return build(surrogate, schema_warning, found)

    if model is None:
        response = _run_locally("Counterfactual", version, call)
    else:
        checked = _checked_counterfactuals([sample], target, version, model)
        response = None if checked is None else build(checked[0], checked[1], checked[2][0])
    if response is None or not as_df:
        return response
    if response['counterfactual'] is None:
        logger.warning("No counterfactual found: %s", response.get('warning'))
        return None
    if response.get('warning'):
        logger.warning("Counterfactual warning: %s", response['warning'])
    frame = _frame_from_row(response['counterfactual'], response['feature_names'], response['feature_types'])
    if 'model_check' in response:
        frame.attrs['model_check'] = response['model_check']
    return frame


def interpret_counterfactual(
    sample: dict,
    counterfactual: dict,
    prediction_changed: bool,
    exclude_from_diff: list[str] | None = None
) -> str:
    """
    Simple string interpretation of a counterfactual result. No API calls are required.

    Args:
        sample (dict): the original prediction i.e. the sample from which counterfactuals were drawn.
        counterfactual (dict): the counterfactual returned by ProxyML.
        prediction_changed (bool): True if the prediction changed, False if it did not (or didn't change as much as desired).
        exclude_from_diff (list): list of keys that should not be considered in interpreting the counterfactual.
    Returns:
        String summarizing the differences (if any) observed between sample and counterfactual.
    """
    if not exclude_from_diff:
        exclude_from_diff = list()
    diffs = {
        k: (sample[k], counterfactual[k])
        for k in sample
        if sample[k] != counterfactual[k]
        and k not in exclude_from_diff
    }

    if not diffs:
        return "No meaningful differences found between sample and counterfactual."

    changes = ", ".join(
        f"{feature} from {original} to {cf_value}"
        for feature, (original, cf_value) in diffs.items()
    )

    if prediction_changed:
        return (
            f"Changing {changes} may result in a different prediction. "
            f"Note: this is based on a surrogate model and should be treated as approximate."
        )
    else:
        return (
            f"A counterfactual was found suggesting {changes}, however "
            f"the original model's prediction did not change. "
            f"This may indicate the surrogate model does not fully capture "
            f"the original model's decision boundary in this region."
        )


def predict_batch(samples: list[list], version: str | None = None) -> Any:
    """
    Calls a surrogate model to make batch predictions.
    
    Args:
        sample (list): a list of samples
        version (str): name of the surrogate model to use.
    Returns:
        JSON object denoting result of the surrogate prediction, or None if an error occurred.
    """
    def call(model, schema_warning):
        predictions, probabilities = model.predict_rows(_strip_rows(samples))
        return {
            'predictions': predictions,
            'model_version': model.model_version,
            'probabilities': probabilities,
            'schema_warning': schema_warning,
            'usage': None,
        }

    return _run_locally("Batch prediction", version, call)


def find_counterfactuals(
    samples: list[list],
    target,
    n_neighbors: int = 10000,
    perturbation_scale: float = 0.1,
    version: str | None = None,
    as_dfs: bool = True,
    *,
    model: Any = None,
) -> Any:
    """
    Attempts to find counterfactual samples: samples that are near a given sample in featurespace, but with a specified prediction. Counterfactuals are
    not guaranteed i.e., it's possible to not be able to find a nearby sample with the desired label / target value.

    Args:
        samples (list): list of points around which neighbors will be found.
        target (Any): the desired prediction outcome, can be a string or number for classification or a target predicted value for regression.
        n_neighbors, perturbation_scale: ignored. Counterfactuals are solved directly from
            the model rather than searched for; accepted so that existing calls keep working.
        version (str): name of the surrogate model to run, defaults to "default."
        as_dfs (bool): if True, return dataframes. If False, returns JSON object.
        model: optional. Your own model: an object with ``predict``, or a function, taking a
            DataFrame of all the schema's features and returning class labels (or values, for
            regression). It runs here. While it disagrees with the surrogate, the counterfactual
            is pushed further, up to three more times; reaching the target is still not guaranteed.
            The outcome is in ``model_check`` (JSON) or ``df.attrs["model_check"]``. If the object
            also has ``predict_proba`` and ``classes_``, it includes the target's probability
            before and after. Regression counterfactuals are checked but not pushed.
    Returns:
        JSON counterfactuals if as_df=False, pandas DataFrame if as_df=True, None if an error occurred.
    """
    def build(surrogate, schema_warning, results):
        return {
            'results': results,
            'feature_names': surrogate.feature_names,
            'feature_types': [f.type for f in surrogate.features],
            'task': surrogate.task,
            'target_label': target,
            'model_version': surrogate.model_version,
            'schema_warning': schema_warning,
            'usage': None,
        }

    def call(surrogate, schema_warning):
        results = surrogate.counterfactuals(_strip_rows(samples), target)
        for item, original in zip(results, samples):
            item['counterfactual'] = _restore_arrays(item['counterfactual'], original)
        return build(surrogate, schema_warning, results)

    if model is None:
        data = _run_locally("Batch counterfactual", version, call)
    else:
        checked = _checked_counterfactuals(samples, target, version, model)
        data = None if checked is None else build(*checked)
    if data is None or not as_dfs:
        return data
    results = []
    for item in data['results']:
        if item['counterfactual'] is None:
            if item.get('warning'):
                logger.warning("No counterfactual found: %s", item['warning'])
            results.append(None)
            continue
        if item.get('warning'):
            logger.warning("Counterfactual warning: %s", item['warning'])
        frame = _frame_from_row(item['counterfactual'], data['feature_names'], data['feature_types'])
        if 'model_check' in item:
            frame.attrs['model_check'] = item['model_check']
        results.append(frame)
    return results


def get_model_summary(version: str | None = None) -> Any:
    """
    Retrieves a summary of a given surrogate.

    Args:
        version (str): name of the surrogate model to retrieve.
    Returns:
        JSON object summarizing the surrogate, or None if an error occurred.
    """
    params = {'version': version} if version is not None else {}
    r = get(endpoint='/explain/summary', params=params)
    if r.status_code == 200:
        return r.json()
    logger.error(
        "Model summary failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def get_model_schema(version: str) -> FeatureSchema | None:
    """
    Retrieves the schema associated with a particular surrogate.

    Args:
        version (str): name of the surrogate model.
    Returns:
        The model's FeatureSchema, or None if an error occurred.
    """
    r = get(endpoint=f'/surrogate/models/{version}/schema', params=dict())
    if r.status_code == 200:
        payload = r.json()
        if payload.get('schema_warning'):
            logger.warning(payload['schema_warning'])
        return FeatureSchema.from_dict(payload)
    logger.error(
        "Schema retrieval failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def diff_models(version_a: str, version_b: str) -> Any:
    """
    Returns a summary of the differences between two surrogates.  The surrogates must have the same model task (i.e. a classification model can't be compared with a regression model), and they must
    have at least one feature in common.

    Args:
        version_a (str): name of one surrogate
        version_b (str): name of the other surrogate
    Returns:
        JSON object summarizing the difference between version_a and version_b, or None if an error occurred.
    """
    r = get(endpoint='/explain/diff', params={'version_a': version_a, 'version_b': version_b})
    if r.status_code == 200:
        return r.json()
    logger.error(
        "Model diff failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def get_feature_importances(version: str | None = None) -> Any:
    """
    Convenience function to directly retrieve feature importances from a surrogate model.

    Args:
        version (str): ID of the surrogate
    Returns:
        JSON object of feature importances, or None if an error occurred.
    """
    params = {'version': version} if version is not None else {}
    r = get(endpoint='/explain/importance', params=params)
    if r.status_code == 200:
        return r.json()
    logger.error(
        "Feature importances failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def health_check() -> dict | None:
    """Check API connectivity and version. Does not require authentication and does not count against usage quota.

    Returns:
        Dict with ``status``, ``model_loaded``, and ``version``, or None on failure.
    """
    try:
        r = requests.get(url=f'{_base_url()}/health', timeout=_TIMEOUT)
    except requests.exceptions.RequestException as exc:
        logger.error("Network error calling /health: %s", exc)
        return None
    if r.status_code == 200:
        return r.json()
    logger.error("Health check failed with status %s: %s", r.status_code, r.text)
    return None


def get_usage() -> dict | None:
    """Return current tier, usage counts, and quota for the authenticated user."""
    r = get(endpoint='/account/usage', params={})
    if r.status_code == 200:
        return r.json()
    logger.error(
        "Get usage failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def rotate_key() -> str | None:
    """Rotate the API key, revoking all old keys. Returns the new key string or None on failure."""
    r = post(endpoint='/account/keys/rotate', payload={})
    if r.status_code == 201:
        return r.json()['api_key']
    logger.error(
        "Key rotation failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def list_models(limit: int = 50, offset: int = 0) -> dict | None:
    """Return a page of trained surrogate models, newest first.

    Args:
        limit (int): maximum number of models to return (1–200, default 50).
        offset (int): number of models to skip for pagination (default 0).
    Returns:
        Dict with ``models`` (list of metadata dicts) and ``total`` (int,
        total number of surrogates regardless of pagination), or None on failure.
    """
    r = get(endpoint='/surrogate/models', params={'limit': limit, 'offset': offset})
    if r.status_code == 200:
        return r.json()
    logger.error(
        "List models failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def explain_local_batch(instances: list[list], version: str | None = None) -> dict | None:
    """Per-feature contribution breakdown for multiple instances in one call.

    Args:
        instances (list[list]): list of feature vectors, each in schema order.
        version (str): surrogate version UUID. None uses the latest version.
    Returns:
        Dict with ``results`` (one contribution entry per instance), ``model_version``,
        ``task``, ``schema_warning`` and ``direction`` (what the sign of a contribution
        means, naming the classes), or None on failure.
    """
    def call(model, schema_warning):
        return {
            'results': model.explain_rows(_strip_rows(instances)),
            'model_version': model.model_version,
            'task': model.task,
            'schema_warning': schema_warning,
            'usage': None,
            'note': CONTRIBUTION_NOTE,
            'direction': model.contribution_direction,
        }

    return _run_locally("Batch local explanation", version, call)


def explain_local(instance: list, version: str | None = None) -> dict | None:
    """Per-feature contribution breakdown for a single instance.

    Returns a dict with ``prediction``, ``feature_contributions`` (sorted by
    abs_contribution descending), ``intercept``, optional ``probabilities``
    (classification), and optional ``per_class_contributions`` (multiclass).
    ``direction`` says what the sign of a contribution means: in a two-class model it
    points at a fixed class, whichever one is predicted.
    """
    def call(model, schema_warning):
        return {
            **model.explain_rows([_strip_arrays(instance)])[0],
            'model_version': model.model_version,
            'task': model.task,
            'schema_warning': schema_warning,
            'usage': None,
            'note': CONTRIBUTION_NOTE,
            'direction': model.contribution_direction,
        }

    return _run_locally("Local explanation", version, call)


def update_model(version: str, name: str | None = ..., comments: str | None = ...) -> dict | None:
    """Update the name and/or comments of a surrogate without retraining.

    Pass a string to set the field, or ``None`` to clear it. Omit a parameter
    entirely to leave that field unchanged.

    Args:
        version (str): UUID of the surrogate to update.
        name (str | None): new name, None to clear, or omit to leave unchanged.
        comments (str | None): new comments, None to clear, or omit to leave unchanged.
    Returns:
        Updated model metadata dict, or None on failure.
    """
    payload: dict = {}
    if name is not ...:
        payload["name"] = name
    if comments is not ...:
        payload["comments"] = comments
    if not payload:
        raise ValueError("Provide at least one of: name, comments")
    r = patch(endpoint=f'/surrogate/models/{version}', payload=payload)
    if r.status_code == 200:
        return r.json()
    logger.error(
        "Update model failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def delete_model(model_id: str) -> bool:
    """Delete a surrogate model by its UUID. Returns True on success, False if not found."""
    r = delete(endpoint=f'/surrogate/models/{model_id}')
    if r.status_code == 204:
        return True
    if r.status_code == 404:
        logger.warning("Surrogate model %s not found", model_id)
        return False
    logger.error(
        "Delete model failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return False


def upload_challenger(payload: dict, *, ci_token: str | None = None) -> dict | None:
    """
    Uploads a challenger comparison from a headless environment, e.g. a CI job.

    Authenticated with a project-scoped CI token rather than PROXYML_API_KEY
    — mint one from the ProxyML dashboard for the specific project this
    challenger belongs to, since (unlike the account-wide API key) it only
    ever authorizes writes to that one project. Set PROXYML_CI_TOKEN or pass
    ci_token= explicitly.

    Args:
        payload (dict): output of proxyml.local.to_challenger_upload().
        ci_token (str): overrides PROXYML_CI_TOKEN if provided.

    Returns:
        JSON object with the new challenger_version, or None if an error occurred.
    """
    r = post(endpoint='/ci/challenger', payload=payload, headers=_ci_headers(ci_token))
    if r.status_code == 202:
        return r.json()
    logger.error(
        "Challenger upload failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def get_challenger_summary(*, ci_token: str | None = None) -> dict | None:
    """
    Fetches a CI-ready summary of the latest challenger comparison for the
    project authorized by the given CI token: which model won, the primary
    metric and its delta, and a ready-to-post markdown snippet.

    Set PROXYML_CI_TOKEN or pass ci_token= explicitly.

    Returns:
        JSON object, or None if an error occurred (e.g. no challenger has
        been uploaded to this project yet).
    """
    r = get(endpoint='/ci/challenger/summary', headers=_ci_headers(ci_token))
    if r.status_code == 200:
        return r.json()
    logger.error(
        "Fetching challenger summary failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def _fetch_baseline_schema(model_id: str) -> FeatureSchema | None:
    """The schema a model was trained with, or None (quietly) if it cannot be fetched."""
    try:
        r = get(endpoint=f'/surrogate/models/{model_id}/schema', params=dict())
        if r.status_code == 200:
            return FeatureSchema.from_dict(r.json())
        logger.debug("Could not fetch the model's schema (status %s); inferring types from dtypes", r.status_code)
    except Exception as e:  # a failed lookup must never fail the drift check itself
        logger.debug("Could not fetch the model's schema (%s); inferring types from dtypes", e)
    return None


def check_data_drift(
    model_id: str,
    df: pd.DataFrame | None = None,
    *,
    schema: FeatureSchema | None = None,
    label: str | None = None,
    thresholds: dict | None = None,
    baseline_n_samples: int | None = None,
    align_to_model: bool = True,
    allow_high_cardinality: list[str] | None = None,
) -> dict | None:
    """
    Compares a batch of recent data against the data a model was trained on and
    returns a drift verdict.

    Only summary statistics leave your machine (means, standard deviations,
    category names with their frequencies, count rates) -- never rows. Each feature's marginal
    distribution is compared with the model's stored schema; correlations
    between features are not checked. The verdict is also stored (the last
    100 per model are kept) -- see list_drift_checks().

    Args:
        model_id (str): the surrogate whose training schema is the baseline.
        df (DataFrame): recent data, with the same columns as the training data.
            Each column is summarized as the type the model's schema gives it
            (ordinal, count, ...) when its values fit that type -- see
            get_schema_like() -- so hand-tuned types do not raise false
            ``type_changed`` findings. Values that do not fit are summarized as
            what they look like, so a real type change is still reported.
        schema (FeatureSchema): pre-built summary of ``df`` that replaces the
            automatic one. ``df`` is still required, for its row count.
        label (str): free-text tag stored with the check, e.g. a date or commit.
        thresholds (dict): overrides of the drift policy, any of mean_shift,
            std_ratio, category_tvd, count_rel_change, new_category_mass,
            noise_sigmas, min_samples. Omitted values use the server defaults.
        baseline_n_samples (int): rows the training schema was computed from.
            Widens the sampling-noise allowance. Defaults to the count recorded
            when the schema was uploaded (train_auto_surrogate and
            put_schema(..., n_samples=) record it); pass it explicitly for
            models whose schema was uploaded without one, especially small ones.
        align_to_model (bool): fetch the model's schema first and follow its
            column types (default). Set False to infer types from dtypes with
            get_schema(), or if you do not want the extra request. If the
            schema cannot be fetched the check proceeds with inferred types.
        allow_high_cardinality (list): text columns whose values may be uploaded
            even though there are many of them (see get_schema()).

    Returns:
        dict with ``status`` ("pass", "drift" or "insufficient_sample"),
        ``passed``, ``summary`` counts and per-feature ``features`` findings,
        or None if the request failed. Drift is a normal response, not an
        error: check ``result["passed"]``.
    """
    if df is None:
        raise ValueError("df is required (its row count is the sample size, even if schema= is given)")
    if len(df) == 0:
        raise ValueError("df has no rows")
    aligned = False
    if schema is not None:
        summary = schema
    else:
        baseline = _fetch_baseline_schema(model_id) if align_to_model else None
        aligned = baseline is not None
        summary = (
            get_schema_like(df, baseline, allow_high_cardinality)
            if aligned else get_schema(df, allow_high_cardinality=allow_high_cardinality)
        )
    payload: dict = {"n_samples": int(len(df)), "features": summary.to_dict()["features"]}
    if label is not None:
        payload["label"] = label
    if thresholds:
        payload["thresholds"] = thresholds
    if baseline_n_samples is not None:
        payload["baseline_n_samples"] = baseline_n_samples
    r = post(endpoint=f'/surrogate/{model_id}/data-drift', payload=payload)
    if r.status_code == 200:
        result = r.json()
        if result.get("summary", {}).get("type_changed"):
            if aligned:
                logger.warning(
                    "Some features changed type versus the model's schema: their values no "
                    "longer fit the type the model was trained with (see the type_changed findings)."
                )
            else:
                logger.warning(
                    "Some features changed type versus the model's schema. If the schema uses "
                    "hand-tuned types (e.g. ordinal), leave align_to_model=True or build the "
                    "summary yourself and pass schema=."
                )
        return result
    logger.error(
        "Data drift check failed with status %s: %s",
        r.status_code,
        r.text,
    )
    return None


def list_drift_checks(model_id: str, limit: int = 20) -> dict | None:
    """
    Lists a model's recent data drift verdicts, newest first (the last 100 are kept).

    Returns:
        dict with ``snapshots`` (id, created_at, label, status, passed, n_samples,
        summary), or None if an error occurred.
    """
    r = get(endpoint=f'/surrogate/{model_id}/data-drift', params={'limit': limit})
    if r.status_code == 200:
        return r.json()
    logger.error("Listing drift checks failed with status %s: %s", r.status_code, r.text)
    return None


def get_drift_check(model_id: str, snapshot_id: str) -> dict | None:
    """
    Fetches one stored drift verdict, including its per-feature findings.

    Returns:
        The same dict check_data_drift() returned, or None if an error occurred.
    """
    r = get(endpoint=f'/surrogate/{model_id}/data-drift/{snapshot_id}')
    if r.status_code == 200:
        return r.json()
    logger.error("Fetching drift check failed with status %s: %s", r.status_code, r.text)
    return None


def delete_drift_check(model_id: str, snapshot_id: str) -> bool:
    """
    Deletes one stored data drift verdict, e.g. a test run you don't want in the
    history. Needs alposit 0.5.2+.

    Returns:
        True on success, False if the check wasn't found or the request failed.
    """
    r = delete(endpoint=f'/surrogate/{model_id}/data-drift/{snapshot_id}')
    if r.status_code == 204:
        return True
    if r.status_code == 404:
        logger.warning("Drift check %s not found for model %s", snapshot_id, model_id)
        return False
    logger.error("Deleting drift check failed with status %s: %s", r.status_code, r.text)
    return False
