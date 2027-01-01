# Quick Start

## Prerequisites

Install the package and set your API key:

```bash
pip install proxyml
export PROXYML_API_KEY="your-api-key"
```

## Step 1 — Define a Schema

A schema tells ProxyML how to treat each feature: its type, range, and whether it can be changed during counterfactual search.

```python
import pandas as pd
from proxyml import get_schema, put_schema

df = pd.read_csv("data.csv")

# Schemas are named — synthesis and training reference them by this name
SCHEMA_NAME = "my_schema"

# Mark features that should not be changed in counterfactuals
schema = get_schema(df, immutable_cols=["age", "gender"])

# Review and adjust before uploading — get_schema() returns a FeatureSchema;
# schema.features is a list of typed Feature objects (ContinuousFeature,
# CategoricalFeature, CountFeature, ...). Integers become
# CountFeature, CategoricalOrdinalFeature (ratings, 0/1 flags) or ContinuousFeature (years,
# scores, amounts) depending on their range and spread.
print(schema)

# Upload to ProxyML
put_schema(schema, name=SCHEMA_NAME)
```

The schema is auto-generated from column dtypes:

| dtype | Feature type | Notes |
|---|---|---|
| `float` | `ContinuousFeature` | mean, std, min, max |
| `int`, looks like a count | `CountFeature` | Poisson lambda, max |
| `int`, 0/1 flag or short run like 1–5 | `CategoricalOrdinalFeature` | value frequencies |
| `int`, otherwise | `ContinuousFeature` | mean, std, min, max |
| `bool` | `CategoricalFeature` | true/false frequencies |
| `object` | `CategoricalFeature` | category frequencies |

Construct a `CategoricalOrdinalFeature`/`NumericOrdinalFeature` manually for other ordered categories.

## Step 2 — Synthesize Training Data

Generate synthetic data that respects your schema's distributions:

```python
from proxyml import synthesize_data

# Sample from the learned distribution
synth_df = synthesize_data(num_points=1000, schema_name=SCHEMA_NAME)

# Or generate neighbors around a specific instance
instance = df.iloc[0].tolist()
local_df = synthesize_data(num_points=200, sample=instance, schema_name=SCHEMA_NAME)
```

## Step 3 — Train a Surrogate Model

Score the synthetic data with your black-box model, then train a surrogate:

> **Warning:** `train_surrogate` uploads `samples` and `predictions` to the ProxyML server as you pass them. Nothing checks that they are synthetic. To keep your real rows on your machine, train on rows from `synthesize_data`.

```python
from proxyml import train_surrogate

predictions = my_model.predict(synth_df.values.tolist())

result = train_surrogate(
    samples=synth_df.values.tolist(),
    predictions=predictions,
    feature_names=list(synth_df.columns),
    task="auto",       # "auto", "classification", or "regression"
    test_size=0.2,
    schema_name=SCHEMA_NAME,
)
print(result)  # version UUID, metrics, etc.
version = result["version"]
```

The metrics in `result` come from synthetic rows. To see how well the surrogate agrees with your model on your own rows, run both on your machine:

```python
from proxyml import check_fidelity

# the model receives a DataFrame with the columns of df
check = check_fidelity(df, lambda frame: my_model.predict(frame.values.tolist()), version=version)
print(check["metrics"], check["reported_metrics"])
```

If the first is much lower, review the schema's types and ranges, or train on more synthetic rows, before relying on explanations or counterfactuals.

## Step 4 — Find a Counterfactual

Given a sample and a desired outcome, find the minimal feature changes needed:

```python
from proxyml import find_counterfactual, interpret_counterfactual

sample = df.iloc[0].tolist()
target_label = 1  # the outcome you want

cf_df = find_counterfactual(
    sample=sample,
    target=target_label,
    version=None,  # None = latest surrogate version
    model=my_model,  # optional: push further if your model disagrees
)

if cf_df is not None:
    original = df.iloc[0].to_dict()
    cf_dict = cf_df.iloc[0].to_dict()

    original_pred = my_model.predict([sample])[0]
    cf_pred = my_model.predict([cf_df.values.tolist()[0]])[0]

    explanation = interpret_counterfactual(
        sample=original,
        counterfactual=cf_dict,
        prediction_changed=(original_pred != cf_pred),
        exclude_from_diff=["id", "timestamp"],
    )
    print(explanation)
```

Pass your model as `model=` and ProxyML checks each counterfactual against it, on your machine. While your model disagrees with the surrogate, the counterfactual is pushed further, up to three more times. That usually means somewhat bigger changes, and reaching the target is still not guaranteed. `cf_df.attrs["model_check"]` says what happened.

## Step 5 — Query the Surrogate Directly

```python
from proxyml import predict

result = predict(sample=sample, version=None)
print(result)  # {"prediction": 1, "model_version": "surrogate-<uuid>-classification"}
```

---

## Batch Operations

For large workloads, use batch endpoints to make a single API call instead of one per instance.

### Batch Predictions

```python
from proxyml import predict_batch

samples = df.values.tolist()  # multiple rows
result = predict_batch(samples=samples)
print(result["predictions"])    # one prediction per row
```

### Batch Counterfactuals

```python
from proxyml import find_counterfactuals

samples = df.iloc[:10].values.tolist()
results = find_counterfactuals(samples=samples, target=1)

# results is a list — one DataFrame (or None) per input instance
for i, cf in enumerate(results):
    if cf is not None:
        print(f"Instance {i}: {cf.iloc[0].to_dict()}")
    else:
        print(f"Instance {i}: no counterfactual found")
```

### Batch Local Explanations

```python
from proxyml import explain_local_batch

instances = df.iloc[:10].values.tolist()
result = explain_local_batch(instances=instances)

print(result["direction"])  # what + and - mean for this model
for item in result["results"]:
    top = item["feature_contributions"][0]
    print(f"prediction={item['prediction']}  top feature={top['feature']} ({top['contribution']:+.3f})")
```

---

## Model Management & Inspection

### Inspect a Model

`get_model_summary` returns feature importances, fidelity metrics, and metadata in one call:

```python
from proxyml import get_model_summary

summary = get_model_summary()          # latest version
print(summary["metrics"])              # e.g. {"r2": 0.92}
print(summary["feature_importances"]) # ranked by impact
```

### Compare Two Versions

After retraining on updated data, use `diff_models` to see what changed:

```python
from proxyml import diff_models

diff = diff_models(version_a="<old-uuid>", version_b="<new-uuid>")

print(diff["metric_diff"])  # {"r2": {"a": 0.87, "b": 0.92, "delta": 0.05}}

for entry in diff["coefficient_diff"]:
    print(f"{entry['feature']}: {entry['a']:.3f} → {entry['b']:.3f} (Δ {entry['delta']:+.3f})")

print("Added features:", diff["features_added"])
print("Removed features:", diff["features_removed"])
```

### List and Delete Models

```python
from proxyml import list_models, delete_model, update_model

result = list_models()             # returns {"models": [...], "total": N}
print(f"{result['total']} total models")
for m in result["models"]:
    print(m["version"], m["task"], m["metrics"], m["trained_at"])

# Paginate through all models
all_models, offset = [], 0
while True:
    page = list_models(limit=50, offset=offset)
    all_models.extend(page["models"])
    if len(all_models) >= page["total"]:
        break
    offset += 50

# Update a model's label without retraining
update_model("<uuid>", name="prod-v3", comments="retrained on May data")

# Delete a specific version
delete_model("<uuid>")
```

---

## Local Training

Everything above trains server-side. `proxyml.local` (requires `pip install 'proxyml[local]'`) trains a **challenger** model in-process instead — no round-trip to the API. `target` can be a black box's predictions (training a surrogate/explainer, same as above) or real ground-truth labels (training a genuine challenger to compare against a champion model on real outcomes).

```python
from proxyml.local import train_auto_challenger

# data.csv already contains the feature columns plus a "approved" target column
result = train_auto_challenger("data.csv", "approved", task="classification")
print(result.metrics)  # {"f1": 0.91, "accuracy": 0.90}
```

Rows with a missing `"approved"` value are dropped automatically before training — `result.n_samples_dropped_unlabeled` and `result.population_note` record how many, so that scope limitation is never silent.

To compare against a champion model and produce an upload-ready payload for the dashboard, pass `champion_predictions` (one prediction per row of `data.csv`, same order — the champion is always scored against the exact same rows the challenger was, dropped rows and all):

```python
from proxyml.local import to_challenger_upload

result = train_auto_challenger(
    "data.csv", "approved", task="classification", champion_predictions=champion_preds,
)
payload = to_challenger_upload(result)  # n_samples/champion_metrics auto-derived
```

`result.export` is a `SurrogateExport` — structurally identical to what `export_surrogate()` returns for a server-trained surrogate, so you can score it locally with zero sklearn:

```python
from proxyml_core.export import predict_from_export

prediction = predict_from_export(result.export, sample={"age": 42, "income": 55000})
```

If you already have a `FeatureSchema` and want more control over the feature/target split, use `train_challenger(df, target, schema)` directly instead of `train_auto_challenger`. Both default to `Complexity.MODERATE` — which matches the server's own default surrogate — but accept `complexity=Complexity.SIMPLE` or `Complexity.FLEXIBLE` for stronger or weaker regularization.

To run this in CI and post the result as a PR comment instead of uploading through the dashboard, see [Continuous Integration](api.md#continuous-integration-proxymlci) in the API reference.

---

## Next Steps

- See [`api.md`](api.md) for complete parameter documentation.
- See [`../examples/`](../examples/) for runnable scripts.
