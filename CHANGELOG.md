# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.21.0] - 2027-01-01

### Added
- `check_fidelity` counts rows holding a category the surrogate was not trained with (`unseen_categories`) and warns.

## [0.20.1] - 2027-01-01

### Changed
- `check_fidelity` uses the comparison now in `proxyml-core` (0.8.0 or later). Its results are the same.

## [0.20.0] - 2027-01-01

### Added
- `explain_local` and `explain_local_batch` return `direction`, which says what the sign of a contribution means and
  names the classes. In a two-class model a positive one points at the same class whichever is predicted.
  `get_feature_importances`, `get_model_summary` and `diff_models` pass on the server's.

## [0.19.1] - 2026-12-31

### Fixed
- `get_schema` refuses columns without any values and columns with infinite values, naming all of them. They used to
  fail later, at upload, with an unrelated message. `get_schema_like` leaves out every empty column, as documented, and
  refuses infinite values.

## [0.19.0] - 2026-12-31

### Added
- `check_fidelity(data, model)` measures how well a surrogate agrees with your model on your own rows, next to the
  metrics reported at training, which come from synthetic rows. It runs on your machine and does not use your quota.

## [0.18.0] - 2026-12-31

### Changed
- Requires proxyml-core 0.6.0.

### Fixed
- `get_schema` no longer treats every small integer column as a count. Ratings and 0/1 flags become ordinal with their
  real frequencies; years and scores become continuous. As counts they were synthesized with the wrong spread and range,
  and counterfactuals favoured them because large moves looked small. Regenerate the schema and retrain to benefit.
- Predictions, explanations and counterfactuals refuse NaN, infinite values and negative counts (logged, returns
  `None`) instead of answering with the first class.

## [0.17.0] - 2026-12-28

### Added
- `find_counterfactual` and `find_counterfactuals` take an optional `model=`. Your model checks each counterfactual on
  your machine, and while it disagrees with the surrogate the counterfactual is pushed further. The outcome is reported
  as `model_check` (in `df.attrs` for DataFrames). Without `model`, results are unchanged.

## [0.16.0] - 2026-12-28

### Changed (breaking)
- `train_auto_surrogate(data, model, ...)` takes your model instead of a label column, and trains on synthetic rows
  labelled on your machine, so your rows are no longer uploaded.
- `predict`, `predict_batch`, `explain_local`, `explain_local_batch`, `find_counterfactual(s)` and
  `synthesize_data(sample=...)` run locally from the downloaded model or schema. The rows you pass are not sent.
  Numeric-looking class labels are returned as numbers.
- Counterfactuals are solved directly from the model instead of searched for by sampling: repeatable, much faster,
  and aimed past the boundary. `n_neighbors` and `perturbation_scale` are ignored.
- `synthesize_data(sample=...)` returns variations of the sample only; schema-wide samples are no longer mixed in.
- A regression point target returns no counterfactual if it cannot be matched within 1% of the change asked for.
- `outlier_score` is now the share of features with unusual values, so it differs from the API's.
- Text columns with many distinct values are refused by `get_schema` unless named in `allow_high_cardinality`.

### Fixed
- `get_schema` typed every integer column as a count, which is synthesized far too narrow for amounts, durations and the like. Integers spread much wider than a count, or negative, are now continuous. Regenerate the schema and retrain affected models.
- Uploading a schema with boolean or categorical-number columns crashed. Requires `proxyml-core>=0.4.2`.
- Date columns now raise a clear `ValueError`.
- `post_challenger_comment` looks through all pages of PR comments.

## [0.15.2] - 2026-12-28

### Fixed
- Local challenger training no longer raises `FutureWarning`s on scikit-learn 1.10. Requires `proxyml-core>=0.4.1`, so the `local` extra now needs Python 3.11+ (the base install is unaffected).

## [0.15.1] - 2026-12-28

### Fixed
- `find_counterfactual` and `find_counterfactuals` now log the server's warning when a counterfactual is returned (for example, after the search was widened). With the default DataFrame output it was silently dropped.

## [0.15.0] - 2026-11-30

### Added
- `synthesize_data(sample=..., perturbation_scale=...)`: widen (or narrow) the local perturbations around the sample. Previously fixed at the server default (0.1), which can give a surrogate a single-class neighbourhood when the model is confident near the sample.

## [0.14.1] - 2026-11-30

### Changed
- `train_challenger` / `train_auto_challenger` now warn when the schema has array features (they are left out of the challenger) and raise `ValueError` if there is nothing else to train on, instead of dropping them silently.

### Added
- `examples/array_features_smoke_test.py`: end-to-end check of array features against a live server (19 checks, about 15 API calls, cleans up after itself).

## [0.14.0] - 2026-11-27

### Added
- Array features (v1): a DataFrame column of equal-length numeric vectors
  (embeddings etc.) becomes an immutable `ArrayFeature` in `get_schema()` /
  `get_schema_like()`: only a summary (width, centroid, rms radius) is stored.
  Array values are **never sent**: every function that sends instances or
  samples (`train_surrogate`, `train_auto_surrogate`, `predict*`,
  `explain_local*`, `find_counterfactual*`, `synthesize_data(sample=)`) replaces
  list/tuple/ndarray values with `None`, and `find_counterfactual*` /
  `synthesize_data(sample=)` put your local array back into the results. A
  global `synthesize_data()` returns `None` array columns unless you pass the new
  `array_source=` DataFrame (your own rows, used locally to fill them).
  `check_data_drift` sends the summary only. Fewer than 50 rows is refused (the
  centroid of a few vectors leaks them), and ragged, non-numeric or NaN vectors
  raise `ValueError`. See `docs/array-features.md`. Needs `proxyml-core` and a
  server with array-feature support; older clients fail when they fetch such a
  schema.

## [0.13.0] - 2026-11-26

### Added
- `get_schema_like(df, baseline)`: summarize a DataFrame using an existing
  schema's column types (ordinal, count, ...) instead of dtype inference.
- `put_schema(..., source="data" | "hand_written")`: declare where a schema's
  statistics came from. It is recorded with models trained on the schema and
  reported as `baseline_source` on data drift checks (alposit 0.6.0+; older
  servers ignore it). `train_auto_surrogate` declares `"data"`.

### Changed
- `check_data_drift` now fetches the model's schema and summarizes `df` using
  its column types, so hand-tuned (ordinal) types no longer raise false
  `type_changed` findings. Values that do not fit the model's type are still
  reported as a type change. If the schema cannot be fetched it falls back to
  dtype inference as before. New `align_to_model=False` turns this off.
  It makes one extra GET per check.

## [0.12.1] - 2026-11-25

### Added
- `delete_drift_check(model_id, snapshot_id)`: delete one stored data drift
  verdict. Needs alposit 0.5.2+.

## [0.12.0] - 2026-11-25

### Added
- `put_schema(..., n_samples=)` records how many rows a schema's statistics
  came from, and `train_auto_surrogate` passes it automatically. Data drift
  checks then default `baseline_n_samples` to that count, so small training
  sets stop false-alarming without the caller repeating the number. Needs
  alposit 0.4.0+ (older servers ignore the field).

## [0.11.0] - 2026-11-24

### Added
- `check_data_drift(model_id, df, ...)`, `list_drift_checks(model_id)` and
  `get_drift_check(model_id, snapshot_id)`: compare recent data against the
  data a model was trained on. The summary statistics are computed locally and
  only those are sent; the verdict (`pass` / `drift` / `insufficient_sample`,
  with per-feature findings) is stored server-side, last 100 per model.
  Thresholds are tunable per call. Requires alposit 0.3.0 or later.

## [0.10.0] - 2026-08-30

### Added
- `upload_challenger(payload, ci_token=None)` and
  `get_challenger_summary(ci_token=None)` in `proxyml.client`: upload a
  challenger comparison and fetch a CI-ready result (winner, primary metric,
  delta, markdown snippet) from a headless environment. Authenticated with a
  new, project-scoped CI token (`PROXYML_CI_TOKEN`/`X-CI-Token`) rather than
  the account-wide `PROXYML_API_KEY` — a CI token only ever authorizes
  writes to the one project it was minted for, since the account's API key
  has no way to prove it owns a given dashboard project.
- New `proxyml.ci` module: `post_challenger_comment()` posts or updates a
  sticky PR comment (matched via a hidden HTML marker, so reruns edit in
  place instead of piling up duplicates) summarizing the latest challenger
  comparison, via GitHub's REST API. Reads `GITHUB_TOKEN`/
  `GITHUB_REPOSITORY`/`GITHUB_EVENT_PATH` from the environment by default,
  so a GitHub Actions workflow needs no extra config in the common case.
  See `examples/ci_challenger_example.py` and
  `examples/github_actions_challenger.yml`.
- `post()`/`get()` in `proxyml.client` gained an optional `headers`
  parameter, overriding the default `X-API-KEY` auth headers — used by the
  two functions above, backward compatible for existing callers.
- Requires `alposit`'s `/ci/challenger` and `/ci/challenger/summary`
  endpoints (project-scoped CI tokens).

## [0.9.0] - 2026-08-02

### Changed
- `to_challenger_upload()` now raises `ValueError` immediately if
  `challenger_data_fingerprint` and `champion_data_fingerprint` both end up
  present and don't match, via the new
  `proxyml_core.check_fingerprints()`/`FINGERPRINT_MISMATCH_MESSAGE` — the
  same check the upload endpoint itself performs. Catches a challenger and
  champion scored on different data (e.g. one side went through an extra
  `dropna()` or a different train/test split) locally, before a round-trip
  to the server, with the identical error message either side would give.

## [0.8.0] - 2026-08-02

### Added
- `proxyml.local.fingerprint_labels(values)`, made public (was previously
  an internal helper behind `to_challenger_upload()`). Lets a caller that
  scores a champion decoupled from `train_challenger()` — with no
  `TrainedChallenger` in hand, e.g. two separate MCP tool calls with no
  shared Python state — compute `champion_data_fingerprint` themselves and
  carry it into a challenger upload payload assembled by hand, the same way
  `to_challenger_upload(champion_labels=...)` already does internally.

## [0.7.0] - 2026-08-02

### Added
- `TrainedChallenger` gained a `target_fingerprint` field: a SHA-256 hash
  of the raw `target` array passed to `train_challenger()`, computed
  locally — the underlying data never leaves the caller's machine, only
  the hash does. `to_challenger_upload()` now includes it as
  `challenger_data_fingerprint` in the upload payload whenever
  `champion_metrics` is present.
- `to_challenger_upload()` gained a `champion_labels` parameter: pass the
  same `labels` array you gave to a standalone `score_champion()` call, and
  its fingerprint is included as `champion_data_fingerprint`. When
  `champion_metrics` instead comes from `train_challenger()`'s internal
  `champion_predictions=` path, `champion_data_fingerprint` defaults to the
  same value as `challenger_data_fingerprint` — guaranteed identical by
  construction. The upload endpoint uses both fingerprints to catch the
  challenger and champion having been accidentally scored on different
  data (e.g. the wrong file) before it silently produces a misleading
  comparison. Both fields are optional and additive — omitting them (as
  every prior SDK version does) changes nothing about the upload.

## [0.6.0] - 2026-08-01

### Added
- `train_challenger()`/`train_auto_challenger()` now drop rows with a
  missing (NaN/None) target before training, the CV split, and champion
  scoring, instead of crashing. The drop is recorded on the result —
  `TrainedChallenger.n_samples_total`, `.n_samples_dropped_unlabeled`, and a
  human-readable `.population_note` — rather than silently disappearing.
- `train_challenger()`/`train_auto_challenger()` gained a
  `champion_predictions` parameter: one prediction per row of the original
  (pre-drop) data, in the same order. The identical rows dropped for a
  missing target are also dropped from `champion_predictions`, and the
  champion is scored via `score_champion()` automatically — attached as
  `TrainedChallenger.champion_metrics`. This guarantees the champion and
  challenger are always evaluated on the same labeled population; scoring
  a champion on a different population than the challenger (e.g. because a
  caller hand-dropped unlabeled rows for one but not the other) is no
  longer possible when using this parameter.
- `to_challenger_upload()`'s `n_samples` and `champion_metrics` are now
  optional, defaulting to `result.n_samples_total - result.n_samples_dropped_unlabeled`
  and `result.champion_metrics` respectively. The payload also always
  includes `n_samples_total`, `n_samples_dropped_unlabeled`, and
  `population_note`, so the dropped-row count and scope limitation travel
  with the upload. Explicit arguments still override these defaults.

## [0.5.0] - 2026-07-19

### Added
- `proxyml.local.to_challenger_upload(result, *, n_samples, champion_metrics=None, sdk_version=None, proxyml_core_version=None)`
  — assembles the JSON-serializable payload for
  `POST /app/projects/{id}/challenger`, handling the mechanical housekeeping
  (export serialization, SDK/core version stamping, complexity-as-a-string)
  that was previously left to callers to hand-roll. `champion_metrics` is
  optional, so this also works as a way to just export a challenger on its
  own (e.g. to save/share before a champion comparison is available).
- `TrainedChallenger.complexity` — the `Complexity` the challenger was
  trained at is now retained on the result, needed by `to_challenger_upload`
  and generally useful for anyone inspecting a `TrainedChallenger` after the
  fact.
- New example, `examples/challenger_export_example.py`, walking through
  training a challenger, scoring a champion, and exporting the upload
  payload end-to-end.

## [0.4.1] - 2026-07-18

### Fixed
- `train_challenger()`'s SIMPLE and FLEXIBLE classifier rungs now explicitly
  set `scoring="accuracy"` and `use_legacy_attributes=False` on
  `LogisticRegressionCV`, matching the MODERATE rung and silencing sklearn
  `FutureWarning`s that fired on every classification fit.
- Requires `proxyml-core>=0.2.1`, which fixes `binarize_if_probabilities()`
  silently mis-binarizing NaN/infinite targets to `0` instead of raising.

## [0.4.0] - 2026-07-18

### Added
- `proxyml.local.score_champion(labels, predictions, *, task)` — scores a
  champion model's predictions against real labels using the exact same
  scoring code as `train_challenger()`'s internal fidelity metrics, so the
  two are directly comparable in a champion-vs-challenger report. Requires
  `proxyml-core>=0.2` (adds `proxyml_core.modeling.scoring`).
- `proxyml.__version__`, exposed via `importlib.metadata`.

### Fixed
- `train_challenger()` computed `hyperparameters` but never merged them into
  `TrainedChallenger.export` — `export.hyperparameters` was silently `None`.
  The export now carries both `hyperparameters` and `metrics`, matching what
  a server-trained surrogate's export already includes.

## [0.3.0] - 2026-07-12

### Added
- `proxyml-core` dependency — schema types, the export JSON contract, and (behind
  `proxyml[local]`) shared modeling code, now shared with the backend so both sides
  score exports with the exact same arithmetic
- `proxyml.local` (requires `pip install 'proxyml[local]'`) — `train_challenger`,
  `Complexity`, `Rung`, `LADDERS` for training a linear challenger model locally,
  with no round-trip to the API. `target` can be real ground-truth labels (a
  genuine champion/challenger comparison) or a black box's predictions (a
  surrogate/explainer) — the fit doesn't care which. Output is a
  `SurrogateExport`, structurally identical to what `export_surrogate()` returns
  for a server-trained surrogate
- `proxyml.local.train_auto_challenger(data, target_col, ...)` — convenience
  wrapper that loads a CSV path or DataFrame, infers a schema, and trains a
  challenger in one call
- `train_auto_surrogate(data, target_col, ...)` — the same convenience wrapper
  for the server-side path: loads data that already has samples and a target
  column, infers/uploads a schema, and trains a surrogate, skipping
  `synthesize_data()` entirely

### Changed
- **breaking**: `get_schema()` (and the schema it builds) now returns a
  `proxyml_core.schema.FeatureSchema` of typed `Feature` objects instead of a plain
  dict; `gen_continuous_schema`/`gen_categorical_schema`/`gen_discrete_schema` are
  removed — construct `proxyml_core.schema` `Feature` subclasses directly if you
  need that level of control
- **breaking**: `put_schema()` now takes a `FeatureSchema` (not a dict) and returns
  one; `fetch_schema()` and `get_model_schema()` now return a `FeatureSchema`
  instead of a raw dict
- **breaking**: `export_surrogate()` now returns a `proxyml_core.export.SurrogateExport`
  instead of a raw dict — score it locally with zero sklearn via
  `proxyml_core.export.predict_from_export(export, sample)`, which (unlike the old
  `examples/surrogate_export_example.py` snippet) correctly handles every feature
  type (continuous, count, categorical, both ordinal types) and multiclass

## [0.2.2] - 2026-05-25

### Changed
- **breaking**: `schema_name` is now a required keyword argument on `synthesize_data`
  and `train_surrogate` — it previously defaulted to `"default"`, which made it easy
  to silently train against the wrong schema

## [0.2.1] - 2026-05-14

### Added
- `health_check()` — does not require auth or count against quota

### Fixed
- Network reliability, import hygiene, and a stale test fixture

## [0.2.0] - 2026-05-07

### Added
- `explain_local_batch(instances, version=None)` — per-feature contribution breakdown for multiple instances in one API call (`POST /explain/local/batch`)
- `update_model(version, name=..., comments=...)` — update a surrogate's name or comments without retraining (`PATCH /surrogate/models/{version}`)
- `patch()` — internal HTTP helper for PATCH requests

### Changed
- `list_models()` now accepts `limit` (default 50, max 200) and `offset` parameters for pagination
- `list_models()` now returns `{"models": [...], "total": N}` instead of a bare list — **breaking change**
- `diff_models()` response now includes `per_class_coefficient_diff` for multiclass models
- `get_model_summary()` and model list entries now include `mlflow_run_id` for correlation with the MLflow UI

### Fixed
- Corrected `predict()` parameter name in quickstart example (`sample=` not `samples=`)
- Corrected `find_counterfactuals()` parameter name in quickstart example (`samples=` not `instances=`)

## [0.1.0] - 2026-04-12

### Added
- `get_schema` / `put_schema` — infer and upload feature schemas from a pandas DataFrame
- `synthesize_data` — generate synthetic data points via neighbor sampling or blended synthesis
- `train_surrogate` — train a surrogate model from samples and black-box predictions
- `predict` — score samples using a trained surrogate model
- `find_counterfactual` — search for a minimal-change counterfactual explanation
- `interpret_counterfactual` — produce a human-readable summary of counterfactual differences
