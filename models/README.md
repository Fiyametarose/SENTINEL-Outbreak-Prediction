# Model artifacts

The supplied archive contains serialized classifier and forecasting artifacts,
but does not include their training data provenance, redistribution terms, or
evaluation results. They are therefore not committed or redistributed here.

To enable disease classification or Prophet forecasts, place authorized,
trusted artifacts in this directory using these filenames:

- `random_forest_model.pkl`
- `symptom_columns.pkl`
- `prophet_models.pkl` (optional)

Only load pickle/joblib files from sources you trust: deserializing them can
execute arbitrary code. The API reports missing artifacts and makes
classification unavailable rather than substituting invented predictions.
