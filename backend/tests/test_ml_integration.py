import numpy as np
import pytest

import ml_integration as ml


class FakeClassifier:
    n_features_in_ = 132
    classes_ = np.arange(44)

    def predict_proba(self, features):
        assert features.shape == (1, 132)
        probabilities = np.zeros((1, 44))
        probabilities[0, [0, 31, 43]] = [0.2, 0.5, 0.3]
        return probabilities


def test_loads_trusted_local_classifier_and_predicts(tmp_path, monkeypatch):
    import joblib

    symptoms = [f"symptom_{index}" for index in range(132)]
    joblib.dump(FakeClassifier(), tmp_path / "random_forest_model.pkl")
    joblib.dump(symptoms, tmp_path / "symptom_columns.pkl")
    monkeypatch.setattr(ml, "MODEL_DIR", tmp_path)

    ml.load_models()

    assert ml.get_model_status()["disease_classifier"] == "loaded"
    assert ml.get_symptom_list() == symptoms
    result = ml.predict_disease(["symptom_0"])
    assert [item["disease"] for item in result] == [
        "Malaria",
        "Varicose veins",
        "(vertigo) Paroymsal Positional Vertigo",
    ]


def test_missing_classifier_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "MODEL_DIR", tmp_path)

    ml.load_models()

    assert ml.get_model_status()["disease_classifier"] == "missing"
    with pytest.raises(RuntimeError, match="not loaded"):
        ml.predict_disease(["symptom"])


def test_prediction_rejects_unrecognized_symptoms(monkeypatch):
    monkeypatch.setattr(ml, "_rf_model", FakeClassifier())
    monkeypatch.setattr(ml, "_symptom_cols", [f"symptom_{i}" for i in range(132)])

    with pytest.raises(ValueError, match="Unrecognized symptoms"):
        ml.predict_disease(["not-a-model-symptom"])


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (19.9, "NORMAL"),
        (20, "WATCH"),
        (50, "WARNING"),
        (100, "HIGH"),
        (200, "CRITICAL"),
    ],
)
def test_risk_level_thresholds(value, expected):
    assert ml.compute_risk_level(value) == expected


def test_detect_outbreaks_validates_date_and_case_counts(monkeypatch):
    monkeypatch.setattr(ml, "get_prophet_baseline", lambda *args: 100.0)

    with pytest.raises(ValueError, match="Day must be"):
        ml.detect_outbreaks({("Nairobi", "Malaria"): 10}, 2024, 2, 30)
    with pytest.raises(ValueError, match="cannot be negative"):
        ml.detect_outbreaks({("Nairobi", "Malaria"): -1}, 2024, 2, 15)


def test_detect_outbreaks_uses_partial_month_baseline(monkeypatch):
    monkeypatch.setattr(ml, "get_prophet_baseline", lambda *args: 100.0)

    alerts = ml.detect_outbreaks(
        {("Nairobi", "Malaria"): 100},
        year=2024,
        month=1,
        day=15,
    )

    assert len(alerts) == 1
    assert alerts[0]["risk_level"] == "HIGH"
