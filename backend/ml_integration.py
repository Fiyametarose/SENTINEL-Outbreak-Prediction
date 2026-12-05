"""
SENTINEL ML Integration
=======================
Loads and wraps the three provided .pkl model files:
  1. random_forest_model.pkl  — symptom → disease classification
  2. symptom_columns.pkl      — ordered list of 132 symptom feature names
  3. prophet_models.pkl       — Prophet forecasts per county-disease

Also implements:
  • Alert Engine   (step4_alert_engine_betty.py logic)
  • Prescriptive   (step7_prescriptive_engine.py logic)
"""

import os
import calendar
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

logger = logging.getLogger(__name__)

# ── Path to model directory (set via MODEL_DIR env or project default) ────────
MODEL_DIR = Path(
    os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[1] / "models")
)

# ── 44-class disease label mapping ───────────────────────────────────────────
# sklearn LabelEncoder encodes alphabetically, so class 0 = first label sorted.
# This list is sorted alphabetically — verified by symptom-vector tests.
DISEASE_LABELS: List[str] = [
    "(vertigo) Paroymsal Positional Vertigo",   # 0
    "AIDS",                                      # 1
    "Acne",                                      # 2
    "Alcoholic hepatitis",                       # 3
    "Allergy",                                   # 4
    "Arthritis",                                 # 5
    "Bronchial Asthma",                          # 6
    "Cervical spondylosis",                      # 7
    "Chicken pox",                               # 8
    "Chronic cholestasis",                       # 9
    "Common Cold",                               # 10
    "Dengue",                                    # 11
    "Diabetes",                                  # 12
    "Diarrheal diseases",                        # 13
    "Dimorphic hemmorhoids(piles)",              # 14
    "Drug Reaction",                             # 15
    "Fungal infection",                          # 16
    "GERD",                                      # 17
    "Gastroenteritis",                           # 18
    "Heart attack",                              # 19
    "Hepatitis A",                               # 20
    "Hepatitis B",                               # 21
    "Hepatitis C",                               # 22
    "Hepatitis D",                               # 23
    "Hepatitis E",                               # 24
    "Hypertension",                              # 25
    "Hyperthyroidism",                           # 26
    "Hypoglycemia",                              # 27
    "Hypothyroidism",                            # 28
    "Impetigo",                                  # 29
    "Jaundice",                                  # 30
    "Malaria",                                   # 31
    "Measles",                                   # 32
    "Meningitis",                                # 33
    "Migraine",                                  # 34
    "Osteoarthritis",                            # 35
    "Paralysis (brain hemorrhage)",              # 36
    "Peptic ulcer disease",                      # 37
    "Pneumonia",                                 # 38
    "Psoriasis",                                 # 39
    "Tuberculosis",                              # 40
    "Typhoid",                                   # 41
    "Urinary tract infection",                   # 42
    "Varicose veins",                            # 43
]

# ── Kenya counties & metadata ─────────────────────────────────────────────────
COUNTIES: List[str] = [
    "Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret",
    "Garissa", "Kitale", "Malindi", "Nyeri", "Machakos",
    "Meru", "Thika", "Kisii", "Kakamega", "Turkana",
]

COUNTY_POPULATION: Dict[str, int] = {
    "Nairobi": 4397073, "Mombasa": 1208333, "Kisumu": 1155574,
    "Nakuru":  2162202, "Eldoret":  1163186, "Garissa":  841353,
    "Kitale":   609536, "Malindi":  1453787, "Nyeri":    759164,
    "Machakos":1421932, "Meru":    1545714, "Thika":   1623282,
    "Kisii":   1266860, "Kakamega":1867579, "Turkana":   926976,
}

COUNTY_NEIGHBOURS: Dict[str, List[str]] = {
    "Nairobi":  ["Machakos", "Thika", "Kajiado", "Nakuru"],
    "Mombasa":  ["Malindi", "Kwale", "Kilifi"],
    "Kisumu":   ["Siaya", "Homa Bay", "Vihiga", "Kisii", "Kakamega", "Nakuru"],
    "Nakuru":   ["Nairobi", "Kisumu", "Baringo", "Laikipia", "Nyandarua"],
    "Eldoret":  ["Kitale", "Nandi", "Uasin Gishu", "Trans Nzoia"],
    "Garissa":  ["Wajir", "Mandera", "Tana River", "Isiolo"],
    "Kitale":   ["Eldoret", "Bungoma", "Trans Nzoia", "Turkana"],
    "Malindi":  ["Mombasa", "Kilifi", "Lamu", "Tana River"],
    "Nyeri":    ["Thika", "Laikipia", "Nyandarua", "Kirinyaga", "Meru"],
    "Machakos": ["Nairobi", "Makueni", "Kitui", "Embu", "Thika"],
    "Meru":     ["Nyeri", "Isiolo", "Tharaka-Nithi", "Embu", "Laikipia"],
    "Thika":    ["Nairobi", "Machakos", "Nyeri", "Murang'a", "Kiambu"],
    "Kisii":    ["Kisumu", "Nyamira", "Narok", "Migori", "Homa Bay"],
    "Kakamega": ["Kisumu", "Vihiga", "Bungoma", "Busia", "Nandi"],
    "Turkana":  ["Kitale", "West Pokot", "Samburu", "Marsabit", "Baringo"],
}

SPREAD_RISK: Dict[str, str] = {
    "Malaria": "HIGH", "Typhoid": "MEDIUM", "Dengue": "HIGH",
    "Tuberculosis": "LOW", "Measles": "CRITICAL",
    "Meningitis": "MEDIUM", "Diarrheal diseases": "HIGH",
}

ESCALATION_RATE: Dict[str, float] = {
    "WATCH": 0.05, "WARNING": 0.08, "HIGH": 0.12, "CRITICAL": 0.18,
}
ESCALATION_THRESHOLD: Dict[str, Optional[int]] = {
    "WATCH": 50, "WARNING": 100, "HIGH": 200, "CRITICAL": None,
}

# Resource requirements per disease (from step7_prescriptive_engine.py)
RESOURCE_REQUIREMENTS: Dict[str, Dict] = {
    "Malaria": {
        "test_kits":   {"name": "RDT Test Kits",            "per_case": 3,        "unit_cost_kes": 150},
        "treatment":   {"name": "ACT Treatment Courses",    "per_case": 1,        "unit_cost_kes": 800},
        "prevention":  {"name": "Insecticide-Treated Nets", "per_population": 4,  "unit_cost_kes": 600},
        "spray_teams": {"name": "IRS Spray Teams",          "per_1000_pop": 1,    "unit_cost_kes": 50000},
        "personnel":   {"name": "Health Workers",           "per_100_cases": 2,   "unit_cost_kes": 8000},
    },
    "Typhoid": {
        "test_kits":      {"name": "Widal Test Kits",              "per_case": 2,        "unit_cost_kes": 300},
        "treatment":      {"name": "Azithromycin Courses",         "per_case": 1,        "unit_cost_kes": 1200},
        "water_treatment":{"name": "Water Purification Tablets",   "per_population": 10, "unit_cost_kes": 5},
        "sanitation":     {"name": "Sanitation Kits",              "per_100_cases": 5,   "unit_cost_kes": 3000},
        "personnel":      {"name": "Health Workers",               "per_100_cases": 2,   "unit_cost_kes": 8000},
    },
    "Dengue": {
        "test_kits":   {"name": "NS1 Antigen Test Kits",   "per_case": 2,        "unit_cost_kes": 500},
        "treatment":   {"name": "Supportive Care Kits",    "per_case": 1,        "unit_cost_kes": 2000},
        "prevention":  {"name": "Larvicide (litres)",      "per_population": 2,  "unit_cost_kes": 200},
        "spray_teams": {"name": "Vector Control Teams",    "per_1000_pop": 1,    "unit_cost_kes": 40000},
        "personnel":   {"name": "Health Workers",          "per_100_cases": 2,   "unit_cost_kes": 8000},
    },
    "Tuberculosis": {
        "test_kits":      {"name": "GeneXpert Cartridges",          "per_case": 2, "unit_cost_kes": 1500},
        "treatment":      {"name": "DOTS Drug Regimens",            "per_case": 1, "unit_cost_kes": 5000},
        "contact_tracing":{"name": "Contact Tracing Kits",         "per_case": 5, "unit_cost_kes": 200},
        "personnel":      {"name": "TB Nurses",                     "per_100_cases": 3, "unit_cost_kes": 8000},
    },
    "Measles": {
        "test_kits":  {"name": "Serology IgM Test Kits",   "per_case": 2,        "unit_cost_kes": 600},
        "vaccines":   {"name": "MMR Vaccine Doses",        "per_population": 5,  "unit_cost_kes": 350},
        "vitamin_a":  {"name": "Vitamin A Supplements",    "per_case": 2,        "unit_cost_kes": 50},
        "cold_chain": {"name": "Cold Chain Equipment",     "per_county": 1,      "unit_cost_kes": 150000},
        "personnel":  {"name": "Vaccination Teams",        "per_100_cases": 4,   "unit_cost_kes": 8000},
    },
    "Meningitis": {
        "test_kits":   {"name": "CSF Analysis Kits",                 "per_case": 1,        "unit_cost_kes": 2000},
        "treatment":   {"name": "IV Ceftriaxone Vials",              "per_case": 10,       "unit_cost_kes": 300},
        "prophylaxis": {"name": "Prophylactic Antibiotic Courses",   "per_case": 5,        "unit_cost_kes": 400},
        "vaccines":    {"name": "Meningococcal Vaccines",            "per_population": 3,  "unit_cost_kes": 800},
        "personnel":   {"name": "Health Workers",                    "per_100_cases": 3,   "unit_cost_kes": 8000},
    },
    "Diarrheal diseases": {
        "test_kits":      {"name": "Stool Culture Kits",             "per_case": 1,        "unit_cost_kes": 400},
        "ort":            {"name": "ORS Sachets",                    "per_case": 10,       "unit_cost_kes": 30},
        "antibiotics":    {"name": "Antibiotic Courses",             "per_case": 0.3,      "unit_cost_kes": 600},
        "water_treatment":{"name": "Water Purification Tablets",     "per_population": 10, "unit_cost_kes": 5},
        "vaccines":       {"name": "Oral Cholera Vaccines",          "per_population": 2,  "unit_cost_kes": 500},
        "personnel":      {"name": "Health Workers",                 "per_100_cases": 2,   "unit_cost_kes": 8000},
    },
}

CLINICAL_GUIDELINES: Dict[str, Dict] = {
    "Malaria": {
        "tests": ["RDT (Rapid Diagnostic Test)", "Thick and thin blood smear", "Full blood count"],
        "treatment": "ACT (Artemether-Lumefantrine) for uncomplicated; IV Artesunate for severe malaria",
        "isolation": "Not required",
        "notification": "Notify within 24h if cluster of 5+ cases detected",
        "notes": "Check for signs of severe malaria: altered consciousness, repeated seizures, severe anaemia",
    },
    "Typhoid": {
        "tests": ["Widal test", "Blood culture (gold standard)", "Stool culture", "Typhidot rapid test"],
        "treatment": "Azithromycin 1g/day x7d (first line); Ceftriaxone 2g/day x14d (severe)",
        "isolation": "Enteric precautions; handwashing; separate sanitation",
        "notification": "Report immediately to county health officer",
        "notes": "Watch for intestinal perforation. Ensure safe food and water in household",
    },
    "Dengue": {
        "tests": ["NS1 antigen test (days 1-5)", "IgM/IgG ELISA (day 5+)", "CBC — watch platelet count"],
        "treatment": "Supportive care only; IV fluids for dengue with warning signs; NO aspirin/NSAIDs",
        "isolation": "Mosquito-proofed room to prevent further transmission",
        "notification": "Notify within 24h; trigger vector control in locality",
        "notes": "Warn signs: severe abdominal pain, persistent vomiting, rapid breathing, bleeding gums",
    },
    "Tuberculosis": {
        "tests": ["GeneXpert MTB/RIF (first line)", "Sputum smear microscopy", "Chest X-ray", "TST or IGRA"],
        "treatment": "DOTS 6-month regimen: HRZE x2 months intensive, then HR x4 months continuation",
        "isolation": "Airborne precautions; negative pressure room if available; N95 masks",
        "notification": "Mandatory notification — complete TB notification form",
        "notes": "Screen household contacts. Rule out drug resistance (MDR-TB) if retreatment case",
    },
    "Measles": {
        "tests": ["Serology IgM (collect in first 28 days of rash)", "Clinical diagnosis if classic presentation"],
        "treatment": "Vitamin A (200,000 IU x2 days); Supportive care; Antibiotics for complications",
        "isolation": "Airborne precautions for 4 days after rash onset; exclude from school/public",
        "notification": "IMMEDIATE notification required — single case is a public health emergency",
        "notes": "Unvaccinated contacts should receive MMR vaccine within 72h of exposure",
    },
    "Meningitis": {
        "tests": ["CSF analysis via lumbar puncture", "Blood culture", "PCR for meningococcal/pneumococcal", "CT scan if focal signs"],
        "treatment": "IV Ceftriaxone 2g q12h adults; Dexamethasone for bacterial; Aciclovir if viral suspected",
        "isolation": "Droplet precautions for first 24h of antibiotics",
        "notification": "IMMEDIATE notification required — start prophylaxis for close contacts",
        "notes": "Prophylaxis: Rifampicin 600mg BD x2d for all close contacts within 24h of diagnosis",
    },
    "Diarrheal diseases": {
        "tests": ["Stool culture (if bloody/persistent)", "Stool microscopy for parasites", "Rotavirus antigen test in children"],
        "treatment": "ORS for rehydration (first line); Zinc 20mg/day x10d (children); Antibiotics only if bacterial",
        "isolation": "Contact precautions; handwashing; safe water; sanitation",
        "notification": "Report if 5+ linked cases or cholera suspected — IMMEDIATE for cholera",
        "notes": "Assess dehydration severity. IV fluids for severe dehydration. WASH interventions in community",
    },
}


# ── Module-level model globals ────────────────────────────────────────────────
_rf_model:      Optional[object] = None
_symptom_cols:  Optional[List[str]] = None
_prophet_models:Optional[Dict] = None
_model_status: Dict[str, str] = {
    "disease_classifier": "not_loaded",
    "forecast_models": "not_loaded",
}


# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_models() -> None:
    """Load trusted local models and record explicit availability status."""
    global _rf_model, _symptom_cols, _prophet_models, _model_status

    _rf_model = None
    _symptom_cols = None
    _prophet_models = None
    _model_status = {
        "disease_classifier": "missing",
        "forecast_models": "missing_optional",
    }

    model_path = MODEL_DIR / "random_forest_model.pkl"
    symptoms_path = MODEL_DIR / "symptom_columns.pkl"
    if model_path.is_file() and symptoms_path.is_file():
        model = joblib.load(model_path)
        symptom_cols = joblib.load(symptoms_path)

        if not isinstance(symptom_cols, list) or not all(
            isinstance(symptom, str) and symptom for symptom in symptom_cols
        ):
            raise ValueError("The symptom artifact must be a list of non-empty strings.")
        if len(symptom_cols) != 132 or len(set(symptom_cols)) != 132:
            raise ValueError("The classifier must have 132 unique symptom features.")
        if not callable(getattr(model, "predict_proba", None)):
            raise ValueError("The classifier artifact must implement predict_proba().")
        if getattr(model, "n_features_in_", None) != len(symptom_cols):
            raise ValueError("Classifier feature count does not match symptom columns.")

        classes = getattr(model, "classes_", None)
        if classes is None or {int(value) for value in classes} != set(
            range(len(DISEASE_LABELS))
        ):
            raise ValueError("Classifier classes do not match the 44 disease labels.")

        _rf_model = model
        _symptom_cols = symptom_cols
        _model_status["disease_classifier"] = "loaded"
        logger.info("Disease classifier and 132 symptom features loaded.")
    else:
        logger.warning(
            "Disease classifier unavailable: provide trusted model and symptom "
            "artifacts in %s.",
            MODEL_DIR,
        )

    prophet_path = MODEL_DIR / "prophet_models.pkl"
    if prophet_path.is_file():
        try:
            import prophet  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name != "prophet":
                raise
            _model_status["forecast_models"] = "unavailable_prophet_not_installed"
            logger.warning("Prophet is not installed; forecast models are unavailable.")
        else:
            models = joblib.load(prophet_path)
            if not isinstance(models, dict):
                raise ValueError("The forecast artifact must contain a model mapping.")
            _prophet_models = models
            _model_status["forecast_models"] = "loaded"
            logger.info("Loaded %d Prophet forecast models.", len(models))


def get_model_status() -> Dict[str, str]:
    """Return model availability for health checks without exposing paths."""
    return dict(_model_status)


# ══════════════════════════════════════════════════════════════════════════════
# DISEASE PREDICTION  (Random Forest)
# ══════════════════════════════════════════════════════════════════════════════

def get_symptom_list() -> List[str]:
    """Return the 132 symptom feature names used by the model."""
    if _symptom_cols is None:
        return []
    return list(_symptom_cols)


def predict_disease(symptoms: List[str]) -> List[Dict]:
    """
    Build a binary symptom vector → call rf_model.predict_proba() →
    normalise raw vote counts → return top-3 diseases with confidence %.

    Raises RuntimeError if models are not loaded.
    Raises ValueError  if no recognised symptoms are provided.
    """
    if _rf_model is None or _symptom_cols is None:
        raise RuntimeError("ML models are not loaded. Call load_models() at startup.")

    if not symptoms:
        raise ValueError("At least one symptom is required.")

    symptom_indices = {symptom: index for index, symptom in enumerate(_symptom_cols)}
    vec = np.zeros(len(_symptom_cols), dtype=int)
    unknown = set()
    for sym in symptoms:
        if not isinstance(sym, str):
            raise ValueError("Symptoms must be strings.")
        cleaned = sym.lower().strip().replace(" ", "_")
        if cleaned not in symptom_indices:
            unknown.add(cleaned or "<empty>")
            continue
        vec[symptom_indices[cleaned]] = 1

    if unknown:
        raise ValueError(
            "Unrecognized symptoms: " + ", ".join(sorted(unknown))
        )

    X = vec.reshape(1, -1)

    raw_votes = np.asarray(_rf_model.predict_proba(X)[0], dtype=float)
    classes = np.asarray(_rf_model.classes_)
    if raw_votes.ndim != 1 or len(raw_votes) != len(classes):
        raise RuntimeError("Classifier returned probabilities with an invalid shape.")
    if not np.all(np.isfinite(raw_votes)) or np.any(raw_votes < 0):
        raise RuntimeError("Classifier returned invalid probabilities.")
    total = float(raw_votes.sum())
    if total <= 0:
        raise RuntimeError("Classifier returned zero probability mass.")
    proba = raw_votes / total

    top3_indices = np.argsort(proba)[-3:][::-1]
    results = []
    for rank, idx in enumerate(top3_indices, start=1):
        class_int = int(classes[idx])
        if not 0 <= class_int < len(DISEASE_LABELS):
            raise RuntimeError(f"Classifier returned an unknown class: {class_int}.")
        results.append({
            "rank":       rank,
            "disease":    DISEASE_LABELS[class_int],
            "confidence": round(float(proba[idx]) * 100, 1),
        })

    return results


# ══════════════════════════════════════════════════════════════════════════════
# ALERT ENGINE  (step4_alert_engine_betty.py)
# ══════════════════════════════════════════════════════════════════════════════

def compute_risk_level(pct_above: float) -> str:
    """Map percentage above baseline to a risk label."""
    if not math.isfinite(pct_above):
        raise ValueError("Percentage above baseline must be finite.")
    if pct_above >= 200: return "CRITICAL"
    if pct_above >= 100: return "HIGH"
    if pct_above >= 50:  return "WARNING"
    if pct_above >= 20:  return "WATCH"
    return "NORMAL"


def _statistical_baseline(disease: str, county: str, month: int) -> float:
    """
    Return an illustrative fallback estimate, not an epidemiological baseline.
    """
    pop = COUNTY_POPULATION.get(county, 500_000)
    prevalence = {
        "Malaria":            0.003,
        "Typhoid":            0.0008,
        "Dengue":             0.0002,
        "Tuberculosis":       0.0004,
        "Measles":            0.0001,
        "Meningitis":         0.00008,
        "Diarrheal diseases": 0.002,
    }.get(disease, 0.0005)

    # Kenya seasonality: malaria peaks Mar-May and Oct-Dec (long/short rains)
    seasonal = {
        "Malaria": [0.8, 0.9, 1.3, 1.4, 1.2, 0.7, 0.6, 0.7, 0.9, 1.2, 1.3, 1.0],
        "Diarrheal diseases": [1.0, 1.0, 1.2, 1.1, 0.9, 0.8, 0.8, 0.9, 1.0, 1.1, 1.2, 1.1],
    }.get(disease, [1.0] * 12)

    factor = seasonal[month - 1] if 1 <= month <= 12 else 1.0
    return max(1.0, round(pop * prevalence * factor, 1))


def get_prophet_baseline(disease: str, county: str, year: int, month: int) -> float:
    """
    Return the Prophet-forecasted monthly baseline for a county-disease pair.
    Falls back to statistical estimate when Prophet is unavailable.
    """
    if _prophet_models is None:
        return _statistical_baseline(disease, county, month)

    # Try both key orderings used during training
    for key in (f"{county}_{disease}", f"{disease}_{county}"):
        if key in _prophet_models:
            import pandas as pd

            model = _prophet_models[key]
            future = pd.DataFrame({"ds": [pd.Timestamp(f"{year}-{month:02d}-15")]})
            forecast = model.predict(future)
            predicted = float(forecast["yhat"].iloc[0])
            if not math.isfinite(predicted):
                raise ValueError(f"Prophet returned a non-finite baseline for {key}.")
            return max(1.0, predicted)

    return _statistical_baseline(disease, county, month)


def detect_outbreaks(
    case_counts: Dict[Tuple[str, str], int],
    year: int,
    month: int,
    day: int,
) -> List[Dict]:
    """
    Alert Engine — compare actual case counts vs prorated Prophet baseline.

    Args:
        case_counts: mapping of (county, disease) → actual case count this month
        year, month, day: the date to check against

    Returns:
        List of alert dicts, sorted by risk level (CRITICAL first).
    """
    if year < 1:
        raise ValueError("Year must be positive.")
    if not 1 <= month <= 12:
        raise ValueError("Month must be between 1 and 12.")
    days_in_month = calendar.monthrange(year, month)[1]
    if not 1 <= day <= days_in_month:
        raise ValueError(f"Day must be between 1 and {days_in_month}.")

    alerts: List[Dict] = []

    for (county, disease), actual in case_counts.items():
        if not county or not disease:
            raise ValueError("County and disease must be non-empty.")
        if isinstance(actual, bool) or not isinstance(actual, (int, np.integer)):
            raise ValueError("Case counts must be integers.")
        if actual < 0:
            raise ValueError("Case counts cannot be negative.")
        if actual == 0:
            continue

        full_baseline = get_prophet_baseline(disease, county, year, month)
        if not math.isfinite(full_baseline) or full_baseline <= 0:
            raise ValueError("Baseline must be finite and greater than zero.")

        # Prorate for days elapsed in month (same logic as step4)
        adj_baseline = round(full_baseline * (day / days_in_month), 1)
        if adj_baseline <= 0:
            continue

        pct_above  = (actual - adj_baseline) / adj_baseline * 100
        risk_level = compute_risk_level(pct_above)

        if risk_level == "NORMAL":
            continue

        alerts.append({
            "county":        county,
            "disease":       disease,
            "actual_cases":  actual,
            "baseline":      adj_baseline,
            "full_baseline": full_baseline,
            "pct_above":     round(pct_above, 1),
            "risk_level":    risk_level,
            "days_elapsed":  day,
            "days_in_month": days_in_month,
            "alert_message": (
                f"{disease} in {county}: {actual:,} cases vs adjusted baseline "
                f"{adj_baseline:.0f} (+{pct_above:.0f}%) — {risk_level}"
            ),
        })

    _risk_order = {"CRITICAL": 0, "HIGH": 1, "WARNING": 2, "WATCH": 3}
    return sorted(alerts, key=lambda a: _risk_order[a["risk_level"]])


# ══════════════════════════════════════════════════════════════════════════════
# PRESCRIPTIVE ENGINE  (step7_prescriptive_engine.py)
# ══════════════════════════════════════════════════════════════════════════════

def estimate_days_to_escalation(pct_above: float, risk_level: str) -> Optional[int]:
    """Estimate days until situation escalates to next risk level."""
    next_threshold = ESCALATION_THRESHOLD.get(risk_level)
    if next_threshold is None:
        return None  # Already CRITICAL
    daily_rate = ESCALATION_RATE.get(risk_level, 0.08)
    if daily_rate <= 0 or pct_above <= 0:
        return 999
    days = (next_threshold - pct_above) / (pct_above * daily_rate)
    return max(1, int(days))


def calculate_resources(
    disease: str,
    county: str,
    actual_cases: int,
    risk_level: str,
) -> Tuple[List[Dict], int]:
    """
    Calculate exact resource requirements and total cost (KES).
    Returns (resources_list, total_cost_kes).
    """
    pop        = COUNTY_POPULATION.get(county, 500_000)
    reqs       = RESOURCE_REQUIREMENTS.get(disease, {})
    multiplier = {"WATCH": 1.2, "WARNING": 1.5, "HIGH": 2.0, "CRITICAL": 3.0}.get(risk_level, 1.0)

    resources:  List[Dict] = []
    total_cost: int = 0

    for _key, spec in reqs.items():
        qty = 0
        if "per_case" in spec:
            qty = int(actual_cases * spec["per_case"] * multiplier)
        elif "per_population" in spec:
            qty = int((pop / spec["per_population"]) * multiplier)
        elif "per_1000_pop" in spec:
            qty = max(1, int((pop / 1_000) * spec["per_1000_pop"]))
        elif "per_100_cases" in spec:
            qty = max(1, int((actual_cases / 100) * spec["per_100_cases"] * multiplier))
        elif "per_county" in spec:
            qty = spec["per_county"]

        cost = int(qty * spec["unit_cost_kes"])
        total_cost += cost
        resources.append({"item": spec["name"], "quantity": qty, "cost_kes": cost})

    return resources, total_cost


def predict_spread_risk(disease: str, county: str, risk_level: str) -> List[Dict]:
    """Identify neighbouring counties at risk and their relative spread risk."""
    neighbours   = COUNTY_NEIGHBOURS.get(county, [])
    spread       = SPREAD_RISK.get(disease, "LOW")
    spread_score = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}.get(spread, 1)
    risk_score   = {"CRITICAL": 4, "HIGH": 3, "WARNING": 2, "WATCH": 1}.get(risk_level, 1)

    at_risk: List[Dict] = []
    for neighbour in neighbours:
        combined = spread_score * risk_score
        if combined >= 12:
            n_risk = "HIGH"
        elif combined >= 6:
            n_risk = "MEDIUM"
        else:
            n_risk = "LOW"
        at_risk.append({
            "county":         neighbour,
            "risk_of_spread": n_risk,
            "recommendation": (
                f"Pre-position test kits and treatment in {neighbour} health facilities"
                if n_risk in ("HIGH", "MEDIUM")
                else f"Enhanced surveillance in {neighbour}"
            ),
        })
    return at_risk


def generate_prescription(alert: Dict) -> Dict:
    """
    Full prescriptive recommendation for one outbreak alert.
    Implements the logic from step7_prescriptive_engine.py.
    """
    county       = alert["county"]
    disease      = alert["disease"]
    risk_level   = alert["risk_level"]
    actual_cases = int(alert["actual_cases"])
    pct_above    = float(alert["pct_above"])

    days_to_esc          = estimate_days_to_escalation(pct_above, risk_level)
    resources, total_cost = calculate_resources(disease, county, actual_cases, risk_level)
    neighbours           = predict_spread_risk(disease, county, risk_level)

    # Priority score (used for ranking multiple concurrent outbreaks)
    risk_score    = {"CRITICAL": 400, "HIGH": 300, "WARNING": 200, "WATCH": 100}.get(risk_level, 0)
    spread_score  = {"CRITICAL": 40, "HIGH": 30, "MEDIUM": 20, "LOW": 10}.get(
        SPREAD_RISK.get(disease, "LOW"), 10
    )
    urgency_score = 100 - min(days_to_esc or 999, 100)
    priority      = risk_score + spread_score + urgency_score

    urgency_str = {
        "WATCH":    "within 48 hours",
        "WARNING":  "within 24 hours",
        "HIGH":     "within 12 hours",
        "CRITICAL": "IMMEDIATELY — within 6 hours",
    }.get(risk_level, "as soon as possible")

    top3_resources = sorted(resources, key=lambda r: r["cost_kes"], reverse=True)[:3]
    resource_summary = ", ".join(
        f"{r['quantity']:,} {r['item']}" for r in top3_resources
    )

    high_risk_neighbours = [n for n in neighbours if n["risk_of_spread"] == "HIGH"]
    neighbour_action = (
        f"Pre-position supplies in {', '.join(n['county'] for n in high_risk_neighbours)}"
        if high_risk_neighbours
        else "No immediate spread risk to neighbouring counties"
    )

    time_window = (
        f"{days_to_esc} days before escalation to next level"
        if days_to_esc and days_to_esc < 999
        else ("Maximum level — emergency response required" if risk_level == "CRITICAL"
              else "Stable — continue monitoring")
    )

    return {
        "county":             county,
        "disease":            disease,
        "risk_level":         risk_level,
        "actual_cases":       actual_cases,
        "pct_above":          pct_above,
        "priority_score":     priority,
        "days_to_escalation": days_to_esc,
        "total_cost_kes":     total_cost,
        "total_cost_usd":     round(total_cost / 130, 0),
        "resources":          resources,
        "neighbours_at_risk": neighbours,
        "spread_risk":        SPREAD_RISK.get(disease, "LOW"),
        "action_plan": {
            "priority_action": f"Deploy response team to {county} {urgency_str}",
            "time_window":     time_window,
            "resource_summary":resource_summary,
            "estimated_cost":  f"KES {total_cost:,.0f}",
            "neighbour_action":neighbour_action,
            "full_plan": [
                f"1. Activate {risk_level} response protocol for {county} County",
                f"2. Deploy {resource_summary}",
                "3. Conduct active case finding in affected sub-counties",
                f"4. {neighbour_action}",
                "5. Submit situation report to MoH within 24 hours",
                "6. Re-assess in 48 hours — escalate if trajectory continues",
            ],
        },
    }
