import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from main import DetectBody, FeedbackBody, PatientRegisterBody, PredictBody, feedback


def test_patient_registration_requires_valid_age_and_date():
    valid = PatientRegisterBody(
        full_name="Research Patient",
        age=45,
        gender="unknown",
        county="Nairobi",
        visit_date="2026-05-01",
    )
    assert valid.visit_date == date(2026, 5, 1)

    with pytest.raises(ValidationError):
        PatientRegisterBody(
            full_name="Research Patient",
            age=-1,
            gender="unknown",
            county="Nairobi",
            visit_date="not-a-date",
        )


def test_prediction_requires_a_bounded_nonempty_symptom_list():
    with pytest.raises(ValidationError):
        PredictBody(patient_id="PT-1", symptoms=[])

    with pytest.raises(ValidationError):
        DetectBody(year=2024, month=13)


def test_feedback_preserves_incorrect_diagnosis_as_unconfirmed():
    diagnosis = SimpleNamespace(id=1)

    class FakeDatabase:
        async def execute(self, _query):
            return SimpleNamespace(scalar_one_or_none=lambda: diagnosis)

        async def commit(self):
            return None

    result = asyncio.run(
        feedback(
            FeedbackBody(
                diagnosis_id=1,
                confirmed_disease="Malaria",
                is_correct=False,
            ),
            current_user=SimpleNamespace(),
            db=FakeDatabase(),
        )
    )

    assert result["diagnosis_id"] == 1
    assert diagnosis.is_confirmed is False
    assert diagnosis.feedback_submitted is True
