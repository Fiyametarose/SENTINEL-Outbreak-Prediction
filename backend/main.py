"""
SENTINEL — Disease Surveillance System
FastAPI Backend  ·  All API routes

Endpoints
---------
POST  /api/auth/login           — OAuth2 form login
POST  /api/auth/login/json      — JSON login (used by React frontend)
GET   /api/auth/me              — Current user profile

POST  /api/patients/register    — Nurse: register new patient
GET   /api/patients/search      — Search patients by name / ID / county
GET   /api/patients/{id}        — Full patient record + diagnosis history
GET   /api/patients/{id}/history

GET   /api/symptoms             — All 132 symptoms for symptom picker
POST  /api/predict/disease      — Doctor: RF prediction from symptoms
POST  /api/feedback/diagnosis   — Doctor: confirm / correct diagnosis

GET   /api/outbreak/reports     — Filterable list of outbreak alerts
POST  /api/outbreak/detect      — Run alert engine against DB case counts
PATCH /api/outbreak/{id}/status — Official: update response status

GET   /api/cases/reports        — Historical case data (filterable)
GET   /api/cases/summary        — KPI cards for official dashboard

GET   /api/facility/stock       — Facility inventory
GET   /api/facility/nearest     — Nearest facilities for a given facility

GET   /api/prescribe/doctor     — Clinical guidelines + stock check
GET   /api/prescribe/official   — Prioritised response plans for all alerts
GET   /api/prescribe/message-template/{id}  — Pre-filled message template

GET   /api/health               — Health check
"""

import calendar
import random
import string
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Annotated, AsyncIterator, List, Optional

from fastapi import FastAPI, Depends, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, func, and_, or_
from sqlalchemy.ext.asyncio import AsyncSession

from auth import (
    verify_password, create_access_token,
    get_current_user, require_role,
)
from database import engine, get_db, init_db
from models import (
    User, Patient, Diagnosis, HistoricalCase,
    FacilityStock, FacilityDistance, OutbreakAlert, CountyNeighbour,
)
import ml_integration as ml

@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    await init_db()
    ml.load_models()
    try:
        yield
    finally:
        await engine.dispose()


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="SENTINEL Disease Surveillance API",
    version="1.0.0",
    description="Academic disease surveillance research prototype.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ══════════════════════════════════════════════════════════════════════════════
# REQUEST / RESPONSE SCHEMAS
# ══════════════════════════════════════════════════════════════════════════════

class LoginJSON(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    username: str = Field(min_length=1, max_length=50)
    password: str = Field(min_length=1, max_length=72)

class PatientRegisterBody(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    full_name: str = Field(min_length=1, max_length=100)
    age: int = Field(ge=0, le=130)
    gender: str = Field(min_length=1, max_length=10)
    county: str = Field(min_length=1, max_length=50)
    sub_county: Optional[str] = Field(default=None, max_length=50)
    chief_complaint: Optional[str] = Field(default=None, max_length=2000)
    visit_date: date

class PredictBody(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    patient_id: str = Field(min_length=1, max_length=20)
    symptoms: List[Annotated[str, Field(min_length=1, max_length=100)]] = Field(
        min_length=1,
        max_length=132,
    )
    notes: Optional[str] = Field(default=None, max_length=2000)

class FeedbackBody(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    diagnosis_id: int = Field(ge=1)
    confirmed_disease: str = Field(min_length=1, max_length=100)
    is_correct: bool

class AlertStatusBody(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    response_status: str = Field(min_length=1, max_length=30)

class DetectBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    year: int = Field(ge=1900, le=2100)
    month: int = Field(ge=1, le=12)
    day: Optional[int] = Field(default=None, ge=1, le=31)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _user_dict(u: User) -> dict:
    return {
        "id": u.id, "username": u.username, "full_name": u.full_name,
        "role": u.role, "facility": u.facility, "county": u.county, "title": u.title,
    }


def _gen_patient_id() -> str:
    year   = date.today().year
    suffix = "".join(random.choices(string.digits, k=4))
    return f"PT-{year}-{suffix}"


def _patient_dict(p: Patient) -> dict:
    return {
        "patient_id": p.patient_id, "full_name": p.full_name, "age": p.age,
        "gender": p.gender, "county": p.county, "sub_county": p.sub_county,
        "chief_complaint": p.chief_complaint, "visit_date": str(p.visit_date),
        "registered_at": str(p.registered_at),
    }


def _diag_dict(d: Diagnosis) -> dict:
    return {
        "id": d.id, "patient_id": d.patient_id, "symptoms": d.symptoms,
        "predicted_disease": d.predicted_disease, "confidence": d.confidence,
        "top_predictions": d.top_predictions, "notes": d.notes,
        "is_confirmed": d.is_confirmed, "confirmed_disease": d.confirmed_disease,
        "feedback_submitted": d.feedback_submitted, "diagnosed_at": str(d.diagnosed_at),
    }


def _alert_dict(a: OutbreakAlert) -> dict:
    return {
        "id": a.id, "county": a.county, "disease": a.disease,
        "risk_level": a.risk_level, "actual_cases": a.actual_cases,
        "baseline": a.baseline, "pct_above": a.pct_above,
        "alert_message": a.alert_message, "month": a.month, "year": a.year,
        "response_status": a.response_status, "created_at": str(a.created_at),
    }


# ══════════════════════════════════════════════════════════════════════════════
# AUTH
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/api/auth/login", summary="OAuth2 form login")
async def login_form(
    form: OAuth2PasswordRequestForm = Depends(),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(User).where(User.username == form.username))
    user   = result.scalar_one_or_none()
    if (
        not user
        or not user.is_active
        or len(form.password.encode("utf-8")) > 72
        or not verify_password(form.password, user.password_hash)
    ):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid credentials")
    token = create_access_token({"sub": user.username})
    return {"access_token": token, "token_type": "bearer", "user": _user_dict(user)}


@app.post("/api/auth/login/json", summary="JSON login for React frontend")
async def login_json(body: LoginJSON, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(User).where(User.username == body.username))
    user   = result.scalar_one_or_none()
    if not user or not user.is_active or not verify_password(body.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid credentials")
    token = create_access_token({"sub": user.username})
    return {"access_token": token, "token_type": "bearer", "user": _user_dict(user)}


@app.get("/api/auth/me")
async def me(current_user: User = Depends(get_current_user)):
    return _user_dict(current_user)


# ══════════════════════════════════════════════════════════════════════════════
# PATIENTS
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/api/patients/register")
async def register_patient(
    body: PatientRegisterBody,
    current_user: User = Depends(require_role("nurse", "doctor")),
    db: AsyncSession = Depends(get_db),
):
    # Generate unique patient ID
    patient_id = _gen_patient_id()
    while (await db.execute(select(Patient).where(Patient.patient_id == patient_id))).scalar_one_or_none():
        patient_id = _gen_patient_id()

    patient = Patient(
        patient_id=patient_id, full_name=body.full_name, age=body.age,
        gender=body.gender, county=body.county, sub_county=body.sub_county,
        chief_complaint=body.chief_complaint,
        visit_date=body.visit_date,
        registered_by=current_user.id,
    )
    db.add(patient)
    await db.commit()
    await db.refresh(patient)
    return {
        "message": "Patient registered successfully",
        "patient_id": patient_id,
        "patient": _patient_dict(patient),
    }


@app.get("/api/patients/search")
async def search_patients(
    q:      Optional[str] = Query(default=None, max_length=100),
    county: Optional[str] = Query(default=None, max_length=50),
    skip:   int = Query(default=0, ge=0),
    limit:  int = Query(default=50, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    query = select(Patient)
    if q:
        query = query.where(
            or_(
                Patient.patient_id.ilike(f"%{q}%"),
                Patient.full_name.ilike(f"%{q}%"),
            )
        )
    if county:
        query = query.where(Patient.county == county)
    query  = query.order_by(Patient.registered_at.desc()).offset(skip).limit(limit)
    result = await db.execute(query)
    return [_patient_dict(p) for p in result.scalars().all()]


@app.get("/api/patients/{patient_id}")
async def get_patient(
    patient_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    patient = (await db.execute(select(Patient).where(Patient.patient_id == patient_id))).scalar_one_or_none()
    if not patient:
        raise HTTPException(404, "Patient not found")

    diagnoses = (await db.execute(
        select(Diagnosis).where(Diagnosis.patient_id == patient_id)
        .order_by(Diagnosis.diagnosed_at.desc())
    )).scalars().all()

    return {
        "patient":   _patient_dict(patient),
        "diagnoses": [_diag_dict(d) for d in diagnoses],
    }


@app.get("/api/patients/{patient_id}/history")
async def patient_history(
    patient_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    patient = (await db.execute(select(Patient).where(Patient.patient_id == patient_id))).scalar_one_or_none()
    if not patient:
        raise HTTPException(404, "Patient not found")

    diagnoses = (await db.execute(
        select(Diagnosis).where(Diagnosis.patient_id == patient_id)
        .order_by(Diagnosis.diagnosed_at.desc())
    )).scalars().all()

    return {
        "patient_id": patient_id,
        "full_name":  patient.full_name,
        "diagnoses":  [_diag_dict(d) for d in diagnoses],
    }


# ══════════════════════════════════════════════════════════════════════════════
# ML PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/symptoms")
async def get_symptoms(current_user: User = Depends(get_current_user)):
    """Return all 132 model symptoms formatted for a searchable dropdown."""
    raw = ml.get_symptom_list()
    return {
        "symptoms": [
            {"value": s, "label": s.replace("_", " ").replace("  ", " ").title()}
            for s in raw
        ],
        "total": len(raw),
    }


@app.post("/api/predict/disease")
async def predict_disease(
    body: PredictBody,
    current_user: User = Depends(require_role("doctor")),
    db: AsyncSession = Depends(get_db),
):
    """
    Call the Random Forest model with the selected symptoms.
    Returns top-3 disease predictions with confidence percentages.
    Saves diagnosis to database.
    """
    if not body.symptoms:
        raise HTTPException(400, "At least one symptom is required")

    # Verify patient exists
    patient = (await db.execute(select(Patient).where(Patient.patient_id == body.patient_id))).scalar_one_or_none()
    if not patient:
        raise HTTPException(404, "Patient not found")

    # Call the actual Random Forest model
    try:
        predictions = ml.predict_disease(body.symptoms)
    except RuntimeError as exc:
        raise HTTPException(503, f"ML model unavailable: {exc}")
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    # Persist diagnosis
    top = predictions[0]
    diagnosis = Diagnosis(
        patient_id=body.patient_id,
        diagnosed_by=current_user.id,
        symptoms=body.symptoms,
        predicted_disease=top["disease"],
        confidence=top["confidence"],
        top_predictions=predictions,
        notes=body.notes,
    )
    db.add(diagnosis)
    await db.commit()
    await db.refresh(diagnosis)

    # Check if this county/disease has an active outbreak alert
    alert = (await db.execute(
        select(OutbreakAlert).where(
            and_(
                OutbreakAlert.county == patient.county,
                OutbreakAlert.disease == top["disease"],
                OutbreakAlert.risk_level.in_(["WARNING", "HIGH", "CRITICAL"]),
            )
        ).order_by(OutbreakAlert.created_at.desc())
    )).scalar_one_or_none()

    return {
        "diagnosis_id":   diagnosis.id,
        "patient_id":     body.patient_id,
        "patient_county": patient.county,
        "predictions":    predictions,
        "symptoms_used":  body.symptoms,
        "outbreak_alert": _alert_dict(alert) if alert else {"active": False},
    }


@app.post("/api/feedback/diagnosis")
async def feedback(
    body: FeedbackBody,
    current_user: User = Depends(require_role("doctor")),
    db: AsyncSession = Depends(get_db),
):
    diag = (await db.execute(select(Diagnosis).where(Diagnosis.id == body.diagnosis_id))).scalar_one_or_none()
    if not diag:
        raise HTTPException(404, "Diagnosis not found")
    diag.is_confirmed        = body.is_correct
    diag.confirmed_disease   = body.confirmed_disease
    diag.feedback_submitted  = True
    await db.commit()
    return {"message": "Feedback recorded", "diagnosis_id": body.diagnosis_id}


# ══════════════════════════════════════════════════════════════════════════════
# OUTBREAK ALERTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/outbreak/reports")
async def outbreak_reports(
    county:     Optional[str] = None,
    disease:    Optional[str] = None,
    risk_level: Optional[str] = None,
    year:       Optional[int] = None,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    query   = select(OutbreakAlert)
    filters = []
    if county:     filters.append(OutbreakAlert.county     == county)
    if disease:    filters.append(OutbreakAlert.disease    == disease)
    if risk_level: filters.append(OutbreakAlert.risk_level == risk_level)
    if year:       filters.append(OutbreakAlert.year       == year)
    if filters:
        query = query.where(and_(*filters))
    query  = query.order_by(OutbreakAlert.created_at.desc())
    result = await db.execute(query)
    return [_alert_dict(a) for a in result.scalars().all()]


@app.post("/api/outbreak/detect")
async def detect_outbreaks(
    body: DetectBody,
    current_user: User = Depends(require_role("doctor", "official")),
    db: AsyncSession = Depends(get_db),
):
    """
    Run the alert engine: pull historical case counts for year/month,
    compare against Prophet baselines, fire alerts where thresholds exceeded.
    """
    days_in_month = calendar.monthrange(body.year, body.month)[1]
    if body.day is not None:
        day = body.day
        if day > days_in_month:
            raise HTTPException(
                status_code=422,
                detail=f"Day must be between 1 and {days_in_month} for the selected month.",
            )
    elif (body.year, body.month) == (date.today().year, date.today().month):
        day = date.today().day
    else:
        day = days_in_month

    hist = (await db.execute(
        select(HistoricalCase).where(
            and_(HistoricalCase.year == body.year, HistoricalCase.month == body.month)
        )
    )).scalars().all()

    case_counts = {(h.county, h.disease): h.case_count for h in hist}
    alerts      = ml.detect_outbreaks(case_counts, body.year, body.month, day)

    # Upsert new alerts
    new_count = 0
    for alert in alerts:
        exists = (await db.execute(
            select(OutbreakAlert).where(
                and_(
                    OutbreakAlert.county  == alert["county"],
                    OutbreakAlert.disease == alert["disease"],
                    OutbreakAlert.year    == body.year,
                    OutbreakAlert.month   == body.month,
                )
            )
        )).scalar_one_or_none()
        if exists is None:
            db.add(OutbreakAlert(
                county=alert["county"], disease=alert["disease"],
                risk_level=alert["risk_level"], actual_cases=alert["actual_cases"],
                baseline=alert["baseline"], pct_above=alert["pct_above"],
                alert_message=alert["alert_message"],
                month=body.month, year=body.year,
            ))
            new_count += 1

    await db.commit()
    return {"alerts_detected": len(alerts), "new_alerts_saved": new_count, "alerts": alerts}


@app.patch("/api/outbreak/{alert_id}/status")
async def update_status(
    alert_id: int,
    body: AlertStatusBody,
    current_user: User = Depends(require_role("official")),
    db: AsyncSession = Depends(get_db),
):
    alert = (await db.execute(select(OutbreakAlert).where(OutbreakAlert.id == alert_id))).scalar_one_or_none()
    if not alert:
        raise HTTPException(404, "Alert not found")
    alert.response_status = body.response_status
    await db.commit()
    return {"message": "Status updated", "alert_id": alert_id, "response_status": body.response_status}


# ══════════════════════════════════════════════════════════════════════════════
# CASE REPORTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/cases/reports")
async def case_reports(
    county:    Optional[str] = Query(default=None, max_length=50),
    disease:   Optional[str] = Query(default=None, max_length=100),
    year_from: int = Query(default=2019, ge=1900, le=2100),
    year_to:   int = Query(default=2026, ge=1900, le=2100),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if year_from > year_to:
        raise HTTPException(
            status_code=422,
            detail="year_from must be less than or equal to year_to.",
        )
    query = select(HistoricalCase).where(
        and_(HistoricalCase.year >= year_from, HistoricalCase.year <= year_to)
    )
    if county:  query = query.where(HistoricalCase.county  == county)
    if disease: query = query.where(HistoricalCase.disease == disease)
    result = await db.execute(query.order_by(HistoricalCase.year, HistoricalCase.month))
    cases  = result.scalars().all()
    return [{"year": c.year, "month": c.month, "county": c.county,
             "disease": c.disease, "case_count": c.case_count} for c in cases]


@app.get("/api/cases/summary")
async def case_summary(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """KPI totals for the official national overview dashboard."""
    total = (await db.execute(select(func.sum(HistoricalCase.case_count)))).scalar() or 0

    by_disease = (await db.execute(
        select(HistoricalCase.disease, func.sum(HistoricalCase.case_count).label("total"))
        .group_by(HistoricalCase.disease)
        .order_by(func.sum(HistoricalCase.case_count).desc())
    )).all()

    by_county = (await db.execute(
        select(HistoricalCase.county, func.sum(HistoricalCase.case_count).label("total"))
        .group_by(HistoricalCase.county)
        .order_by(func.sum(HistoricalCase.case_count).desc())
        .limit(10)
    )).all()

    active_alerts = (await db.execute(
        select(func.count(OutbreakAlert.id))
        .where(OutbreakAlert.risk_level.in_(["HIGH", "CRITICAL"]))
    )).scalar() or 0

    total_patients = (await db.execute(select(func.count(Patient.id)))).scalar() or 0

    return {
        "total_cases":             int(total),
        "active_high_alerts":      int(active_alerts),
        "total_patients":          int(total_patients),
        "by_disease": [{"disease": d, "total": int(t)} for d, t in by_disease],
        "hotspot_counties": [{"county": c, "total": int(t)} for c, t in by_county],
    }


# ══════════════════════════════════════════════════════════════════════════════
# FACILITY
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/facility/stock")
async def facility_stock(
    facility: Optional[str] = None,
    disease:  Optional[str] = None,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    query = select(FacilityStock)
    if facility: query = query.where(FacilityStock.facility_name == facility)
    if disease:  query = query.where(FacilityStock.disease       == disease)
    result = await db.execute(query)
    stocks = result.scalars().all()
    return [{
        "id": s.id, "facility_name": s.facility_name, "county": s.county,
        "item_name": s.item_name, "item_type": s.item_type,
        "quantity": s.quantity, "disease": s.disease,
    } for s in stocks]


@app.get("/api/facility/nearest")
async def nearest_facilities(
    facility: str,
    disease:  Optional[str] = None,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    distances = (await db.execute(
        select(FacilityDistance)
        .where(FacilityDistance.from_facility == facility)
        .order_by(FacilityDistance.distance_km)
    )).scalars().all()

    results = []
    for d in distances[:3]:
        stock_q = select(FacilityStock).where(FacilityStock.facility_name == d.to_facility)
        if disease:
            stock_q = stock_q.where(FacilityStock.disease == disease)
        stocks = (await db.execute(stock_q)).scalars().all()
        results.append({
            "facility":      d.to_facility,
            "distance_km":   d.distance_km,
            "contact_phone": d.contact_phone,
            "address":       d.address,
            "stock": [{"item_name": s.item_name, "quantity": s.quantity,
                        "item_type": s.item_type, "disease": s.disease} for s in stocks],
        })
    return results


# ══════════════════════════════════════════════════════════════════════════════
# PRESCRIPTIVE
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/prescribe/doctor")
async def prescribe_doctor(
    county:  str,
    disease: str,
    current_user: User = Depends(require_role("doctor", "official")),
    db: AsyncSession = Depends(get_db),
):
    """
    Clinical decision support for doctor:
    • Active outbreak context
    • Recommended tests + medications + availability at facility
    • Nearest facilities with stock if insufficient
    • Clinical guidelines
    """
    # Current outbreak alert
    alert = (await db.execute(
        select(OutbreakAlert)
        .where(and_(OutbreakAlert.county == county, OutbreakAlert.disease == disease))
        .order_by(OutbreakAlert.created_at.desc())
    )).scalar_one_or_none()

    # Facility stock
    facility = current_user.facility or "Kenyatta National Hospital"
    stocks   = (await db.execute(
        select(FacilityStock)
        .where(and_(FacilityStock.facility_name == facility, FacilityStock.disease == disease))
    )).scalars().all()
    stock_map = {s.item_name: s.quantity for s in stocks}

    # Build stock-check list against resource requirements
    reqs = ml.RESOURCE_REQUIREMENTS.get(disease, {})
    stock_status = []
    for _key, spec in reqs.items():
        item       = spec["name"]
        current_q  = stock_map.get(item, 0)
        actual_c   = alert.actual_cases if alert else 0
        needed     = int(actual_c * spec["per_case"]) if "per_case" in spec else 0
        stock_status.append({
            "item_name":        item,
            "item_type":        _key,
            "current_stock":    current_q,
            "estimated_needed": needed,
            "sufficient":       current_q >= needed if needed > 0 else True,
        })

    # Nearest facilities if any item is insufficient
    insufficient = [s for s in stock_status if not s["sufficient"]]
    nearest      = []
    if insufficient:
        dists = (await db.execute(
            select(FacilityDistance)
            .where(FacilityDistance.from_facility == facility)
            .order_by(FacilityDistance.distance_km)
        )).scalars().all()
        for d in dists[:3]:
            near_stocks = (await db.execute(
                select(FacilityStock)
                .where(and_(FacilityStock.facility_name == d.to_facility,
                            FacilityStock.disease == disease))
            )).scalars().all()
            nearest.append({
                "facility":      d.to_facility,
                "distance_km":   d.distance_km,
                "contact_phone": d.contact_phone,
                "address":       d.address,
                "stock": [{"item_name": s.item_name, "quantity": s.quantity} for s in near_stocks],
            })

    return {
        "county":  county,
        "disease": disease,
        "current_facility":   facility,
        "outbreak_alert":     _alert_dict(alert) if alert else {"active": False, "risk_level": None},
        "facility_stock":     stock_status,
        "insufficient_items": insufficient,
        "nearest_facilities": nearest,
        "clinical_guidelines":ml.CLINICAL_GUIDELINES.get(disease, {}),
    }


@app.get("/api/prescribe/official")
async def prescribe_official(
    current_user: User = Depends(require_role("official")),
    db: AsyncSession = Depends(get_db),
):
    """
    Generate prioritised outbreak response plans for all active alerts.
    Uses prescriptive engine from step7_prescriptive_engine.py.
    """
    alerts = (await db.execute(
        select(OutbreakAlert)
        .where(OutbreakAlert.risk_level.in_(["WATCH", "WARNING", "HIGH", "CRITICAL"]))
        .order_by(OutbreakAlert.created_at.desc())
    )).scalars().all()

    prescriptions = []
    for a in alerts:
        rx = ml.generate_prescription({
            "county":       a.county,
            "disease":      a.disease,
            "risk_level":   a.risk_level,
            "actual_cases": a.actual_cases,
            "pct_above":    a.pct_above,
        })
        rx["alert_id"]       = a.id
        rx["response_status"]= a.response_status
        prescriptions.append(rx)

    prescriptions.sort(key=lambda x: x["priority_score"], reverse=True)
    total_kes = sum(p["total_cost_kes"] for p in prescriptions)

    return {
        "prescriptions":    prescriptions,
        "total_budget_kes": total_kes,
        "total_budget_usd": round(total_kes / 130, 0),
        "total_outbreaks":  len(prescriptions),
    }


@app.get("/api/prescribe/message-template/{alert_id}")
async def message_template(
    alert_id: int,
    current_user: User = Depends(require_role("official")),
    db: AsyncSession = Depends(get_db),
):
    alert = (await db.execute(select(OutbreakAlert).where(OutbreakAlert.id == alert_id))).scalar_one_or_none()
    if not alert:
        raise HTTPException(404, "Alert not found")

    template = (
        f"SENTINEL ALERT — {alert.risk_level} RISK\n\n"
        f"To:   County Health Officer, {alert.county} County\n"
        f"From: {current_user.full_name} ({current_user.title})\n"
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"Re:   {alert.disease} Outbreak Alert — {alert.county} County\n\n"
        f"SENTINEL has detected a {alert.risk_level} risk outbreak of {alert.disease} "
        f"in {alert.county} County.\n\n"
        f"Current status:\n"
        f"  • Confirmed cases: {alert.actual_cases:,}\n"
        f"  • Expected baseline: {alert.baseline:.0f}\n"
        f"  • Percent above baseline: +{alert.pct_above:.0f}%\n"
        f"  • Risk level: {alert.risk_level}\n\n"
        f"Immediate action is required. Please mobilize county response resources "
        f"and submit a situation report within 24 hours to the National Disease "
        f"Surveillance Centre.\n\n"
        f"Reference: SENTINEL Alert ID #{alert.id}\n"
    )

    return {
        "template": template,
        "alert":    _alert_dict(alert),
        "from_user":_user_dict(current_user),
    }


# ══════════════════════════════════════════════════════════════════════════════
# HEALTH CHECK
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/health")
async def health():
    return {
        "status": "healthy",
        "models_loaded": ml.get_model_status()["disease_classifier"] == "loaded",
        "symptoms_count": len(ml.get_symptom_list()),
        "prototype_only": True,
        "model_status": ml.get_model_status(),
        "timestamp": datetime.now().astimezone().isoformat(),
    }
