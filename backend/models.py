from sqlalchemy import (
    Column, Integer, String, Float, Boolean, Text,
    ForeignKey, Date, DateTime, ARRAY,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func
from database import Base


class User(Base):
    __tablename__ = "users"

    id           = Column(Integer, primary_key=True, index=True)
    username     = Column(String(50), unique=True, nullable=False, index=True)
    password_hash= Column(String(255), nullable=False)
    full_name    = Column(String(100), nullable=False)
    role         = Column(String(20), nullable=False)   # nurse | doctor | official
    facility     = Column(String(100))
    county       = Column(String(50))
    title        = Column(String(50))
    is_active    = Column(Boolean, default=True)
    created_at   = Column(DateTime, server_default=func.now())


class Patient(Base):
    __tablename__ = "patients"

    id              = Column(Integer, primary_key=True, index=True)
    patient_id      = Column(String(20), unique=True, nullable=False, index=True)
    full_name       = Column(String(100), nullable=False)
    age             = Column(Integer, nullable=False)
    gender          = Column(String(10), nullable=False)
    county          = Column(String(50), nullable=False, index=True)
    sub_county      = Column(String(50))
    registered_by   = Column(Integer, ForeignKey("users.id"))
    registered_at   = Column(DateTime, server_default=func.now())
    chief_complaint = Column(Text)
    visit_date      = Column(Date, nullable=False)


class Diagnosis(Base):
    __tablename__ = "diagnoses"

    id                  = Column(Integer, primary_key=True, index=True)
    patient_id          = Column(String(20), ForeignKey("patients.patient_id"), index=True)
    diagnosed_by        = Column(Integer, ForeignKey("users.id"))
    symptoms            = Column(ARRAY(String))
    predicted_disease   = Column(String(100), nullable=False)
    confidence          = Column(Float, nullable=False)
    top_predictions     = Column(JSONB, nullable=False)
    notes               = Column(Text)
    is_confirmed        = Column(Boolean, default=False)
    confirmed_disease   = Column(String(100))
    feedback_submitted  = Column(Boolean, default=False)
    diagnosed_at        = Column(DateTime, server_default=func.now())


class HistoricalCase(Base):
    __tablename__ = "historical_cases"

    id          = Column(Integer, primary_key=True, index=True)
    year        = Column(Integer, nullable=False)
    month       = Column(Integer, nullable=False)
    county      = Column(String(50), nullable=False, index=True)
    disease     = Column(String(100), nullable=False, index=True)
    case_count  = Column(Integer, default=0)


class FacilityStock(Base):
    __tablename__ = "facility_stock"

    id            = Column(Integer, primary_key=True, index=True)
    facility_name = Column(String(100), nullable=False, index=True)
    county        = Column(String(50), nullable=False)
    item_name     = Column(String(100), nullable=False)
    item_type     = Column(String(50), nullable=False)
    quantity      = Column(Integer, default=0)
    disease       = Column(String(100))
    last_updated  = Column(DateTime, server_default=func.now())


class FacilityDistance(Base):
    __tablename__ = "facility_distances"

    id            = Column(Integer, primary_key=True, index=True)
    from_facility = Column(String(100), nullable=False, index=True)
    to_facility   = Column(String(100), nullable=False)
    distance_km   = Column(Float, nullable=False)
    contact_phone = Column(String(20))
    address       = Column(Text)


class OutbreakAlert(Base):
    __tablename__ = "outbreak_alerts"

    id              = Column(Integer, primary_key=True, index=True)
    county          = Column(String(50), nullable=False, index=True)
    disease         = Column(String(100), nullable=False)
    risk_level      = Column(String(20), nullable=False, index=True)
    actual_cases    = Column(Integer, nullable=False)
    baseline        = Column(Float, nullable=False)
    pct_above       = Column(Float, nullable=False)
    alert_message   = Column(Text)
    month           = Column(Integer, nullable=False)
    year            = Column(Integer, nullable=False)
    response_status = Column(String(30), default="pending")
    created_at      = Column(DateTime, server_default=func.now())
    updated_at      = Column(DateTime, server_default=func.now(), onupdate=func.now())


class CountyNeighbour(Base):
    __tablename__ = "county_neighbours"

    id        = Column(Integer, primary_key=True, index=True)
    county    = Column(String(50), nullable=False, index=True)
    neighbour = Column(String(50), nullable=False)
