-- ============================================================
-- SENTINEL Disease Surveillance System — PostgreSQL Schema
-- ============================================================

-- Users & Auth
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(50) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    full_name VARCHAR(100) NOT NULL,
    role VARCHAR(20) NOT NULL CHECK (role IN ('nurse', 'doctor', 'official')),
    facility VARCHAR(100),
    county VARCHAR(50),
    title VARCHAR(50),
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Patients
CREATE TABLE IF NOT EXISTS patients (
    id SERIAL PRIMARY KEY,
    patient_id VARCHAR(20) UNIQUE NOT NULL,
    full_name VARCHAR(100) NOT NULL,
    age INTEGER NOT NULL,
    gender VARCHAR(10) NOT NULL,
    county VARCHAR(50) NOT NULL,
    sub_county VARCHAR(50),
    registered_by INTEGER REFERENCES users(id),
    registered_at TIMESTAMP DEFAULT NOW(),
    chief_complaint TEXT,
    visit_date DATE NOT NULL
);

-- Diagnoses
CREATE TABLE IF NOT EXISTS diagnoses (
    id SERIAL PRIMARY KEY,
    patient_id VARCHAR(20) REFERENCES patients(patient_id),
    diagnosed_by INTEGER REFERENCES users(id),
    symptoms TEXT[] NOT NULL,
    predicted_disease VARCHAR(100) NOT NULL,
    confidence REAL NOT NULL,
    top_predictions JSONB NOT NULL,
    notes TEXT,
    is_confirmed BOOLEAN DEFAULT FALSE,
    confirmed_disease VARCHAR(100),
    feedback_submitted BOOLEAN DEFAULT FALSE,
    diagnosed_at TIMESTAMP DEFAULT NOW()
);

-- Historical Cases (aggregated, 2019-2025)
CREATE TABLE IF NOT EXISTS historical_cases (
    id SERIAL PRIMARY KEY,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    county VARCHAR(50) NOT NULL,
    disease VARCHAR(100) NOT NULL,
    case_count INTEGER NOT NULL DEFAULT 0,
    UNIQUE(year, month, county, disease)
);

-- Facility Stock
CREATE TABLE IF NOT EXISTS facility_stock (
    id SERIAL PRIMARY KEY,
    facility_name VARCHAR(100) NOT NULL,
    county VARCHAR(50) NOT NULL,
    item_name VARCHAR(100) NOT NULL,
    item_type VARCHAR(50) NOT NULL,
    quantity INTEGER NOT NULL DEFAULT 0,
    disease VARCHAR(100),
    last_updated TIMESTAMP DEFAULT NOW()
);

-- Facility Distances
CREATE TABLE IF NOT EXISTS facility_distances (
    id SERIAL PRIMARY KEY,
    from_facility VARCHAR(100) NOT NULL,
    to_facility VARCHAR(100) NOT NULL,
    distance_km REAL NOT NULL,
    contact_phone VARCHAR(20),
    address TEXT
);

-- Outbreak Alerts
CREATE TABLE IF NOT EXISTS outbreak_alerts (
    id SERIAL PRIMARY KEY,
    county VARCHAR(50) NOT NULL,
    disease VARCHAR(100) NOT NULL,
    risk_level VARCHAR(20) NOT NULL CHECK (risk_level IN ('WATCH','WARNING','HIGH','CRITICAL')),
    actual_cases INTEGER NOT NULL,
    baseline REAL NOT NULL,
    pct_above REAL NOT NULL,
    alert_message TEXT,
    month INTEGER NOT NULL,
    year INTEGER NOT NULL,
    response_status VARCHAR(30) DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- County Neighbours
CREATE TABLE IF NOT EXISTS county_neighbours (
    id SERIAL PRIMARY KEY,
    county VARCHAR(50) NOT NULL,
    neighbour VARCHAR(50) NOT NULL
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_patients_county ON patients(county);
CREATE INDEX IF NOT EXISTS idx_patients_name ON patients(full_name);
CREATE INDEX IF NOT EXISTS idx_diagnoses_patient ON diagnoses(patient_id);
CREATE INDEX IF NOT EXISTS idx_historical_county_disease ON historical_cases(county, disease);
CREATE INDEX IF NOT EXISTS idx_alerts_county ON outbreak_alerts(county);
CREATE INDEX IF NOT EXISTS idx_alerts_risk ON outbreak_alerts(risk_level);
