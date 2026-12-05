# SENTINEL — Disease Surveillance and Outbreak Prediction

[![Tests](https://github.com/Fiyametarose/SENTINEL-Outbreak-Prediction/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Fiyametarose/SENTINEL-Outbreak-Prediction/actions/workflows/tests.yml)

SENTINEL is an academic research prototype exploring disease classification,
monthly case forecasting, outbreak alerting, and resource-planning workflows.
It is **not** a clinically validated diagnostic tool or an operational public
health surveillance service.

## What is included

- FastAPI endpoints backed by PostgreSQL and SQLAlchemy.
- JWT authentication and nurse, doctor, and official roles.
- A Random Forest inference adapter expecting 132 symptom features and 44
  disease classes.
- Optional Prophet forecast-model integration.
- Four rule-based alert levels (`WATCH`, `WARNING`, `HIGH`, and `CRITICAL`).
- Illustrative resource-allocation and neighbouring-county heuristics.

The supplied source archive included model pickle files, but no training-data
provenance, redistribution terms, or reproducible evaluation results. Those
artifacts are not committed. See [`models/README.md`](models/README.md) before
providing locally obtained models.

## Repository layout

```text
backend/
  auth.py             Password hashing, JWTs, and role checks
  config.py           Required secrets and runtime configuration
  create_user.py      Interactive account creation
  database.py         Async SQLAlchemy engine and initialization
  main.py             FastAPI application and routes
  ml_integration.py   Model adapters and demonstration heuristics
  models.py           PostgreSQL ORM models
  requirements.txt    Runtime dependencies
models/
  README.md           Model artifact provenance and safety notes
docker-compose.yml    Local PostgreSQL and API services
```

No patient records, demo accounts, or epidemiological dataset are seeded at
startup. The application creates its database tables automatically.

## Architecture

```mermaid
flowchart LR
    Client[API client] --> API[FastAPI routes]
    API --> Schemas[Pydantic validation]
    API --> Auth[JWT authentication and role checks]
    API --> ORM[Async SQLAlchemy]
    ORM --> DB[(PostgreSQL)]
    API --> Classifier[Random Forest inference adapter]
    Classifier --> Artifacts[Trusted local model artifacts]
    API --> Outbreak[Outbreak detection]
    Outbreak --> Prophet[Optional Prophet baseline]
    Outbreak --> Fallback[Illustrative fallback estimate]
    Prophet --> Alerts[Rule-based demonstration alerts]
    Fallback --> Alerts
```

## My contribution

I hardened the API's authentication, role checks, request validation, and
model-availability behavior; added focused regression tests; and documented
local deployment and data/model limitations. The disease classifier itself
requires separately obtained, trusted artifacts. No model-training dataset or
verified predictive-performance results are included.

## Run locally with Docker

Requirements: Docker Compose.

1. Copy `.env.example` to `.env`.
2. Replace both placeholders with independent, random values. For example,
   generate URL-safe values with `python -c "import secrets; print(secrets.token_hex(32))"`.
   Use one value for `POSTGRES_PASSWORD` and the other for `SECRET_KEY`.
3. Start the services:

   ```sh
   docker compose up --build
   ```

The API is available at `http://localhost:8000`; interactive API documentation
is at `http://localhost:8000/docs`. Both services bind to loopback for local
development. Do not expose this prototype directly to the public internet.

Create the first account interactively (the password is not passed on the
command line):

```sh
docker compose exec backend python create_user.py --username researcher --full-name "Research User" --role official
```

`--role` must be `nurse`, `doctor`, or `official`. Optional `--facility` and
`--county` values can also be supplied. The `SECRET_KEY` and database URL must
be configured before starting the application. Account passwords must contain
12 to 72 UTF-8 bytes.

## Run without Docker

Use Python 3.11 and a running PostgreSQL instance. Install dependencies from
the repository root:

```sh
python -m venv .venv
# Activate the virtual environment, then:
python -m pip install -r backend/requirements.txt
```

Set `DATABASE_URL` to a PostgreSQL `asyncpg` URL and `SECRET_KEY` to a random
value of at least 32 characters. `MODEL_DIR` is optional and defaults to the
repository's `models/` directory. Start the API from `backend/`:

```sh
python -m uvicorn main:app --reload --port 8000
```

Create users from another terminal in `backend/`:

```sh
python create_user.py --username researcher --full-name "Research User" --role official
```

The password is requested interactively. Do not use real patient information
or production credentials in a research/demo deployment.

## Model and forecast behavior

The classifier and symptom vocabulary must be supplied as trusted local
artifacts named `random_forest_model.pkl` and `symptom_columns.pkl`. The
optional `prophet_models.pkl` enables the Prophet forecast path. The health
endpoint reports model availability; classification returns an explicit
service-unavailable response when its artifacts are missing.

**Only load pickle/joblib files from sources you trust.** Deserializing an
untrusted model file can execute arbitrary code. Model availability does not
establish that a model is accurate, licensed, or suitable for health use.

If a matching Prophet forecast is unavailable, the prototype uses a
hard-coded, illustrative statistical estimate. The estimate's population,
prevalence, and seasonality assumptions have not been verified against
epidemiological records. Alert thresholds and resource calculations are
demonstrations, not operational recommendations.

## API overview

- `POST /api/auth/login` or `POST /api/auth/login/json` — authenticate.
- `GET /api/auth/me` — current account.
- `POST /api/patients/register`, `GET /api/patients/search`,
  `GET /api/patients/{patient_id}` — patient workflows.
- `GET /api/symptoms`, `POST /api/predict/disease` — symptom vocabulary and
  classifier inference (requires authorized local model artifacts).
- `POST /api/feedback/diagnosis` — record clinician feedback.
- `GET /api/cases/reports`, `GET /api/cases/summary` — aggregate case reports.
- `POST /api/outbreak/detect`, `GET /api/outbreak/reports`,
  `PATCH /api/outbreak/{alert_id}/status` — demonstration alert workflow.
- `GET /api/facility/stock`, `GET /api/facility/nearest` — inventory views.
- `GET /api/prescribe/doctor`, `GET /api/prescribe/official` — illustrative
  resource-planning outputs.
- `GET /api/health` — application and model availability status.

All protected routes require a bearer token. Role checks are enforced for
patient registration, predictions, outbreak detection, and official updates.
The API is not a substitute for clinical assessment, laboratory confirmation,
or public health authority guidance.

## Validation and tests

Install development dependencies and run the focused test suite:

```sh
python -m pip install -r requirements-dev.txt
python -m pytest
```

Compose configuration can be checked with:

```sh
docker compose --env-file .env.example config
```

## Data, results, and licensing

No real epidemiological dataset, patient database, model-training script, or
evaluation report was present in the supplied bundle. No accuracy, BLEU,
forecasting, or clinical-performance metrics are claimed. Any future data
imports must have verified provenance, permission, and privacy protections;
label demonstration data separately from real surveillance records.

### Dataset source assessment

No candidate was imported because the reviewed public sources do not fit the
existing feature, label, time, and geography requirements:

- The public
  [132-symptom disease dataset](https://github.com/Faizansa2000/DiseasePredictionML)
  describes 42 disease labels rather than SENTINEL's 44. Its repository has no
  detected license, so neither its data provenance nor redistribution rights
  are established.
- The Kenya Ministry of Health's
  [malaria cases per 100,000 people](https://data.humdata.org/dataset/dae1bcde-0238-43d5-ab16-e0726e4ecaa5)
  is listed as CC0 on HDX, but the resource describes a May 2013 county-level
  snapshot for malaria—not a monthly multi-year case series for the existing
  disease/county forecast interface.
- WHO
  [FluNet](https://www.who.int/tools/flunet) provides public weekly,
  country-level influenza-virus detections. Those are not monthly county-level
  case counts and do not cover the prototype's disease labels.
- HDX's
  [WHO Kenya health indicators](https://data.humdata.org/dataset/b239ef6c-910d-4347-ba87-2d21a23f03fa)
  are annual aggregates, not county-month case records; HDX lists CC BY-NC-SA
  3.0 IGO terms.

These are source-fit findings, not model evaluations. No dataset or model
architecture change was made; pursue a Kenya-authorized, appropriately licensed
monthly source and a verified 44-class symptom corpus before implementation.

The repository was supplied without a project license or third-party artifact
licenses. No license is asserted for the supplied model files, which are
excluded pending provenance and redistribution review. Review third-party
dependency licenses and applicable data/model terms before any redistribution
or deployment.

## Development provenance

This repository was initialized from the reviewed source at original commit `b7a8441b6ef71ebbe069f7d9d9f790b7c1ca2e90`. The original history records GitHub Copilot assistance. Dataset attribution, licensing, and evaluation limitations are preserved.
