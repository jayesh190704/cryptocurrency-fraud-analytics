# ChainTrace — Cloud-Based Cryptocurrency Fraud Chain Tracing and Visualization Using Graph Analytics

An MSc IT final-year research project: a **working**, cloud-ready cryptocurrency fraud
investigation platform. It ingests real blockchain datasets, builds transaction graphs,
performs multi-hop tracing, scores records with a trained machine-learning model,
supports a full investigation workflow, and produces downloadable investigation reports.

It is **not** a static dashboard or a UI-only prototype. Every number shown in the
interface is produced by a real backend process reading real stored rows.

> **Ethical disclaimer.** Model outputs and graph-based inferences are *investigative
> indicators, not proof of criminal conduct*. The platform never attributes a blockchain
> address to a real person or organisation, and never treats external API data as a fraud
> label. A published dataset label or risk band describes the record, not its owner.

---

## Table of contents

1. [Project introduction](#1-project-introduction)
2. [Problem statement](#2-problem-statement)
3. [Project objectives](#3-project-objectives)
4. [System architecture](#4-system-architecture)
5. [Technology stack](#5-technology-stack)
6. [Project structure](#6-project-structure)
7. [Installation](#7-installation)
8. [Environment configuration](#8-environment-configuration)
9. [Database setup](#9-database-setup)
10. [Dataset download and upload](#10-dataset-download-and-upload)
11. [Model training](#11-model-training)
12. [Application startup](#12-application-startup)
13. [API documentation](#13-api-documentation)
14. [Testing](#14-testing)
15. [Cloud deployment](#15-cloud-deployment)
16. [Limitations](#16-limitations)
17. [Future enhancements](#17-future-enhancements)

---

## 1. Project introduction

Investigating cryptocurrency fraud means following value as it moves between
transactions and addresses. Because addresses are pseudonymous and funds are frequently
split, merged and forwarded, an investigator needs three things at once:

* **Data** — real, labelled blockchain records (not fabricated samples).
* **Graph reasoning** — forward, backward and multi-hop tracing with an explainable path.
* **Reproducible scoring** — a trained model whose metrics are measured on a real
  held-out split, plus transparent rule-based signals.

ChainTrace provides all three inside one authenticated web application with nine
connected pages and a complete investigator workflow: log in → search → explore the graph
→ trace → score → open a case → generate and download a report.

## 2. Problem statement

Public blockchain data is abundant but hard to turn into investigative evidence:

* Raw dataset dumps (Elliptic, Elliptic++) are large, header-less CSV files with
  anonymised ids and no addresses, so ad-hoc scripts are fragile.
* Most student "fraud detection" projects stop at a notebook and never connect ingestion,
  graph analytics, machine learning and reporting into one traceable pipeline.
* Fraud risk is easy to *assert* and hard to *justify*; without explainable features and
  measured metrics the output cannot be defended.

ChainTrace addresses this by enforcing one rule throughout: **every value a user sees is
computed from stored data, and nothing is invented.**

## 3. Project objectives

* Ingest the Elliptic (and Elliptic++) datasets through adapters that inspect real file
  headers instead of assuming column names.
* Build directed transaction and address graphs and compute graph metrics.
* Provide forward, backward and multi-hop tracing with suspicious-path detection.
* Train, evaluate, register and activate classification models on real feature matrices.
* Produce an explainable risk assessment with three clearly separated quantities: the
  model probability, the transparent rule score and a configurable blended final score.
* Support investigation cases with notes, linked transactions and saved trace snapshots,
  all captured in an audit trail.
* Generate professional PDF/CSV/JSON/graph reports that contain the actual case data.
* Remain modular, independently testable, secure by default and cloud-deployable.

## 4. System architecture

A strict layered design keeps business logic out of the routes and makes every module
independently testable:

```
Browser (HTML5 / CSS3 / ES6+ / Plotly.js / Cytoscape.js)
        │  fetch JSON + CSRF
        ▼
Routes (Flask Blueprints)        app/routes/*        validate input, shape the response
        ▼
Services (business layer)        app/services/*      orchestration, persistence, audit
        ▼
Analytics / ML (pure logic)      app/analytics/*  app/ml/*
        ▼
Dataset adapters                 app/dataset/*       inspect + normalise real files
        ▼
Models (SQLAlchemy ORM)          app/models/*        MySQL 8.4
```

Cross-cutting concerns:

* **Authentication** — Flask-Login sessions, Flask-WTF CSRF on every mutating request.
* **Audit trail** — `AuditLog` is the single source of truth for activity; a case's history
  is read back from it rather than duplicated.
* **Responses** — one JSON envelope (`api_success` / `api_error`) for every API endpoint.
* **Security headers** — `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`
  and a self-only Content-Security-Policy are attached to every response.

## 5. Technology stack

| Layer              | Choice                                                        |
| ------------------ | ------------------------------------------------------------- |
| Language / runtime | Python 3.12                                                   |
| Web framework      | Flask 3.0 (application factory + Blueprints)                  |
| ORM / migrations   | Flask-SQLAlchemy 3.1, SQLAlchemy 2.0, Flask-Migrate / Alembic |
| Auth / forms       | Flask-Login, Flask-WTF (CSRF), email-validator                |
| Validation         | Marshmallow                                                   |
| Data processing    | pandas, NumPy                                                 |
| Graph analytics    | NetworkX                                                      |
| Machine learning   | scikit-learn, joblib                                          |
| Blockchain API     | mempool.space (requests, with timeout/retry/caching)          |
| Reporting          | ReportLab (PDF), CSV, JSON, self-contained SVG                |
| Frontend           | HTML5, CSS3, vanilla ES6+, Plotly.js, Cytoscape.js            |
| Server / deploy    | Gunicorn, Docker, docker-compose                              |
| Testing            | pytest                                                        |
| Database           | MySQL 8.4 only (development, tests, production)               |

## 6. Project structure

```
cryptocurrency-fraud-investigation/
├── app/
│   ├── __init__.py            application factory, blueprints, nav, headers
│   ├── config.py              environment-driven configuration
│   ├── cli.py                 flask init-db / create-user / import-dataset / …
│   ├── errors.py              HTML + JSON error handlers
│   ├── extensions.py          db, migrate, csrf, login_manager
│   ├── models/                user, transaction, address, investigation,
│   │                          fraud_detection, report, audit_log, dataset_import
│   ├── routes/                auth, dashboard, dataset, transaction, graph,
│   │                          trace, fraud, investigation, model, report
│   ├── services/              business layer (one service per domain)
│   ├── analytics/             graph_builder, graph_metrics, chain_tracer, graph_render
│   ├── ml/                    features, training, evaluation, scoring, store
│   ├── dataset/               adapters, loader, validation, feature store, synthetic
│   ├── templates/             base + the nine pages + error page
│   ├── static/css|js|vendor   theme, page scripts, bundled Cytoscape
│   └── utils/                 responses, validators
├── datasets/{raw,processed}/  git-ignored data + datasets/README.md
├── trained_models/            joblib artefacts (git-ignored)
├── migrations/                Alembic revisions
├── tests/                     pytest suite
├── instance/                  generated reports and runtime state (git-ignored)
├── requirements.txt
├── run.py                     dev server + Gunicorn entry point
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## 7. Installation

Requirements: **Python 3.12** (official target), Git, and a reachable **MySQL 8.4**
server for a local installation. The existing local virtual environment currently
uses Python 3.11.15 and is working; new installations should preferably use Python
3.12. Docker users can run the app and MySQL together as described in
[Cloud deployment](#15-cloud-deployment).

```bash
git clone <your-repository-url>
cd path\to\cloned-repository

# Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

> Gunicorn is Linux-only; on Windows use the development server (`python run.py`) or run
> the application in Docker.

## 8. Environment configuration

Copy the template and edit it:

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

| Variable                        | Purpose                                                                         | Default                                                 |
| ------------------------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------- |
| `FLASK_ENV`                   | `development` / `testing` / `production`                                  | `development`                                         |
| `SECRET_KEY`                  | Session/CSRF signing key; required in every non-test environment                | required, random 32+ chars                              |
| `DATABASE_URL`                | Optional SQLAlchemy URL override; otherwise built from `MYSQL_*`              | MySQL on `127.0.0.1:3306/crypto_fraud_db`             |
| `MYSQL_HOST`, `MYSQL_PORT`  | MySQL server address                                                            | `127.0.0.1`, `3306`                                 |
| `MYSQL_DATABASE`              | MySQL database name                                                             | `crypto_fraud_db`                                     |
| `MYSQL_TEST_DATABASE`         | Separate MySQL schema used by pytest; must end in `_test`                     | `crypto_fraud_test`                                   |
| `MYSQL_TEST_DATABASE_URL`     | Optional full URL for the dedicated MySQL test schema                           | unset                                                   |
| `MYSQL_APP_USER`              | Database-scoped MySQL application account (not root)                            | `crypto_fraud_app`                                    |
| `MYSQL_APP_PASSWORD`          | Password for the MySQL application account                                      | required                                                |
| `MYSQL_ROOT_PASSWORD`         | Database-administration credential; passed only to the MySQL container          | required                                                |
| `DB_POOL_SIZE`                | SQLAlchemy persistent pool size                                                 | `10`                                                  |
| `DB_MAX_OVERFLOW`             | SQLAlchemy overflow connection allowance                                        | `20`                                                  |
| `DB_POOL_RECYCLE`             | Recycle idle MySQL connections after seconds                                    | `1800`                                                |
| `DB_POOL_TIMEOUT`             | Time to wait for a pooled connection                                            | `30`                                                  |
| `SESSION_COOKIE_SECURE`       | Send the session cookie only over HTTPS                                         | `false` in development; always `true` in production |
| `REMEMBER_COOKIE_SECURE`      | Send the remember-me cookie only over HTTPS                                     | `false` in development; always `true` in production |
| `SESSION_HOURS`               | Session lifetime in hours                                                       | `8`                                                   |
| `MAX_UPLOAD_MB`               | Maximum dataset upload size                                                     | `512`                                                 |
| `API_MUTATION_LIMIT`          | Mutating API requests allowed per IP and endpoint                               | `60`                                                  |
| `API_MUTATION_WINDOW_SECONDS` | In-process mutation limiter window                                              | `60`                                                  |
| `TRUSTED_PROXY_HOPS`          | Trusted reverse-proxy hops for client IP; do not set unless proxy is controlled | `0`                                                   |
| `MEMPOOL_API_BASE`            | External blockchain API base URL                                                | `https://mempool.space/api`                           |
| `BLOCKCHAIN_API_TIMEOUT`      | Upstream request timeout (seconds)                                              | `10`                                                  |
| `BLOCKCHAIN_API_MAX_RETRIES`  | Retries on transient upstream failures                                          | `3`                                                   |
| `BLOCKCHAIN_API_ENABLED`      | Master switch for outbound lookups                                              | `true`                                                |
| `BLOCKCHAIN_API_CACHE_TTL`    | Seconds to cache identical upstream responses                                   | `60`                                                  |
| `TRAINED_MODELS_DIR`          | Model artefact directory                                                        | `trained_models`                                      |
| `DATASETS_DIR`                | Raw + processed dataset directory                                               | `datasets`                                            |
| `REPORTS_DIR`                 | Generated report files (served only via the authenticated endpoint)             | `instance/reports`                                    |
| `LOG_LEVEL`                   | `DEBUG` / `INFO` / `WARNING` / `ERROR`                                  | `INFO`                                                |
| `PORT`, `WEB_CONCURRENCY`, `WEB_THREADS` | Bind port and Gunicorn settings; keep one worker while registries are process-local | `8000`, `1`, `4` |

`MYSQL_ROOT_PASSWORD` is kept in the host-side `.env` for database administration.
Compose passes it to the MySQL service only; the web service receives the application
database account and the settings it needs, not the root credential.

Generate a secret for `.env` (do not use the example placeholder):

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

## 9. Database setup

The application uses MySQL for normal development and deployment. Create the database
and a dedicated account once (substitute a strong password for the placeholder), then
copy `.env.example` to `.env` and set `MYSQL_APP_PASSWORD`:

```sql
CREATE DATABASE IF NOT EXISTS crypto_fraud_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER IF NOT EXISTS 'crypto_fraud_app'@'127.0.0.1' IDENTIFIED BY 'replace-with-your-password';
GRANT SELECT, INSERT, UPDATE, DELETE, CREATE, ALTER, INDEX, DROP, REFERENCES
  ON crypto_fraud_db.* TO 'crypto_fraud_app'@'127.0.0.1';
```

In the local `.env`, set `MYSQL_APP_PASSWORD` to the same value. Keep `.env` private
and never use the weak example password in production. The application never creates
or overwrites an existing database silently.

```bash
# Apply all migrations (additive only — safe on an existing database)
flask --app run db upgrade

# Alternative for a brand-new database: create any missing tables
flask --app run init-db

# Create the first account (no credentials are hard-coded anywhere)
flask --app run create-user --email you@example.com --full-name "Your Name" --role admin

# List accounts
flask --app run list-users
```

For schema **changes** during development always use migrations:

```bash
flask --app run db migrate -m "describe the change"
flask --app run db upgrade
```

## 10. Dataset download and upload

The platform is dataset-agnostic and inspects the real header of every file; it never
assumes column names. See [`datasets/README.md`](datasets/README.md) for the exact file
layouts and the full ingestion contract.

**Elliptic (base release)** — transactions, labels and edges:

```bash
flask --app run import-dataset --source elliptic --name elliptic-base --raw-dir path/to/files
```

**Elliptic++** — the above plus address-level files:

```bash
flask --app run import-dataset --source elliptic_plus --name elliptic-plus --raw-dir path/to/files
```

**Synthetic fixture (testing only, clearly labelled):**

```bash
flask --app run generate-synthetic --name synthetic-demo --n-transactions 400
```

Review previous imports:

```bash
flask --app run list-datasets
```

Administrators can also upload through the UI or API:

| Method   | Path                        | Purpose                                                                    |
| -------- | --------------------------- | -------------------------------------------------------------------------- |
| `GET`  | `/api/datasets`           | list import runs (authenticated)                                           |
| `GET`  | `/api/datasets/<id>`      | one run including its validation report (authenticated)                    |
| `POST` | `/api/datasets/upload`    | administrator: multipart upload of `.csv`/`.txt`/`.tsv`, then import |
| `POST` | `/api/datasets/import`    | administrator: import an existing server-side directory                    |
| `POST` | `/api/datasets/synthetic` | administrator: generate + import the labelled test fixture                 |

Rules enforced by the pipeline: raw files are read-only, imports stream in batches,
labels are preserved verbatim (unlabelled records stay `unknown`), and every run records a
content hash so preprocessing is reproducible.

## 11. Model training

Training is driven from the **Model Evaluation** page or the API. The feature matrix is
built from the imported dataset, and every metric comes from a real fit on a held-out
split — no metric is written by hand.

```bash
# Train + evaluate + register without activating (authenticated administrator session)
curl -X POST http://localhost:5000/api/models/train \
  -H "Content-Type: application/json" \
  -H "X-CSRFToken: <csrf-token-from-login-page>" \
  -b cookies.txt \
  -d '{"algorithm": "random_forest", "test_size": 0.3, "split_strategy": "temporal", "activate": false,
       "hyperparameters": {"n_estimators": 200}}'
```

Supported algorithms: `random_forest`, `logistic_regression`, `gradient_boosting`,
`isolation_forest`. Artefacts (joblib) are written to `TRAINED_MODELS_DIR`, and a
`MLModelVersion` row records the dataset, hyperparameters, metrics and feature names.

For temporal evaluation, rows with unknown time are excluded and complete time steps
stay together: the earliest partition trains the pipeline, the next 15% of rows by
time step is validation, and the latest `test_size` fraction is the final test. Both
classes must occur in every supervised partition; otherwise training fails rather
than moving boundaries based on labels or falling back to a random split. Validation
and test rows do not fit preprocessing or the model. Validation metrics are reported
separately; top-level classification metrics remain the final-test metrics.

Schema v3 is the default and uses the ordered graph feature list
`in_degree`, `out_degree`, `total_degree`, `unique_neighbours`, and
`avg_neighbour_degree`. At time step `T`, graph features use only known-time nodes
through `T` and edges whose two endpoints are available by `T`; transactions within
one step are treated as simultaneously observable. Unknown-time nodes and edges with
unknown or absent endpoints are excluded. Raw imported features and `time_step` are
excluded from model inputs. The provenance registry records the source mapping,
status, temporal policy, eligibility, and exclusion reason for every raw and graph
feature. For the standard Elliptic layout, source features 23-94 and 131-166 are
excluded as future-dependent; source features 2-22 and 95-130 remain unapproved.
PageRank is excluded from v3 because the current implementation can replace it with
zeros on larger graphs. No v3 raw feature is approved.

Artifacts record schema version 3, the ordered feature names, the full provenance
registry, exclusion reasons, and a fingerprint of that contract. Prediction rejects
missing, unversioned, schema-v2, or incompatible artifacts and does not fall back to
v2. Existing artifacts are left untouched. Schema v2 remains available only through
an explicit feature-build option for legacy inspection; the training and prediction
paths reject it.

Temporal evaluation is the default: the earliest time steps train the pipeline, then
later complete time steps are held out for validation and final testing. Unknown-time
rows are excluded, preprocessing is fitted on training rows only, and the temporal
order is not changed if a partition lacks both classes. Stratified evaluation is an
explicit random alternative and is not a real-time validity estimate. Model training
registers without activation by default; activation must be explicitly requested.
Feature availability policy does not prove that labels, upstream data, or every
deployment-time observation are leakage-free.

Scoring produces three separate, explainable quantities:

* **Model score** — the model probability × 100.
* **Rule score** — transparent blockchain facts (fan-out, value patterns, …).
* **Final risk score** — a configurable weighted blend, with the weights returned in the
  response so the assessment can be audited.

## 12. Application startup

```bash
# Confirm the database connection (optional)
flask --app run db-check

# Development
python run.py            # http://127.0.0.1:5000

# Windows: run with the repository virtual environment even if it is not activated
.venv\Scripts\python.exe run.py

# Single-worker deployment (Linux); graph/trace state is process-local.
gunicorn "run:app" --bind 0.0.0.0:8000 --workers 1 --threads 4 --timeout 120
```

The graph and trace registries live in process memory. Multiple Gunicorn workers are
unsupported: a request handled by another worker cannot retrieve the first worker's
graph or trace. Keep one worker until shared, user-scoped storage is implemented.

First run: open `/login`, sign in with the account created in
[Database setup](#9-database-setup), then work through the pages in the sidebar.

## 13. API documentation

Except for `POST /api/auth/login`, API endpoints require an authenticated session.
State-changing requests require a valid Flask-WTF CSRF token; send it in the
`X-CSRFToken` header (the web pages expose it in a `csrf-token` meta tag) along
with the session cookie. Dataset-import and model-training/activation operations
are administrator-only; investigation and report access also follows case
permissions. Dataset uploads use `multipart/form-data`; report downloads return
the requested file. Other API responses use the JSON envelope:

```json
{ "success": true,  "data": { }, "meta": { } }
{ "success": false, "error": { "message": "…", "code": "…" } }
```

Common status codes: `400` invalid request · `401` not authenticated · `403` forbidden ·
`404` not found · `409` conflict/precondition · `429` mutation rate limit · `201` created.

All paths below are relative to the application origin. JSON request bodies use
`Content-Type: application/json`; query parameters are shown where supported.
Identifiers in angle brackets are path parameters.

### Pages (HTML)

| Page                  | Path                       |
| --------------------- | -------------------------- |
| Login                 | `/login`                 |
| Dashboard             | `/dashboard` (and `/`) |
| Transaction Search    | `/transactions/search`   |
| Graph Visualization   | `/graph`                 |
| Fraud Chain Tracing   | `/trace`                 |
| Fraud Detection       | `/fraud`                 |
| Investigations        | `/investigations`        |
| Investigation Details | `/investigations/<id>`   |
| Model Evaluation      | `/models`                |
| Reports               | `/reports`               |

### Authentication

| Method   | Path                 | Purpose                       |
| -------- | -------------------- | ----------------------------- |
| `POST` | `/login`           | form login (sets the session) |
| `POST` | `/logout`          | sign out                      |
| `POST` | `/api/auth/login`  | JSON login                    |
| `POST` | `/api/auth/logout` | JSON logout                   |
| `GET`  | `/api/auth/me`     | current identity              |

`POST /api/auth/login` accepts `{"email":"...","password":"..."}` and establishes
the session cookie. It does not require an authenticated user, but still requires
a CSRF token.

### Dashboard

| Method  | Path                        | Purpose                                                |
| ------- | --------------------------- | ------------------------------------------------------ |
| `GET` | `/api/dashboard/stats`    | real counts (transactions, labels, investigations, …) |
| `GET` | `/api/dashboard/activity` | recent audit activity                                  |

### Transactions & addresses

| Method   | Path                                       | Purpose                                      |
| -------- | ------------------------------------------ | -------------------------------------------- |
| `GET`  | `/api/transactions/search?q=`            | classify + resolve a txid/address/identifier |
| `GET`  | `/api/transactions/<txid>`               | one stored transaction                       |
| `GET`  | `/api/addresses/<address>`               | one address and its links                    |
| `POST` | `/api/transactions/search/history/clear` | clear in-session search history              |

### Graph

| Method   | Path                                    | Purpose                                            |
| -------- | --------------------------------------- | -------------------------------------------------- |
| `POST` | `/api/graph/build`                    | build a seeded/scoped transaction or address graph |
| `GET`  | `/api/graph/<graph_id>`               | re-fetch a built graph                             |
| `GET`  | `/api/graph/<graph_id>/metrics`       | centrality / degree / density metrics              |
| `POST` | `/api/graph/<graph_id>/shortest-path` | shortest path between two nodes                    |

### Tracing

| Method   | Path                      | Purpose                                            |
| -------- | ------------------------- | -------------------------------------------------- |
| `POST` | `/api/trace/run`        | forward / backward / bidirectional multi-hop trace |
| `GET`  | `/api/trace/history`    | recent traces (process-local)                      |
| `GET`  | `/api/trace/<trace_id>` | re-fetch a trace                                   |

### Fraud detection

| Method   | Path                           | Purpose                                       |
| -------- | ------------------------------ | --------------------------------------------- |
| `POST` | `/api/fraud/predict`         | explainable risk assessment for a transaction |
| `GET`  | `/api/fraud/predictions`     | stored predictions                            |
| `GET`  | `/api/fraud/<prediction_id>` | one prediction                                |

### Investigations

| Method   | Path                                      | Purpose                              |
| -------- | ----------------------------------------- | ------------------------------------ |
| `POST` | `/api/investigations`                   | open a case                          |
| `GET`  | `/api/investigations`                   | list cases (filter by status / text) |
| `GET`  | `/api/investigations/stats`             | case counts                          |
| `GET`  | `/api/investigations/users`             | selectable investigators             |
| `GET`  | `/api/investigations/<id>`              | full workspace payload               |
| `PUT`  | `/api/investigations/<id>`              | update status / risk / assignee      |
| `POST` | `/api/investigations/<id>/notes`        | add a note                           |
| `POST` | `/api/investigations/<id>/transactions` | link a transaction                   |
| `POST` | `/api/investigations/<id>/trace`        | save a trace snapshot                |
| `GET`  | `/api/investigations/<id>/history`      | audit history for the case           |

### Models

| Method   | Path                          | Purpose                              |
| -------- | ----------------------------- | ------------------------------------ |
| `POST` | `/api/models/train`         | train, evaluate and register a model |
| `GET`  | `/api/models`               | registry                             |
| `GET`  | `/api/models/evaluation`    | comparison view + class distribution |
| `GET`  | `/api/models/<id>`          | one model                            |
| `POST` | `/api/models/<id>/activate` | activate a model for scoring         |

### Reports

| Method   | Path                           | Purpose                                 |
| -------- | ------------------------------ | --------------------------------------- |
| `POST` | `/api/reports/generate`      | generate PDF/CSV/JSON/graph for a case  |
| `GET`  | `/api/reports`               | list generated reports (filter by case) |
| `GET`  | `/api/reports/stats`         | report counts by format                 |
| `GET`  | `/api/reports/<id>`          | one report's metadata                   |
| `GET`  | `/api/reports/<id>/preview`  | inline preview of what was written      |
| `GET`  | `/api/reports/<id>/download` | authenticated file download             |

## 14. Testing

Tests connect only to a dedicated MySQL schema named `crypto_fraud_test` by default.
Create it and grant the configured application user access before running tests; never
point `MYSQL_TEST_DATABASE` at the regular application schema. The test fixture refuses
to run when that schema already contains tables.

```sql
CREATE DATABASE crypto_fraud_test CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
GRANT ALL PRIVILEGES ON crypto_fraud_test.* TO 'crypto_fraud_app'@'127.0.0.1';
```

```bash
# Whole suite
.venv\Scripts\python -m pytest -q          # Windows
.venv/bin/python -m pytest -q              # macOS / Linux

# A single area
python -m pytest tests/test_end_to_end.py -v
```

The suite contains unit, integration, API, data-validation and
edge-case coverage. Tests assert on real behaviour — computed values, persisted rows,
written files and audit records — not merely on HTTP status codes. Live network access is
disabled under the `testing` configuration; the mempool.space client is exercised through
an injected fake session.

### Optional browser QA

The Playwright suite is separate from application dependencies and reads only existing
records. Install its optional dependency and Chromium, start the development server, then
run:

```powershell
python -m pip install -r requirements-browser.txt
python -m playwright install chromium
python -m pytest tests/browser/test_phase5_playwright.py -v -s
```

The login page is checked at 375×812, 768×1024, 1366×768, 1440×900 and 1920×1080 without
credentials. Protected-page and transaction-data checks require disposable development or
test credentials supplied through `E2E_EMAIL` and `E2E_PASSWORD`; `E2E_BASE_URL` defaults
to `http://127.0.0.1:5000`. Set those variables through a secure local environment mechanism,
not in source files or command history. Set `E2E_INVESTIGATION_ID` to select an accessible
case for the details-page check; otherwise the suite uses the first accessible case.
Screenshots and a JSON results summary are written under `.screenshots/phase5/` and are
ignored by Git. The browser checks do not create investigations, reports or transaction
records.

## 15. Cloud deployment

### Docker / MySQL 8.4 (recommended)

```bash
cp .env.example .env
# Set SECRET_KEY, MYSQL_APP_PASSWORD and MYSQL_ROOT_PASSWORD to strong unique values.
docker compose up --build
# Local HTTP endpoint only: http://127.0.0.1:8000
```

Compose binds the HTTP port to localhost and does not provide TLS. Production traffic
must terminate TLS at a trusted reverse proxy or load balancer; do not expose the
Gunicorn port directly to the public internet. This Compose file does not create or
configure that proxy. MySQL remains on the private Compose network with no published
host port.

The web service receives only explicit application settings from `.env` interpolation.
`MYSQL_ROOT_PASSWORD` is supplied only to the database service. An administrator can
connect inside the database container with `docker compose exec db mysql -uroot -p`;
the interactive prompt avoids putting the password in the command line.

Before migrations, create and secure an encrypted backup outside the application
container:

```powershell
.\scripts\backup_mysql.ps1
```

The script writes a plaintext MySQL dump; encrypt it before retaining or transferring it.
It does not back up the mounted datasets, model artifacts or reports. The web service runs
as UID/GID 10001; a one-shot `data-init` container fixes ownership on the persistent data
volume before startup. The image applies migrations on start (`flask --app run db upgrade`)
and serves HTTP through Gunicorn with one worker and four threads. Its `/login` health
check does not verify database readiness.

### Manual / platform-as-a-service

1. Set the environment variables from [§8](#8-environment-configuration) on the host.
2. Use a managed MySQL 8.x instance and set
   `DATABASE_URL=mysql+pymysql://app-user:<password>@host:3306/crypto_fraud_db`.
   Create a dedicated application account with only the privileges needed for this database.
3. Run `flask --app run db upgrade` as a release step.
4. Serve with a WSGI server using one worker while graph/trace registries are process-local: `gunicorn "run:app" --bind 0.0.0.0:$PORT --workers 1 --threads 4`.
5. Require TLS termination at a trusted platform edge or reverse proxy; set both session and remember-me cookies Secure. Gunicorn itself serves HTTP.
6. Mount persistent volumes for `TRAINED_MODELS_DIR`, `DATASETS_DIR` and `REPORTS_DIR`.
7. MySQL is not exposed by the Compose service; keep managed-database network access private.
8. Take encrypted daily backups and test restore recovery before production use.

## 16. Limitations

* **Anonymised datasets.** The base Elliptic release publishes no addresses and no
  monetary values; edges are stored as dataset links with **no value**, and no satoshi
  amount is ever invented.
* **No identity attribution.** Addresses are pseudonymous; the platform never claims that
  an address belongs to a person or organisation.
* **Investigative, not evidentiary.** Model outputs and graph inferences are indicators,
  not proof of criminal conduct.
* **Live lookups** depend on the mempool.space public API (rate-limited and best-effort);
  they can be disabled entirely with `BLOCKCHAIN_API_ENABLED=false`.
* **Graph exports are presentational.** Server-rendered report images use a deterministic
  concentric-ring layout; the interactive Cytoscape view is browser-only.
* **PDF fonts.** ReportLab's built-in fonts are used, so non-Latin characters do not render
  in the PDF (CSV/JSON exports are UTF-8 and unaffected).
* **Single-worker stores.** Built graphs and traces use a process-local, user-scoped store.
  Multiple workers are unsupported until a shared, user-scoped store is implemented;
  persisted case data is in the database.

## 17. Future enhancements

* Redis-backed graph/trace stores so snapshots survive multi-worker deployments.
* Streaming ingestion for full-size Elliptic++ and additional chains.
* Temporal graph analytics (time-decayed risk, burst detection).
* Model explainability upgrades (calibration, SHAP-style attribution) and drift monitoring.
* Role-based access control (analyst / supervisor) with case-level permissions.
* Scheduled re-scoring and automated report distribution to case owners.
