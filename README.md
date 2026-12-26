# End-to-End MLOps Fraud Detection

A reproducible fraud-model release with a shared training/serving pipeline, leakage-safe temporal evaluation, gated MLflow promotion, explicit immutable deployment, and validated FastAPI inference. The canonical release uses real historical IEEE-CIS data; verification and limitations are published alongside the results.

## Canonical real-data result

**REAL IEEE-CIS CANONICAL RELEASE — `ieee-cis-v1`** uses all 590,540 labelled transactions across training and reserved evaluation partitions. The frozen ordinal/drop, uncalibrated baseline was selected before final reporting. One explicit report scored 88,581 future holdout transactions at the validation-selected threshold `0.1508937436017237`.

| Canonical release | Value |
|---|---:|
| Dataset | Real IEEE-CIS / Vesta |
| Labelled source rows | 590,540 |
| Final temporal holdout | 88,581 |
| PR-AUC (average precision) | 0.522978 |
| ROC-AUC | 0.895626 |
| Precision | 0.442990 |
| Recall | 0.526760 |
| F1 | 0.481256 |
| Fraud prevalence | 3.480430% |
| Threshold | 0.1508937436017237 |

Confusion counts: TN 83,456; FP 2,042; FN 1,459; TP 1,624. These are historical dataset results, not claimed live-service performance. [Exact metrics](releases/ieee-cis-v1/final_test_metrics.json), [model card](docs/model-card.md), [safe release manifest](releases/ieee-cis-v1/release_manifest.json).

Run `a7d516e70f714caeb67f35bd2c30762f`; registered/champion/deployed version `1` in the isolated canonical registry. Dataset fingerprint `a01f77eaa792c8346a876102fa3c717f7361ccd4e14fe1a57735b86816c7ab75`. Raw data and model binaries are private local artifacts, not redistributed.

## Architecture

```mermaid
flowchart LR
  Data[IEEE-CIS] --> Validate[Validate and fingerprint]
  Validate --> Split[Temporal partitions]
  Split --> Pipeline[Train-fitted sklearn pipeline and LightGBM]
  Pipeline --> Candidate[MLflow candidate]
  Candidate --> Promote[Frozen evaluation promotion gate]
  Promote --> Champion[Champion]
  Champion --> Deploy[Explicit immutable deployment]
  Deploy --> API[FastAPI and optional NGINX]
  Deploy --> Final[Reserved final-test report]
  API --> Monitor[Metrics, alerts and prediction log]
  Monitor --> Drift[Offline drift]
```

Training and inference use the same fitted preprocessing/model object. [Architecture details](docs/architecture.md).

## What this project demonstrates

- Train-only schema inference, imputation and encoding; distinct early-stopping, threshold-selection, promotion and final-test partitions.
- Training assigns only `candidate`. Promotion independently verifies frozen artifact bytes/semantic identities and rescoring at each model's own threshold, then records the decision before moving `champion`.
- Deployment separately records immutable version/run/history. API startup loads `models:/<name>/<version>`; alias changes do not silently update serving. Rollback restores recorded deployments.
- Configuration, file hashes and split identities are committed before final-test scoring. The final holdout reports one frozen release and does not select models or thresholds.
- Synthetic fixtures validate plumbing only and never represent IEEE-CIS quality.

## Evaluation integrity

Training (413,378 rows) fits schema, preprocessing and LightGBM. The next 22,145 rows support early stopping; optional calibration fitting is disabled for this release. Selection validation (22,145 rows) chooses the threshold. Frozen promotion evaluation (44,291 rows) gates registry approval. The final 88,581 rows are reporting-only and never influence fitting, selection or promotion. [Exact split identities](releases/ieee-cis-v1/split_manifest.json).

## Canonical release traceability

Dataset fingerprint → [frozen configuration](releases/ieee-cis-v1/canonical_config.json) → MLflow run → immutable model version → champion approval → separate deployment → API readiness → final report → [`ieee-cis-v1` GitHub Release](https://github.com/bulsahkecici/end-to-end-mlops-fraud-detection/releases/tag/ieee-cis-v1).

The tag targets `243212ce211ceedb02e7230a53f4017b33d3decb`; later documentation commits do not move the release. [Evidence chain](releases/ieee-cis-v1/release_manifest.json).

## Reproduction

Obtain legitimate IEEE-CIS Kaggle access and place the four original CSVs in ignored `data/processed/ieee-fraud-detection/`. Follow the [canonical reproduction guide](docs/canonical-release.md) for frozen configuration, tracking setup, training, promotion, deployment, API checks and explicit final reporting. Full-data execution requires `SAMPLE_ROWS=0`; the default 300,000-row quickstart is sampled evidence.

Verify published safe identities without access to private rows:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m scripts.verify_canonical_release
```

## Serving and API

`GET /health` reports liveness; `GET /ready` reports immutable model version/run identity or 503. `POST /predict` returns probability, binary decision and the stored threshold for single/batch requests. `GET /metrics` exposes Prometheus metrics.

```bash
curl -s http://127.0.0.1:8000/ready
curl -s http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"records":[{"TransactionAmt":100.0}]}'
```

Each record requires at least one non-missing recognized usable model feature. No particular feature is mandatory. Omitted features follow fitted imputation; unknown extra fields are ignored when a usable feature exists. Numeric features accept finite numbers/numeric strings, categorical features nonblank strings, and null denotes missing. Empty/all-null/unknown-only records, booleans, nested values and invalid feature types return 422. Default batch/body limits are 500 records and 2 MB. Optional API-key authentication and NGINX rate limits are configurable. [API contract](docs/api.md), [deployment and rollback](docs/deployment.md).

## Monitoring and security

Prometheus metrics feed tested alert rules (`docker compose --profile monitoring`); Alertmanager can forward them to a webhook. An opt-in prediction log stores only model features, expires automatically, and exports directly into the offline drift report, which uses reference-derived bins, bounded category buckets and reproducible fingerprints. Delayed-label performance monitoring remains deferred. [Monitoring guide](docs/monitoring.md).

Serving images use digest-pinned public Wolfi/Python 3.11 with locked OS and Python packages. MLflow 3.19.0 replaced 2.22.5 and removed all 22 previously accepted findings per image. One HIGH finding per image, CVE-2026-92786 in LightGBM, has no released fix and is accepted until 2027-03-26 because its attack path (untrusted text models with SHAP prediction) is not used. Gitleaks, Trivy and Syft evidence is documented in [project state](docs/PROJECT_STATE.md) and [security decision](docs/security/runtime-strategy.md).

## Known limitations

The final threshold misses 47.3% of holdout fraud and flags 2,042 legitimate transactions; operational review and domain validation are needed. No subgroup fairness, current-traffic evaluation or cloud production SLA is claimed. Canonical model execution used macOS arm64 Python 3.11.15; container compatibility checks cover Linux amd64 synthetic artifacts. Reproduction can vary numerically across architectures and parallel implementations.

The production-like stack (Postgres, SeaweedFS object storage, MLflow, API, NGINX, Prometheus, Alertmanager) is verified end to end with synthetic data only, on a single node without high availability. Restricted data and canonical model artifacts remain local, so reproducing them requires permitted access and training. The canonical release itself was produced with MLflow 2.22.5.

## Local development: SYNTHETIC SMOKE / PLUMBING EVIDENCE

`make install` creates `.venv` with Python 3.11. On macOS with Homebrew and Colima:

```bash
brew install python@3.11 libomp colima docker docker-compose docker-buildx
colima start --cpu 4 --memory 8 --disk 60
make install
cp .env.example .env
make docker-up   # starts MLflow on http://localhost:5001
```

Docker Desktop also works; do not run both at once. MLflow uses host port 5001 because macOS often reserves 5000 for AirPlay Receiver; `MLFLOW_HOST_PORT` overrides it.

```bash
source .venv/bin/activate
mkdir -p artifacts/local-smoke
export MLFLOW_TRACKING_URI="sqlite:///artifacts/local-smoke/mlflow.db"
export DEPLOYMENT_STATE_PATH="artifacts/local-smoke/deployment/current.json"
python -m src.modeling.train --data-source synthetic --n-synthetic 6000
python -m src.registry.promote
python -m src.deployment.lifecycle deploy
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Use a separate store from the real canonical release. The isolated CI/local validator `python scripts/validate_e2e.py` performs synthetic training → promotion → deployment → API checks. Its scores are smoke evidence only.

```bash
pytest tests/unit -q
pytest tests/integration -q
pytest -q
pytest --cov=src --cov-report=term-missing --cov-fail-under=75
ruff check src tests scripts
black --check src tests scripts
mypy src
make security-audit
make alerts-check
make production-e2e
```

## Project structure

| Path | Purpose |
|---|---|
| `src/data/`, `src/features/` | Ingestion, validation and train-fitted preprocessing |
| `src/modeling/` | Temporal evaluation, LightGBM, optional calibration, final report |
| `src/registry/`, `src/deployment/` | Independent promotion and immutable deployment |
| `src/api/`, `src/monitoring/` | HTTP inference, metrics and offline drift |
| `scripts/` | Release identity, lifecycle and security validators |
| `releases/ieee-cis-v1/` | Safe canonical configuration and evidence |
| `docs/` | Model card, architecture, reproduction and project state |
| `tests/`, `.github/workflows/` | Regressions, CI and security evidence |

## License and data access

Repository source code is licensed under the [MIT License](LICENSE), copyright Bulşah Keçici. IEEE-CIS data is not redistributed and remains subject to its own [Kaggle competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules). The source-code license does not grant dataset access or rights to restricted data or private model artifacts.
