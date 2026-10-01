# End-to-End MLOps: IEEE-CIS Fraud Detection

A CV-ready, end-to-end MLOps project on the **IEEE-CIS Fraud Detection (Vesta)** dataset: ingest → validate → temporal split → single shared preprocessing+model pipeline (LightGBM) → MLflow Model Registry (`candidate` → `champion` promotion gate) → FastAPI inference → Docker → CI.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│  MLflow (tracking + model registry)                                     │
│  local-lite profile: sqlite + local artifact dir                        │
│  production-like profile: Postgres backend + MinIO (S3-compatible)      │
└─────────────────────────────────────────────────────────────────────────┘
         │ MLFLOW_TRACKING_URI
         ▼
┌────────────────────────┐        ┌──────────────────────────┐
│ src/modeling/train.py   │        │ src/api/app.py            │
│ ingest → validate       │───────▶│ loads immutable version   │
│ → temporal split        │  gate  │ from deployment state     │
│ → fit ColumnAligner +   │ (P1.5) │ GET  /health  /ready       │
│   ColumnTransformer +   │        │ POST /predict              │
│   LGBMClassifier        │        │ GET  /metrics (Prometheus) │
│ → log ONE pyfunc model  │        └──────────────────────────┘
│   (registers `candidate`)│
└────────────────────────┘
```

The critical design point: **training and serving share one fitted `sklearn.Pipeline` object**, logged to MLflow as a single artifact (`src/features/pipeline.py` + `src/modeling/mlflow_wrapper.py`). There is no separate local `feature_meta.json` and no hand-rolled category→int mapping on the serving side — the exact fitted `ColumnAligner` + `ColumnTransformer` that ran at training time also runs inside the API process, so a request can never be scored differently than an equivalent row was during training/validation.

## Quickstart (local-lite, no Docker required)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# 1. Start MLflow locally (sqlite backend, no Docker needed)
export MLFLOW_TRACKING_URI="sqlite:///$(pwd)/mlflow_db/mlflow.db"   # PowerShell: $env:MLFLOW_TRACKING_URI="sqlite:///$PWD/mlflow_db/mlflow.db"

# 2. Train (synthetic data — no Kaggle download needed)
python -m src.modeling.train --data-source synthetic --n-synthetic 4000

# 3. Promote the new model from `candidate` to `champion` (gated — see docs/deployment.md)
python -m src.registry.promote

# 4. Explicitly deploy the approved immutable version
python -m src.deployment.lifecycle deploy

# 5. Serve
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000

# 6. Call the API (see "API contract" below)
curl -s http://localhost:8000/health
curl -s http://localhost:8000/ready
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"records": [{"TransactionAmt": 100.0}]}'
```

### macOS / Apple Silicon prerequisites

The repository pins Python 3.11 through `.python-version`, and `make install`
creates/uses `.venv` automatically. For a Homebrew + Colima setup:

```bash
brew install python@3.11 libomp colima docker docker-compose docker-buildx
colima start --cpu 4 --memory 8 --disk 60
make install
make docker-up
```

Docker Desktop can be used instead of Colima; do not run both engines at the
same time. The checked-in `.dockerignore` excludes all `.venv*` directories,
including alternate local environments.

## Quickstart with the real IEEE-CIS dataset

Download the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) dataset from Kaggle and place the CSVs into:

```
data/processed/ieee-fraud-detection/train_transaction.csv
data/processed/ieee-fraud-detection/train_identity.csv
data/processed/ieee-fraud-detection/test_transaction.csv
data/processed/ieee-fraud-detection/test_identity.csv
```

Then:

```bash
cp .env.example .env   # docker compose needs this to parse the file regardless of profile
docker compose --profile local-lite up -d mlflow   # production-like infra: see docs/deployment.md
python -m src.modeling.train --data-source ieee --sample-rows 300000
python -m src.registry.promote
python -m src.deployment.lifecycle deploy
docker compose --profile local-lite up -d --build --force-recreate api nginx
```

The final `docker compose` command starts `nginx`, a rate-limited
reverse proxy in front of the API on `http://localhost:8080` (see
"Rate limiting" in `docs/deployment.md`) — hit that instead of `:8000`
directly if you want the rate limit enforced.

The MLflow UI is available at `http://localhost:5001`. Port 5001 is used
because macOS commonly reserves port 5000 for AirPlay Receiver; override it
with `MLFLOW_HOST_PORT` if needed.

`--sample-rows` uses **deterministic, time-span-preserving sampling** (`SAMPLING_STRATEGY=time_ordered` by default), not a `nrows=N` head-of-file read — see `src/data/sampling.py`.

## API contract

### `GET /health`
Liveness only — the process is up. Always `200` once the server has started.

### `GET /ready`
Readiness — the exact immutable version in valid deployment state is loaded
and can serve predictions. `200` when ready; `503` when deployment state or
the recorded registry artifact is unavailable (train + promote + deploy first).

### `POST /predict`

Request:

```json
{
  "records": [
    { "TransactionAmt": 100.0 }
  ]
}
```

**Every field besides `TransactionAmt` is optional.** The service tolerates, in any combination:
- missing columns (imputed with the training-time median/most-common value),
- extra/unknown columns (dropped),
- reordered columns,
- categories never seen during training (mapped to an "unknown" code),
- a single record or a batch (up to `API_MAX_BATCH_SIZE`, default 500).

An empty `records` list or malformed JSON returns `422`. A request larger than the configured batch/body limits returns `422`/`413`. If no model is loaded, every endpoint except `/health` returns `503`. Internal errors are never surfaced as raw tracebacks — always a generic `4xx`/`5xx` JSON body.

Response:

```json
{
  "predictions": [
    { "fraud_probability": 0.051, "fraud_prediction": 0, "threshold": 0.057 }
  ],
  "model_name": "ieee_fraud_lgbm",
  "model_version": "1"
}
```

`threshold` is the decision threshold selected on the validation set at training time (see `src/modeling/threshold.py`), not a hardcoded `0.5`.

## Configuration (env)

All configuration is centralized in `src/config.py`. Key variables (full list in `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `MLFLOW_HOST_PORT` | `5001` | Host port published by the Docker MLflow service |
| `MLFLOW_TRACKING_URI` | `http://localhost:5001` | MLflow server URL used by local Python commands |
| `MODEL_NAME` | `ieee_fraud_lgbm` | Registered model name |
| `CHAMPION_ALIAS` / `CANDIDATE_ALIAS` | `champion` / `candidate` | Registry aliases used for promotion |
| `SAMPLE_ROWS` | `300000` | Max transaction rows for `--data-source ieee` training |
| `SAMPLING_STRATEGY` | `time_ordered` | `time_ordered` (deterministic, span-preserving) or `random` |
| `SPLIT_STRATEGY` | `temporal` | `temporal` (default) or `random` (explicit smoke-test fallback) |
| `THRESHOLD_STRATEGY` | `best_f1` | `best_f1` \| `target_recall` \| `cost_based` \| `fixed` |
| `FALSE_NEGATIVE_COST` / `FALSE_POSITIVE_COST` | `25.0` / `1.0` | Used by the `cost_based` threshold strategy |
| `API_MAX_BATCH_SIZE` | `500` | Max records per `/predict` request |
| `API_KEY_ENABLED` / `API_KEY` | `false` / unset | Optional API-key auth (disabled by default for local dev) |
| `RATE_LIMIT_RPS` / `RATE_LIMIT_BURST` | `10` / `20` | nginx reverse-proxy rate limit (requests/sec/IP, burst) — see `docs/deployment.md` |

## Project layout

See `docs/architecture.md` for a full description. Top level:

```
src/config.py           single source of truth for all paths/settings
src/data/                ingest, deterministic sampling, structural validation
src/features/pipeline.py the shared ColumnAligner + ColumnTransformer
src/modeling/             temporal split, metrics, threshold selection, training entrypoint
src/registry/             promote.py (candidate->champion gate), compare.py (model diff report)
src/api/                  FastAPI service
src/monitoring/drift.py   reference-vs-batch drift report
tests/unit, tests/integration
```

## Running tests

```bash
pip install -r requirements-dev.txt
pytest                       # full suite, synthetic fixtures only — no real data needed
pytest --cov=src --cov-report=term-missing
```

## Troubleshooting

- **"Model not loaded" / `/ready` returns `503`** — train and promote a model,
  run `python -m src.deployment.lifecycle deploy`, then restart/recreate the API.
  Serving loads only the immutable version in deployment state; it never follows
  `champion` or a legacy registry stage.
- **Artifact permission errors (Docker profile)** — delete the `mlflow_db` / `minio_data` volumes and re-run `docker compose up -d`.

## License

MIT.
