# SPEC: AI Data Pipeline Platform — GCP

## 1. Project Overview

**Client:** AI/ML Startup (Full-time, 40hrs/week, 9AM–5PM PST)
**Goal:** Build a production AI data pipeline platform that collects, processes, evaluates, and serves LLM/ML model outputs on GCP.
**Stack:** Python, FastAPI, GCP (BigQuery, Cloud Run, Pub/Sub, Vertex AI, Cloud Storage, Cloud Functions), SQL, Docker.

---

## 2. Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         GCP PROJECT                                      │
│                                                                          │
│  ┌──────────────┐     ┌─────────────────┐     ┌───────────────────────┐  │
│  │  Client /    │────▶│  Cloud Run      │────▶│  BigQuery             │  │
│  │  Frontend    │     │  FastAPI Proxy  │     │  ┌─────────────────┐ │  │
│  └──────────────┘     │  (REST API)     │     │  │ model_predictions│ │  │
│                       └────────┬────────┘     │  │ eval_results    │ │  │
│                                │              │  │ ground_truth    │ │  │
│                                ▼              │  │ metrics_history │ │  │
│                       ┌─────────────────┐     │  └─────────────────┘ │  │
│                       │  Pub/Sub        │     └─────────────────────┘  │
│                       │  (streaming)    │                               │
│                       └────────┬────────┘                               │
│                                │                                         │
│              ┌─────────────────┼─────────────────┐                       │
│              ▼                 ▼                 ▼                       │
│     ┌────────────────┐ ┌────────────────┐ ┌─────────────────────┐       │
│     │ Cloud Functions│ │ Cloud Functions│ │ Vertex AI           │       │
│     │ (Data Ingestion)│ │(Eval Pipeline)│ │ (Model Serving)    │       │
│     └────────────────┘ └────────────────┘ └─────────────────────┘       │
│                                                                          │
│     ┌────────────────────────────────────────────────────────────────┐  │
│     │                    Cloud Storage (GCS)                         │  │
│     │   /raw-data   /processed   /eval-datasets   /model-artifacts   │  │
│     └────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Core Workstreams

### WS1 — REST API (Cloud Run + FastAPI)
- **Endpoints:** `POST /predict`, `GET /predictions`, `POST /eval-results`, `GET /metrics`
- **Auth:** IAM service accounts, API key middleware
- **Validation:** Pydantic models for all request/response payloads
- **Logging:** Cloud Logging integration, structured JSON logs

### WS2 — Data Ingestion Pipeline (Pub/Sub + Cloud Functions)
- **Batch ingestion:** GCS trigger → Cloud Function → BigQuery
- **Streaming ingestion:** Pub/Sub push → Cloud Function → BigQuery with watermarking
- **CDC:** Watermark-based incremental load (no full re-loads), timestamps for late-arrival handling

### WS3 — LLM/Eval Pipeline (Cloud Functions + BigQuery)
- **Evaluation triggers:** On new predictions, run evaluation Cloud Function
- **Metrics computed:** precision, recall, F1, FP/FN rates, latency, confidence distributions
- **Post-processing:** thresholding, rule-based corrections, smoothing
- **Version tracking:** model version, prompt version, data version in metrics_history

### WS4 — Analytics Layer (BigQuery + Built-in Reports)
- **Star schema:** fact_predictions, dim_models, dim_prompts, dim_evaluation_runs
- **Dashboards:** per-model performance, latency distributions, drift detection
- **SCD Type 2:** on dim_models and dim_prompts for historical tracking

### WS5 — Model Serving (Vertex AI)
- **Deployment:** Register models to Vertex AI, deploy to endpoints
- **A/B testing:** traffic splitting between model versions
- **Monitoring:** Vertex AI model monitoring for data drift

---

## 4. Data Model

### BigQuery Schema

**fact_predictions**
| Column | Type | Description |
|--------|------|-------------|
| prediction_id | STRING | PK |
| model_version | STRING |FK→dim_models |
| prompt_version | STRING | FK→dim_prompts |
| raw_output | STRING | LLM raw output |
| processed_output | STRING | Post-processed |
| confidence_score | FLOAT64 | 0-1 |
| latency_ms | INT64 | End-to-end ms |
| ingested_at | TIMESTAMP | Watermark |

**dim_models** (SCD Type 2)
| Column | Type |
|--------|------|
| model_id | STRING PK |
| model_name | STRING |
| provider | STRING |
| is_current | BOOL |

**dim_evaluation_runs**
| Column | Type |
|--------|------|
| run_id | STRING PK |
| eval_dataset_path | STRING |
| metrics_json | JSON |
| created_at | TIMESTAMP |

**eval_results**
| Column | Type |
|--------|------|
| result_id | STRING PK |
| prediction_id | STRING FK |
| precision | FLOAT64 |
| recall | FLOAT64 |
| f1_score | FLOAT64 |
| fp_rate | FLOAT64 |
| fn_rate | FLOAT64 |
| threshold_applied | FLOAT64 |

---

## 5. API Design

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /v1/predict | Submit prediction request to LLM |
| GET | /v1/predictions | List predictions (paginated, filterable) |
| GET | /v1/predictions/{id} | Get single prediction |
| POST | /v1/eval-results | Submit evaluation results |
| GET | /v1/metrics | Aggregated metrics (time-series) |
| GET | /v1/models | List registered models |
| POST | /v1/models | Register new model version |
| GET | /health | Health check |

---

## 6. Technical Decisions

1. **FastAPI on Cloud Run** — auto-scaling, pay-per-use, VPC connector for BigQuery access
2. **Pub/Sub for decoupling** — ingestion separated from processing; enables both batch and streaming
3. **Watermark-based CDC** — `ingested_at` timestamp column; incremental queries use `WHERE ingested_at > last_watermark`
4. **Star schema in BigQuery** — fact_predictions is the core table; dimension tables enable historical analysis without full re-loads
5. **SCD Type 2 on dims** — track model/prompt changes over time with valid_from/valid_to
6. **Cloud Functions for eval** — serverless, scales with prediction volume, no idle cost
7. **Vertex AI over raw deployment** — managed model serving, monitoring, versioning built-in

---

## 7. Out of Scope

- Client frontend development
- Mobile or desktop SDKs
- On-premise deployment
- Non-GCP cloud providers
- Real-time video/voice AI processing

---

## 8. Success Metrics

- API p99 latency < 500ms for prediction endpoint
- Data pipeline freshness < 5 min for streaming, < 1 hr for batch
- Evaluation coverage: 100% of predictions have eval results within 10 min
- Zero data loss on Pub/Sub dead-letter queue under normal load
- Dashboard reports load < 3 seconds