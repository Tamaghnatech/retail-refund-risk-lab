<div align="center">

<img src="docs/assets/charts/hero.svg" alt="Refund Risk Decision System" width="100%">

<br>

![Python](https://img.shields.io/badge/Python-3.12-c91f28?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Decision_API-c91f28?style=for-the-badge&logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Risk_Ranking-c91f28?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Control_Room-c91f28?style=for-the-badge&logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-11_Passing-1f9d55?style=for-the-badge)
![Ruff](https://img.shields.io/badge/Ruff-Clean-1f9d55?style=for-the-badge)

### A portfolio-safe reconstruction of an end-to-end retail refund-risk platform

Real transaction lineage. Explicitly simulated fraud outcomes.  
XGBoost ranking. Deterministic policy. Hybrid decisions. Auditable API controls.

</div>

---

## Read this first

This repository is an independent engineering demonstrator.

It does **not** contain source code, customer records, business rules, model artifacts, internal thresholds or reported production results from Nordstrom or any other retailer.

The evidence boundary is explicit:

| Component | Provenance |
|---|---|
| Retail transaction lines | Real, public UCI Online Retail data |
| Purchase history | Derived from UCI transactions |
| Cancellation events | Observed UCI cancellations |
| Purchase-to-cancellation linkage | Deterministically reconstructed |
| Customer behavioural history | Derived chronologically from UCI events |
| Fraud labels | Semi-synthetic simulation |
| Receipt and identity signals | Semi-synthetic simulation |
| Item-condition and account-link signals | Semi-synthetic simulation |
| Performance metrics | Reproducible engineering-benchmark results |
| Retailer production performance | Not represented |

This project demonstrates system-design and MLOps patterns while preserving a strict boundary between public evidence, simulated context and professional experience.

---

## Why this system exists

A fraud model is not a decision system.

A production-grade refund platform must answer several different questions:

1. Can the return be linked to a legitimate earlier purchase?
2. Is the learned model detecting an unusual behavioural pattern?
3. Did an explicit policy or protective rule fire?
4. Does the evidence justify approval, review or restriction?
5. Can the decision be explained, versioned and reproduced?
6. Can the service remain safe when the model is missing or unavailable?

This project implements that complete control path at miniature scale.

---

## System at a glance

| Layer | Implementation |
|---|---|
| Public source | UCI Online Retail dataset |
| Event construction | Pandas invoice and cancellation aggregation |
| Purchase attribution | Customer, SKU, quantity, price and temporal linkage |
| Behavioural features | Historical purchase and cancellation statistics |
| Simulated context | Reproducible seeded operational risk scenarios |
| Baseline | Class-weighted logistic regression |
| Learned ranker | XGBoost classifier |
| Deterministic control | Versioned YAML heuristic policy |
| Hybrid controller | Weighted model and policy evidence |
| Serving | FastAPI |
| Validation | Pydantic |
| Auditability | Structured decision telemetry |
| Monitoring surface | Streamlit and Plotly |
| Quality controls | Ruff and Pytest |
| Artifact management | Versioned metadata and generated model artifacts |

---

## End-to-end architecture

```mermaid
flowchart TD
    A["UCI retail transactions"] --> B["Invoice event builder"]
    B --> C["Cancellation extraction"]
    C --> D["Purchase attribution"]
    D --> E["Chronological customer history"]

    E --> F["Real-derived feature layer"]
    F --> G["Seeded context simulation"]
    G --> H["Temporal train / validation / test split"]

    H --> I["Logistic baseline"]
    H --> J["XGBoost ranker"]
    H --> K["YAML policy engine"]

    J --> L["Model evidence"]
    K --> M["Policy evidence"]
    L --> N["Hybrid controller"]
    M --> N

    N --> O{"Decision route"}
    O --> P["APPROVE"]
    O --> Q["MANUAL_REVIEW"]
    O --> R["RESTRICT"]

    N --> S["FastAPI response"]
    S --> T["Structured audit event"]
    S --> U["Streamlit control room"]
```

The model contributes risk-ranking evidence. It does not independently create a hard restriction. Deterministic protections and hard blocks remain visible in the final decision path.

---

## Dataset construction

The source is the public [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail), dataset 352.

### Observed source profile

| Measure | Value |
|---|---:|
| Transaction lines | 541,909 |
| Invoice events | 25,898 |
| Purchase events | 22,062 |
| Cancellation events | 3,836 |
| Product cancellation lines | 8,539 |
| Purchase-linked cancellation lines | 7,508 |
| Line-level linkage rate | 87.93% |
| Eligible refund requests | 3,383 |
| Source countries | 38 |

A cancellation is an observed operational event. It is **not** treated as proof of fraud.

### Purchase attribution

Each eligible cancellation is evaluated against earlier purchases using:

- Customer identity
- Product or SKU
- Cancelled quantity
- Historical purchase quantity
- Unit-price compatibility
- Event chronology
- Exact-reversal behaviour
- High-confidence linkage rules

The linkage layer produces interpretable values such as:

- `matched_line_ratio`
- `matched_quantity_ratio`
- `matched_value_ratio`
- `exact_reversal_ratio`
- `median_days_since_purchase`
- `original_purchase_count`
- `linkage_status`

This prevents the model from treating every large cancellation as inherently suspicious.

---

## Feature provenance

<img src="docs/assets/charts/feature-provenance.svg" alt="Real-derived and simulated feature provenance" width="100%">

The training contract contains:

- **15 real-derived features** built from public transaction history
- **7 simulated operational features** unavailable in the source dataset

### Real-derived features

- Refund value
- Line and SKU counts
- Unit volume
- Previous purchase count
- Previous cancellation count
- Historical cancellation rate
- Historical cancelled-value ratio
- Purchase-linkage ratios
- Exact reversal ratio
- Days since purchase
- Customer tenure
- Time since previous event

### Simulated operational context

- Receipt presence
- Identity mismatch
- Condition mismatch
- Linked accounts in 30 days
- Returns in 30 days
- Delivery-scan consistency
- Return channel

The simulation uses a fixed random seed and writes a manifest describing the target, provenance and excluded identifiers.

### Semi-synthetic training profile

| Measure | Value |
|---|---:|
| Modelling records | 3,383 |
| Legitimate outcomes | 3,245 |
| Simulated fraud outcomes | 138 |
| Simulated fraud prevalence | 4.08% |
| Simulation seed | 42 |

Simulated scenarios include item switching, return velocity, receipt abuse, identity abuse and policy gaming.

---

## Temporal evaluation design

Random splitting would leak later customer behaviour into earlier observations.

This project sorts events chronologically and creates:

| Split | Records | Simulated fraud | Fraud rate |
|---|---:|---:|---:|
| Train | 2,029 | 88 | 4.34% |
| Validation | 677 | 24 | 3.55% |
| Test | 677 | 26 | 3.84% |

The validation split is used to select operating thresholds. The final test split remains chronologically later.

The positive-class training weight is `22.06`, reflecting the deliberately imbalanced classification problem.

---

## Model and controller comparison

<img src="docs/assets/charts/benchmark-comparison.svg" alt="Benchmark comparison across logistic regression, XGBoost, heuristics and hybrid controller" width="100%">

### Test-set results

| System | ROC-AUC | PR-AUC | Precision | Recall | F1 | Review rate |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.9602 | 0.8495 | 0.6364 | 0.8077 | 0.7119 | 4.87% |
| XGBoost | 0.9926 | 0.9192 | 0.5854 | 0.9231 | 0.7164 | 6.06% |
| Heuristic policy | 0.8788 | 0.6195 | 0.7143 | 0.5769 | 0.6383 | 3.10% |
| Hybrid controller | 0.9867 | 0.7829 | 0.6154 | 0.9231 | **0.7385** | **5.76%** |

All outcomes in this table are evaluated against the semi-synthetic target.

### Interpretation

- Logistic regression provides a strong interpretable baseline.
- XGBoost produces the strongest pure ranking performance.
- The heuristic policy is more precise but misses more simulated fraud.
- The hybrid controller preserves XGBoost recall while improving final F1.
- Hybrid PR-AUC is not expected to exceed the raw ranker because policy transformations and hard rules optimize operational routing rather than ranking purity.

The hybrid system detected 24 of 26 simulated fraudulent test records while routing 39 of 677 records away from automatic approval.

---

## Error profile

<img src="docs/assets/charts/confusion-matrices.svg" alt="Confusion matrices for each evaluated system" width="100%">

### Hybrid test result

| Outcome | Count |
|---|---:|
| True positive | 24 |
| False positive | 15 |
| False negative | 2 |
| True negative | 636 |

The approved route contained two simulated fraudulent records. This is intentionally visible rather than hidden behind a single aggregate score.

---

## XGBoost as evidence, not authority

<img src="docs/assets/charts/feature-importance.svg" alt="XGBoost feature importance" width="100%">

The leading model features include:

- Return velocity
- Item-condition mismatch
- Linked-account activity
- Receipt presence
- Identity mismatch
- Delivery-scan consistency
- Return channel
- Purchase-linkage strength
- Exact reversal behaviour

Feature importance describes the fitted benchmark model. It does not establish causal relationships.

The model artifact receives a deterministic fingerprint:

```text
xgboost-9f00b2ced411
```

This identifier is returned by readiness and scoring responses, allowing each decision to be tied to its model artifact.

---

## Deterministic policy engine

The policy layer is configured in:

```text
config/heuristics.yaml
```

It is loaded as a versioned operating contract:

```text
Policy: refund-risk-policy
Version: 1.0.0
Manual review threshold: 25
Restriction threshold: 70
```

<img src="docs/assets/charts/policy-rule-activity.svg" alt="Deterministic policy rule activity" width="100%">

Example controls include:

- Exact-reversal protection
- Repeated-cancellation pattern
- Unlinked product return
- New-customer high-value return
- Linked-account cluster
- Extreme return velocity
- Receiptless high-value return
- Identity and condition mismatch
- Possible item switch

A single request may trigger multiple rules. Every triggered rule is returned as part of the decision explanation.

---

## Hybrid decision controller

The controller combines learned and deterministic evidence:

```text
Model weight:              0.72
Heuristic weight:          0.28
Manual-review threshold:  47.20
Restriction threshold:    70.00
```

The final action is not merely a weighted average.

It also enforces behavioural invariants:

1. An exact, well-linked reversal can reduce heuristic risk.
2. A deterministic hard block overrides a low model output.
3. Model evidence alone cannot create a hard restriction.
4. Restriction requires policy support or an explicit hard-block condition.
5. Invalid hybrid-weight configurations are rejected.

<img src="docs/assets/charts/decision-routing.svg" alt="Hybrid decision routing and simulated fraud concentration" width="100%">

### Decision quality

| Route | Records | Simulated fraud | Simulated fraud rate |
|---|---:|---:|---:|
| APPROVE | 638 | 2 | 0.31% |
| MANUAL_REVIEW | 19 | 9 | 47.37% |
| RESTRICT | 20 | 15 | 75.00% |

These concentrations demonstrate controller behaviour against the simulated target. They do not represent retailer production rates.

---

## Two decisions worth inspecting

### 1. A £168,469 exact reversal is protected

The largest cancellation in the temporal test set is:

```text
Invoice:             C581484
Value:               £168,469.60
Matched value ratio: 1.0
Exact reversal ratio: 1.0
Heuristic raw score: -30.0
Hard block:          false
Decision:            APPROVE
Rule:                EXACT_REVERSAL_PROTECTION
```

The event reverses an attributable earlier purchase at matching quantity and value. A naïve high-value rule would incorrectly flag it.

The system protects it through purchase lineage rather than through a manually inserted exception for one particular invoice.

### 2. A hard block overrides an inconclusive model

A live API demonstration produced:

```json
{
  "event_id": "HIGH-RISK-DEMO-001",
  "decision": "RESTRICT",
  "reason": "A deterministic hard-block rule fired.",
  "scores": {
    "model_output": 0.1041422188,
    "model_evidence": 39.9600609001,
    "heuristic_raw_score": 130.0,
    "heuristic_score": 100.0,
    "hybrid_score": 65.1712438481
  },
  "hard_block": true,
  "triggered_rules": [
    "IDENTITY_AND_CONDITION_MISMATCH",
    "POSSIBLE_ITEM_SWITCH",
    "UNLINKED_PRODUCT_RETURN"
  ]
}
```

The hybrid score is below the normal restriction threshold of 70. The decision is still `RESTRICT` because a deterministic hard-block condition fired.

Statistical uncertainty does not neutralize an explicit safety control.

---

## FastAPI decision service

The API exposes three principal endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Process liveness independent of model readiness |
| `GET` | `/ready` | Model and policy readiness |
| `POST` | `/v1/score` | Hybrid refund-risk decision |

Start the service:

```bash
uv run uvicorn refund_fraud.api:app --reload
```

Open the generated API documentation:

```text
http://127.0.0.1:8000/docs
```

### Liveness

```bash
curl http://127.0.0.1:8000/health
```

```json
{
  "status": "UP"
}
```

### Readiness

```bash
curl http://127.0.0.1:8000/ready
```

```json
{
  "status": "READY",
  "model_loaded": true,
  "policy_loaded": true,
  "model_version": "xgboost-9f00b2ced411",
  "policy_version": "1.0.0"
}
```

Liveness remains independent from model readiness, allowing an orchestrator to distinguish a running process from a service capable of scoring.

### API safeguards

- Strict Pydantic request validation
- Unknown-field rejection
- Request-ID propagation
- Model-version reporting
- Policy-version reporting
- Decision-controller version reporting
- Structured audit telemetry
- No customer payloads written into audit events
- Explicit unavailable-runtime response
- Separate liveness and readiness semantics

---

## Local control room

The Streamlit dashboard exposes six engineering views:

1. Overview
2. Model comparison
3. Decision control
4. Data provenance
5. Live scorer
6. Architecture

Start it with:

```bash
uv run streamlit run dashboard/app.py
```

Then open:

```text
http://localhost:8501
```

### Control-room overview

The overview presents the evidence path, benchmark headline metrics and six-stage decision architecture.

<p align="center">
  <img
    src="docs/assets/screenshots/dashboard-overview.png"
    alt="Refund risk control-room overview"
    width="100%"
  >
</p>

### Model intelligence

XGBoost remains a risk-ranking component rather than an autonomous decision authority. The interface exposes feature importance and test-label separation rather than hiding the model behind one score.

<p align="center">
  <img
    src="docs/assets/screenshots/dashboard-model.png"
    alt="XGBoost feature importance and model analysis"
    width="100%"
  >
</p>

### Decision control

The controller view compares operational route volume, simulated-fraud concentration and deterministic policy activity.

<p align="center">
  <img
    src="docs/assets/screenshots/dashboard-control.png"
    alt="Hybrid decision routing and deterministic policy analysis"
    width="100%"
  >
</p>

### Data provenance

The provenance view explicitly separates real-derived transaction features from simulated operational context.

<p align="center">
  <img
    src="docs/assets/screenshots/dashboard-provenance.png"
    alt="Real-derived and simulated model-feature provenance"
    width="100%"
  >
</p>

### Architecture and migration target

The architecture view connects the local decision system to a sanitized AWS and Airflow to Vertex AI productionization blueprint.

<p align="center">
  <img
    src="docs/assets/screenshots/dashboard-architecture.png"
    alt="Decision-system architecture and Vertex AI migration mapping"
    width="100%"
  >
</p>

> The Live Scorer uses the same serialized XGBoost artifact, YAML policy and hybrid controller as the FastAPI service. Its screenshot will be added after the remaining presentation defect is corrected.

The dashboard reads generated evaluation artifacts. It does not recompute or replace the evaluation pipeline.

---

## AWS and Airflow to Vertex AI target mapping

The repository runs locally. The following is a productionization blueprint, not a claim that cloud infrastructure is deployed from this codebase.

| Legacy responsibility | GCP target |
|---|---|
| Airflow feature jobs | Vertex AI Pipelines or Cloud Composer |
| S3 transaction storage | Cloud Storage |
| Athena or warehouse SQL | BigQuery |
| Custom batch training | Vertex AI Custom Training |
| Experiment tuning | Vertex AI Vizier |
| Local model artifact | Vertex AI Model Registry |
| Custom scoring service | Vertex AI Endpoint or Cloud Run |
| Scheduled orchestration | Vertex AI Pipelines and Workflows |
| CloudWatch metrics | Cloud Monitoring |
| Central application logs | Cloud Logging |
| Deployment alerting | Monitoring notification channels |
| Manual model replacement | Versioned model promotion |
| Direct production switch | Canary deployment and rollback |

### Target deployment flow

```mermaid
flowchart TD
    A["BigQuery feature tables"] --> B["Vertex AI Pipeline"]
    B --> C["Data validation"]
    C --> D["Custom Training"]
    D --> E["Model evaluation"]

    E --> F{"Quality gates pass?"}
    F -->|No| G["Stop and alert"]
    F -->|Yes| H["Model Registry"]

    H --> I["Canary endpoint"]
    I --> J["Monitoring window"]
    J --> K{"Operational gates pass?"}

    K -->|No| L["Rollback"]
    K -->|Yes| M["Promote model"]
```

The deterministic policy remains independently versioned from the model so that policy changes do not require model retraining.

---

## Reproduce the project

### Requirements

- Python 3.12
- [`uv`](https://docs.astral.sh/uv/)
- Internet access for the public UCI dataset
- OpenMP runtime for XGBoost on macOS

Install OpenMP on Apple Silicon macOS if necessary:

```bash
brew install libomp
```

### Install dependencies

```bash
git clone https://github.com/Tamaghnatech/retail-refund-risk-lab.git
cd retail-refund-risk-lab

uv sync --all-groups
```

### Execute the complete pipeline

```bash
uv run python scripts/download_data.py
uv run python scripts/build_dataset.py
uv run python scripts/inspect_cancellations.py
uv run python scripts/build_return_links.py
uv run python scripts/generate_training_data.py
uv run python scripts/train.py
uv run python scripts/evaluate_heuristics.py
uv run python scripts/evaluate_hybrid.py
uv run python scripts/export_readme_assets.py
```

### Verify quality

```bash
uv run ruff check .
uv run pytest -q
```

Expected result:

```text
11 passed
```

### Start the API

```bash
uv run uvicorn refund_fraud.api:app --reload
```

### Start the dashboard

In a second terminal:

```bash
uv run streamlit run dashboard/app.py
```

---

## Generated artifacts

The following files are produced locally and intentionally excluded from Git:

```text
artifacts/
├── feature_importance.csv
├── heuristic_metrics.json
├── heuristic_test_results.csv
├── hybrid_metrics.json
├── hybrid_test_results.csv
├── logistic_pipeline.joblib
├── model_metrics.json
├── test_predictions.csv
└── xgboost_pipeline.joblib
```

Raw and processed datasets are also excluded.

This keeps the repository lightweight and requires published results to remain reproducible from the documented source and scripts.

Permanent README SVGs are generated from those artifacts and committed under:

```text
docs/assets/charts/
```

---

## Repository structure

```text
retail-refund-risk-lab/
├── config/
│   └── heuristics.yaml
├── dashboard/
│   ├── .streamlit/
│   │   └── config.toml
│   └── app.py
├── data/
│   ├── processed/
│   └── raw/
├── docs/
│   └── assets/
│       ├── charts/
│       └── screenshots/
├── scripts/
│   ├── build_dataset.py
│   ├── build_return_links.py
│   ├── download_data.py
│   ├── evaluate_heuristics.py
│   ├── evaluate_hybrid.py
│   ├── export_readme_assets.py
│   ├── generate_training_data.py
│   ├── inspect_cancellations.py
│   └── train.py
├── src/
│   └── refund_fraud/
│       ├── api.py
│       ├── data.py
│       ├── decision.py
│       ├── features.py
│       ├── heuristics.py
│       ├── linkage.py
│       ├── model.py
│       ├── monitoring.py
│       ├── runtime.py
│       ├── schemas.py
│       └── simulation.py
├── tests/
│   ├── test_api.py
│   ├── test_decision.py
│   └── test_heuristics.py
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## Tested invariants

The automated suite verifies behaviour including:

- Health remains independent of runtime readiness
- Model and policy artifacts load successfully
- Exact reversals remain protected
- Hard blocks override low model evidence
- Model evidence alone cannot create a hard restriction
- Restrictions require corroborating policy evidence
- Invalid hybrid weights are rejected
- Invalid API requests are rejected
- Unknown request fields are rejected
- Version metadata is returned
- Scoring responses remain explainable

Run:

```bash
uv run pytest -v
```

---

## Engineering decisions

### Why XGBoost?

The dataset is tabular, heterogeneous, imbalanced and dominated by nonlinear interactions. XGBoost is an appropriate ranker for that evidence shape while remaining operationally tractable.

### Why retain logistic regression?

A strong baseline detects whether model complexity is earning its place. It also provides a useful failure-analysis reference.

### Why use chronological splitting?

Refund decisions occur in time. A random split could expose the model to future behaviour from the same customer.

### Why use a separate policy engine?

Some controls represent policy or safety requirements rather than learned statistical relationships. They must remain inspectable and independently versioned.

### Why protect exact reversals?

Large refund value alone is not sufficient evidence of abuse. A strongly linked reversal can be both financially large and operationally legitimate.

### Why simulate fraud outcomes?

The public dataset contains cancellations but no confirmed fraud labels. Calling every cancellation fraud would create a dishonest target. Simulation preserves a clear boundary between observed behaviour and experimental outcomes.

### Why exclude generated artifacts?

A fresh clone should reproduce the artifacts from source rather than trusting unexplained binaries.

---

## Limitations

This project does not claim to solve production fraud detection.

Important limitations include:

- Fraud outcomes are simulated.
- The UCI dataset represents one historical retail setting.
- Operational features are simplified.
- No protected-class or fairness analysis is performed.
- Monetary costs are not fully calibrated.
- Analyst-review capacity is represented through review rate only.
- No live feature store is deployed.
- No cloud infrastructure is provisioned by this repository.
- No production retailer data is included.
- Model performance should not be generalized beyond this benchmark.

A production deployment would additionally require:

- Label-quality governance
- Cost-sensitive threshold selection
- Fairness and disparate-impact review
- Feature freshness guarantees
- Online/offline consistency checks
- Human-review feedback loops
- Drift and data-quality monitoring
- Access control and encryption
- Incident response
- Canary deployment and rollback
- Model and policy approval workflows

---

## Data attribution

The transaction source is:

> Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository.

- Dataset: [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)
- DOI: [10.24432/C5BW33](https://doi.org/10.24432/C5BW33)
- Dataset license: CC BY 4.0

Fraud labels and operational risk context in this repository are independently simulated and are not part of the UCI dataset.

---

## Author

**Tamaghna Nag**  
Senior AI/ML Engineer

Specializing in production machine learning, evaluation, governance, cloud-native MLOps and decision systems.

- Portfolio: [tamaghnatech.in](https://tamaghnatech.in/)
- GitHub: [Tamaghnatech](https://github.com/Tamaghnatech)
- LinkedIn: [tamaghna-nag-100861160](https://www.linkedin.com/in/tamaghna-nag-100861160/)

---

<div align="center">

### A score suggests. A policy constrains. A system decides.

Built as an engineering demonstrator with explicit provenance and reproducible evidence.

</div>