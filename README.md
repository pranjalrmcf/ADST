# ADST — Autonomous Data Science Team

A production-grade multi-agent AI system that performs end-to-end machine learning analysis autonomously — from raw data validation to deployment-ready reports — using only local, open-source tools with no cloud dependency.

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-green)](https://langchain-ai.github.io/langgraph/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLMs-orange)](https://ollama.com)
[![Tests](https://img.shields.io/badge/Tests-397%20passing-brightgreen)]()
[![License](https://img.shields.io/badge/License-MIT-yellow)]()

---

## What it does

Give ADST a CSV file and a business question. It handles everything else.

```bash
python main.py \
  --dataset data/loan.csv \
  --target loan_status \
  --question "Predict which loans will be charged off before maturity. Optimise for recall." \
  --task classification \
  --n-trials 20
```

ADST autonomously:

- Validates data quality across 7 checks and assigns a grade (A–F)
- Fingerprints the dataset with SHA-256 for vector memory retrieval
- Runs full EDA — distributions, correlations, outliers, class balance
- Engineers features deterministically from the data profile
- Detects data leakage in 3 layers: rule-based → statistical → LLM reasoning
- Trains models with Optuna hyperparameter optimization (GPU-accelerated)
- Evaluates, ranks, and critiques all models
- Generates a complete deployment architecture with drift detection strategy
- Stores an episode in ChromaDB vector memory for future runs
- Produces 9 HTML reports including an executive summary and monitoring plan

---

## Results

| Dataset | Model | F1 (weighted) | Leakage Caught | Time |
|---|---|---|---|---|
| Titanic (891 rows) | Random Forest | **0.816** | 3 false positives cleared | ~3 min |
| LendingClub (887K rows) | XGBoost (GPU) | **0.968** | 4 post-event columns flagged | ~10 min |

---

## Architecture

```
User Input (CSV + question)
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│                   LangGraph StateGraph                   │
│                                                         │
│  PLANNING      EXECUTION      REFLECTION    LEARNING    │
│  ─────────     ─────────      ──────────    ────────    │
│  Validate      Leakage        Reviewer      Learning    │
│  Profile    →  Detection   →  Architect  →  Self-Eval  │
│  Memory        [Gate]         RCA*           Reports    │
│  Retrieval     Experiment     [Gate]                    │
│  EDA           Evaluate                                 │
│  Feature Eng   [Gate]                                   │
└─────────────────────────────────────────────────────────┘
         │
         ▼
  9 HTML Reports + Trained Model + ChromaDB Episode
```

*RCA fires only when model underperforms threshold

### 13 Agents

| Agent | Phase | LLM? | Purpose |
|---|---|---|---|
| DataValidation | Planning | No | 7 quality checks, grade A–F |
| DatasetProfiling | Planning | No | SHA-256 fingerprint, column stats |
| MemoryRetrieval | Planning | No | ChromaDB semantic + fingerprint lookup |
| EDA | Planning | No | Distributions, correlations, 5 plot types |
| FeatureEngineering | Planning | No | Deterministic sklearn ColumnTransformer |
| LeakageDetection | Execution | **Yes (deepseek-r1)** | 3-layer leakage scan |
| Experimentation | Execution | No | Optuna HPO + sklearn/XGBoost |
| Evaluation | Execution | No | Model ranking, underperformance check |
| Reviewer | Reflection | **Yes (deepseek-r1)** | LLM-as-Judge across 6 dimensions |
| MLArchitect | Reflection | Yes (llama3.1) | Deployment + drift + monitoring strategy |
| RCA | Reflection | Yes (llama3.1) | Root cause analysis when model fails |
| Learning | Learning | No | Experience scoring, ChromaDB episode storage |
| SelfEvaluation | Learning | No | Agent scorecards, longitudinal KPIs |

**Only 3–7 LLM calls per full pipeline run.** Every structural decision is pure Python with a deterministic fallback.

### MCP Tool Protocol

Agents never access storage directly. All I/O goes through 5 MCP servers:

| Server | Tools | Purpose |
|---|---|---|
| File MCP | read_dataset, write_artifact | Load CSV/XLSX, save reports |
| SQLite MCP | upsert, query, fetch_analysis | Persist all results (13 tables) |
| MLflow MCP | start_run, log_metrics | Experiment tracking |
| Memory MCP | store_memory, retrieve_similar | ChromaDB vector operations |
| Plot MCP | save_plot, get_plot | Persist matplotlib figures |

### 3-Layer Leakage Detection

```
All columns
    │
    ▼
Layer 1: Rule-Based (7 rules, zero ML cost)
    ID patterns, datetime patterns, high correlation,
    near-zero variance, unique identifiers, post-event
    names, future variable names
    │
    ├── Flagged → Layer 3
    └── Clean   ──────────┐
                          ▼
                Layer 2: Statistical
                    Mutual Information >= 0.85
                    Single-feature AUC >= 0.98
                          │
                          ├── Flagged → Layer 3
                          └── Clean → Safe ✅
                                    │
                                    ▼
                          Layer 3: LLM Reasoning
                              deepseek-r1:14b reasons
                              about each flagged column
                              in business context
                              verdict: leak | safe | uncertain
```

---

## Quick Start

### 1. Install Ollama and pull models

```bash
# Linux / macOS
curl -fsSL https://ollama.com/install.sh | sh

# Windows: download from https://ollama.com/download
```

```bash
ollama pull llama3.1:8b
ollama pull deepseek-r1:14b
ollama pull bge-m3
```

### 2. Install ADST

```bash
git clone <repo>
cd adst

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure

Update `config.yaml` with your models:

```yaml
models:
  leakage_detection_agent: deepseek-r1:14b
  reviewer_agent:          deepseek-r1:14b
  # all others:
  data_validation_agent:     llama3.1:8b
  dataset_profiling_agent:   llama3.1:8b
  eda_agent:                 llama3.1:8b
  feature_engineering_agent: llama3.1:8b
  experimentation_agent:     llama3.1:8b
  evaluation_agent:          llama3.1:8b
  architect_agent:           llama3.1:8b
  rca_agent:                 llama3.1:8b
  learning_agent:            llama3.1:8b
  self_evaluation_agent:     llama3.1:8b

ollama:
  base_url:        "http://localhost:11434"
  embedding_model: "bge-m3:latest"
```

### 4. Run

**CLI:**
```bash
python main.py \
  --dataset data/titanic.csv \
  --target Survived \
  --question "Predict which passengers survived the Titanic disaster." \
  --task classification \
  --n-trials 10
```

**Streamlit UI:**
```bash
streamlit run src/ui/app.py
# Open http://localhost:8501
```

**Docker (GPU):**
```bash
docker compose up
```

**Docker (CPU):**
```bash
docker compose --profile cpu up
```

---

## Configuration

All settings live in `config.yaml`. Key options:

| Setting | Default | What it controls |
|---|---|---|
| `experimentation.n_trials` | 20 | Optuna HPO trials per model |
| `experimentation.cv_folds` | 5 | Cross-validation folds |
| `experimentation.classification_candidates` | LR, RF, XGBoost | Which models to train |
| `workflow.human_approval_mode` | false | Pause at 3 gates for manual review |
| `leakage.llm_reasoning.enabled` | true | Enable Layer 3 LLM reasoning |
| `leakage.statistical.mutual_info_threshold` | 0.85 | MI flag threshold |
| `evaluation.underperformance_threshold.classification_f1` | 0.55 | Triggers RCA |
| `memory.min_experience_score` | 0.3 | Episodes below this not retrieved |

### GPU acceleration (XGBoost)

ADST auto-detects NVIDIA GPU via `nvidia-smi`. If found, XGBoost runs with `device="cuda"` and `tree_method="hist"` automatically. No configuration needed.

To use only XGBoost (recommended for large datasets):
```yaml
experimentation:
  classification_candidates:
    - xgboost
  n_trials: 10
  cv_folds: 3
```

---

## Human Approval Gates

Set `human_approval_mode: true` in `config.yaml` to pause at three checkpoints:

| Gate | When | Shows |
|---|---|---|
| post_leakage | After leakage scan | Risk score, flagged columns |
| post_evaluation | After model ranking | Best model, F1 score |
| post_review | After reviewer critique | Verdict, recommendations |

CLI prompts `[A]pprove / [R]eject / [M]odify`. Streamlit shows an interactive widget.

---

## Reports

After each run, 9 HTML reports are saved to `artifacts/reports/<analysis_id>/`:

| Report | Contents |
|---|---|
| `executive_summary.html` | KPI dashboard: F1, leakage risk, reviewer verdict, experience score |
| `data_quality_report.html` | Column-level issues, grade A–F |
| `eda_report.html` | Distributions, correlations, outliers, class balance |
| `leakage_report.html` | Per-column leakage verdict with LLM reasoning |
| `model_comparison_report.html` | All models ranked by primary metric |
| `evaluation_report.html` | Full metric suite: F1, precision, recall, AUC, confusion matrix |
| `deployment_architecture.html` | Mermaid deployment + serving diagrams |
| `monitoring_plan.html` | PSI drift detection, alerting thresholds, retraining strategy |
| `learning_report.html` | Experience score breakdown, agent scorecards |

Open the executive summary directly:
```bash
# Windows
start artifacts\reports\<analysis_id>\executive_summary.html

# macOS
open artifacts/reports/<analysis_id>/executive_summary.html
```

---

## Memory System

ADST gets smarter with each run through a 3-tier memory architecture:

**Short-term** — in-process Python dict, cleared after each run.

**Episodic** — ChromaDB persistent collection. Each completed run stores a vector embedding of the analysis summary. On the next run with a similar dataset, relevant past episodes are retrieved and surfaced as context. Retrieval uses SHA-256 fingerprint matching first (exact dataset match), then semantic similarity.

**Semantic** — ChromaDB collection of ML best practices and strategy templates. Pre-seeded with 10 domain knowledge items. Top-quartile runs automatically contribute named strategy templates (e.g., `credit_risk_xgb_template`) that future runs can apply.

---

## Evaluation System

ADST evaluates itself at 5 levels:

| Level | Method | Output |
|---|---|---|
| Model | F1/R², confusion matrix, ROC AUC | Per-model scorecard |
| LLM-as-Judge | deepseek-r1 critique across 6 dimensions | Reviewer score 0–1 |
| Agent scorecards | Deterministic rubric: task success, quality, tool accuracy | Per-agent score |
| Experience score | Weighted formula: completion + model metric + leakage + reviewer + latency | Run score 0–1 |
| Workflow evaluator | 12 pipeline assertions | Pass/fail CI gate |

**Experience score formula:**
```
score = 0.25 × task_completion
      + 0.30 × best_model_metric
      + 0.20 × leakage_cleanliness
      + 0.15 × reviewer_acceptance
      - 0.10 × latency_penalty
```

---

## Project Structure

```
adst/
├── main.py                     # CLI entrypoint
├── config.yaml                 # All runtime configuration
├── src/
│   ├── agents/                 # 13 agent implementations
│   ├── core/                   # config, types, enums, exceptions, logging
│   ├── database/               # SQLite migrations (13 tables), models
│   ├── evaluation/             # experience scorer, longitudinal tracker, replay
│   ├── graph/                  # LangGraph workflow, nodes, conditions
│   ├── mcp/                    # 5 MCP servers + registry
│   ├── memory/                 # ChromaDB episodic + semantic, embedder
│   ├── ml/                     # task detector, fingerprint, leakage, preprocessor, trainer
│   ├── observability/          # LangSmith, OpenTelemetry, spans, metrics
│   ├── reports/                # 9 HTML report builders
│   └── ui/                     # Streamlit 8-page app + components
├── tests/
│   ├── unit/                   # 300+ unit tests
│   └── integration/            # Per-phase + full e2e tests
├── docker-compose.yml          # GPU / CPU / MLflow profiles
├── Dockerfile
└── requirements.txt
```

---

## Running Tests

```bash
# Full suite (397 tests)
pytest tests/ -q

# Unit tests only (fast, ~5s)
pytest tests/unit/ -q

# Integration tests
pytest tests/integration/ -q
```

---

## Technology Stack

| Category | Technology |
|---|---|
| Orchestration | LangGraph StateGraph |
| LLM Runtime | Ollama (llama3.1:8b, deepseek-r1:14b) |
| ML Training | scikit-learn, XGBoost |
| HPO | Optuna (TPE sampler) |
| Vector DB | ChromaDB |
| Structured DB | SQLite + aiosqlite |
| Experiment Tracking | MLflow |
| UI | Streamlit + Plotly |
| Observability | OpenTelemetry + LangSmith |
| Containerization | Docker + Compose |
| Testing | pytest + pytest-asyncio (397 tests) |

---

## Resume Pointer

**ADST — Autonomous Data Science Team** | Python, LangGraph, MCP, A2A, Ollama, XGBoost, ChromaDB, SQLite, MLflow, Optuna, Streamlit, OpenTelemetry

Architected a 13-agent autonomous ML system with LangGraph orchestration, MCP tool protocol, and A2A messaging; features 3-layer leakage detection (rule → statistical → LLM-as-Judge), Optuna HPO, multi-dimensional self-evaluation (agent scorecards, experience scoring, longitudinal KPI tracking), ChromaDB episodic memory with SHA-256 fingerprint retrieval, and auto-generated deployment reports with Mermaid architecture diagrams.

---

## License

MIT
