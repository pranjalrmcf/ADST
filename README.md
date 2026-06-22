# Autonomous Data Science Team (ADST)

A production-grade multi-agent system that performs end-to-end ML analysis on any CSV/XLSX dataset using only local, open-source tools. No cloud required.

## What it does

Given a dataset and a business question, ADST runs a 13-agent pipeline that:

1. **Validates** data quality (7 checks, A–F grading)
2. **Profiles** the dataset and computes a SHA-256 fingerprint for memory retrieval
3. **Retrieves** relevant past experiences from vector memory
4. **Performs EDA** (distributions, correlations, outliers, class balance, 5 plot types)
5. **Engineers features** deterministically from the dataset profile
6. **Detects leakage** in 3 layers: rule-based → statistical → LLM (deepseek-r1:14b)
7. **Trains models** via Optuna HPO (LogisticRegression, RandomForest, XGBoost)
8. **Evaluates** models and ranks by F1/R² with a full comparison table
9. **Reviews** the pipeline across 6 dimensions (deepseek-r1:14b)
10. **Architects** deployment + monitoring + drift detection strategy
11. **Runs RCA** when models underperform (deterministic + qwen3:8b narrative)
12. **Learns** from the run, stores episode in ChromaDB, extracts strategy templates
13. **Generates 10 HTML reports** including an Executive Summary and Mermaid deployment diagrams

---

## Quick Start

### 1. Install Ollama and pull models

```bash
# Linux / macOS
curl -fsSL https://ollama.com/install.sh | sh

# Windows: download from https://ollama.com/download

ollama pull qwen3:14b
ollama pull qwen3:8b
ollama pull deepseek-r1:14b
ollama pull nomic-embed-text
```

### 2. Install ADST

```bash
git clone <repo>
cd adst

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 3. Configure (optional)

```bash
cp .env.example .env
# Add LANGCHAIN_API_KEY for LangSmith tracing (optional)
# Edit config.yaml to change models, thresholds, or paths
```

### 4a. CLI

```bash
python main.py \
  --dataset data/your_file.csv \
  --target target_column \
  --question "Predict loan defaults while maximising recall"

# With human approval gates (pauses at 3 checkpoints):
python main.py --dataset data/credit.csv --target default \
  --question "Predict credit defaults" --approval-mode

# Faster dev run (fewer HPO trials, lighter models):
python main.py --dataset data/iris.csv --target species \
  --question "Classify iris species" --n-trials 5
```

### 4b. Streamlit UI

```bash
streamlit run src/ui/app.py
# Open http://localhost:8501
```

### 4c. Docker (GPU)

```bash
docker compose up
# Open http://localhost:8501
```

```bash
# CPU-only (no GPU):
docker compose --profile cpu up
```

---

## Configuration

All settings live in `config.yaml`. Key sections:

| Section | What it controls |
|---|---|
| `models` | Which Ollama model each agent uses |
| `workflow.human_approval_mode` | Enable/disable approval gates |
| `experimentation` | CV folds, test size, Optuna trials |
| `leakage` | Rule/stat/LLM thresholds |
| `evaluation.underperformance_threshold` | When to trigger RCA |
| `memory` | ChromaDB collection names, min experience score |
| `paths` | Where artifacts, reports, models are saved |
| `observability` | LangSmith project, OTel exporter |

---

## Human Approval Gates

Set `workflow.human_approval_mode: true` in `config.yaml` to pause at three checkpoints:

| Gate | When | Shows |
|---|---|---|
| Post-Leakage | After leakage scan | Risk score, flagged features |
| Post-Evaluation | After model ranking | Best model, primary metric |
| Post-Review | After reviewer critique | Verdict, recommendations |

**CLI:** Prompts `[A]pprove / [R]eject / [M]odify`.  
**UI:** Approval widget appears on the Run Analysis page.

---

## Architecture

```
PLANNING PHASE
  validate → profile → memory_retrieval → eda → feature_eng

EXECUTION PHASE
  leakage → [gate: post_leakage] → experimentation → evaluation → [gate: post_eval]

REFLECTION PHASE
  reviewer → architect → rca (conditional) → [gate: post_review]

LEARNING PHASE
  learning → self_eval → report_gen
```

All agents follow the **determinism-first** principle:  
- Structural decisions (encoding strategy, feature dropping, model ranking) are made from data, never from LLM output.  
- LLMs are called only for **reasoning and narrative** where ambiguity is genuine.  
- Every LLM call has a deterministic heuristic fallback — the pipeline never halts due to Ollama unavailability.

---

## Project Structure

```
adst/
├── src/
│   ├── agents/          # 13 agents (validation → reports)
│   ├── core/            # config, types, enums, exceptions, logging
│   ├── database/        # SQLite migrations, models, session
│   ├── evaluation/      # experience scorer, longitudinal tracker, replay engine
│   ├── graph/           # LangGraph state, workflow, nodes, conditions
│   ├── mcp/             # 5 MCP servers (file, sqlite, mlflow, memory, plot)
│   ├── memory/          # ChromaDB episodic + semantic memory, embedder, retriever
│   ├── ml/              # task detector, fingerprint, leakage, preprocessor, trainer, evaluator
│   ├── observability/   # LangSmith tracer, OTel setup, spans, metrics
│   ├── reports/         # 10 HTML report builders
│   └── ui/              # Streamlit app + 8 pages + 3 components
├── tests/
│   ├── unit/            # 300+ unit tests per module
│   └── integration/     # Per-phase + full e2e integration tests
├── config.yaml          # Master configuration
├── main.py              # CLI entrypoint
├── docker-compose.yml   # GPU + CPU + MLflow profiles
├── Dockerfile
└── pyproject.toml
```

---

## Running Tests

```bash
# Full suite (337 tests, ~20s)
pytest tests/ -q

# Unit tests only (fast, ~5s)
pytest tests/unit/ -q

# Integration tests
pytest tests/integration/ -q

# Specific phase
pytest tests/unit/test_agents/test_experimentation.py -v
```

---

## Reports

After each run, 10 HTML reports are saved to `artifacts/reports/<analysis_id>/`:

| Report | Contents |
|---|---|
| `executive_summary.html` | KPI cards: best score, leakage risk, verdict, experience score |
| `data_quality_report.html` | Column-level quality issues, grade A–F |
| `eda_report.html` | Summary stats, outliers, correlations, class balance |
| `leakage_report.html` | 3-layer detection results with per-feature explanations |
| `model_comparison_report.html` | Ranked comparison table |
| `evaluation_report.html` | Full metric suite for best model |
| `deployment_architecture.html` | Mermaid deployment + serving diagrams |
| `monitoring_plan.html` | PSI drift detection, alerting thresholds, retraining strategy |
| `rca_report.html` | Root cause analysis (only when model underperforms) |
| `learning_report.html` | Experience score, agent scorecards, what to reuse/avoid |

---

## License

MIT
