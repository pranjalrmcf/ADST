"""
main.py
--------
ADST CLI entrypoint.

Usage:
    python main.py --dataset data/iris.csv --target species \
        --question "Classify iris species"

    python main.py --dataset data/house.csv --target price \
        --question "Predict house prices" --task regression \
        --approval-mode --n-trials 30
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pandas")
warnings.filterwarnings("ignore", message=".*Could not infer format.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")

import argparse
import asyncio
import logging
import sys
import uuid
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="adst",
        description="Autonomous Data Science Team — end-to-end ML analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset",   required=True, help="Path to CSV or XLSX dataset file.")
    p.add_argument("--target",    required=True, help="Name of the target column.")
    p.add_argument("--question",  required=True, help="Business question / optimisation objective.")
    p.add_argument("--task",      default="auto",
                   choices=["auto", "classification", "regression"],
                   help="Task type. 'auto' detects from target column.")
    p.add_argument("--analysis-id", default=None,
                   help="Optional analysis ID. Auto-generated if not provided.")
    p.add_argument("--approval-mode", action="store_true",
                   help="Enable human approval gates (CLI prompts).")
    p.add_argument("--n-trials",  type=int, default=None,
                   help="Override Optuna HPO trials per model.")
    p.add_argument("--config",    default="config.yaml",
                   help="Path to config.yaml.")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Logging verbosity.")
    return p


async def _run(args: argparse.Namespace) -> int:
    """Async workflow entrypoint. Returns exit code."""
    # ── Config ────────────────────────────────────────────────────────────────
    from src.core.config import get_settings
    settings = get_settings()

    if args.approval_mode:
        settings.workflow.human_approval_mode = True

    if args.n_trials is not None:
        settings.experimentation.n_trials = args.n_trials

    # ── Validate dataset ──────────────────────────────────────────────────────
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"ERROR: Dataset not found: {dataset_path}", file=sys.stderr)
        return 1

    # ── Bootstrap DB ──────────────────────────────────────────────────────────
    from src.database.migrations import init_db
    await init_db(settings.paths.db_path)

    # ── Observability ─────────────────────────────────────────────────────────
    from src.observability.otel_setup import setup_otel
    from src.observability.langsmith_tracer import configure_langsmith
    setup_otel(settings)
    configure_langsmith(settings)

    # ── Build initial state ───────────────────────────────────────────────────
    analysis_id = args.analysis_id or str(uuid.uuid4())
    task_type   = args.task

    if task_type == "auto":
        # Quick task detection before pipeline
        import pandas as pd
        from src.ml.task_detector import detect_task_type
        try:
            df = pd.read_csv(str(dataset_path), nrows=500)
            task_type = detect_task_type(df, args.target).value
        except Exception:
            task_type = "classification"

    initial_state = {
        "analysis_id":    analysis_id,
        "dataset_path":   str(dataset_path),
        "target_column":  args.target,
        "user_question":  args.question,
        "task_type":      task_type,
        "current_phase":  "planning",
        "agent_outputs":  {},
        "approval_gates": {},
        "errors":         [],
        "warnings":       [],
        "completed_steps": [],
    }

    # ── Register initial analysis record in DB ────────────────────────────────
    import aiosqlite
    from datetime import datetime, timezone
    async with aiosqlite.connect(settings.paths.db_path) as conn:
        await conn.execute(
            "INSERT OR REPLACE INTO analyses "
            "(id, user_question, status, started_at) VALUES (?,?,?,?)",
            [analysis_id, args.question, "running",
             datetime.now(timezone.utc).isoformat()],
        )
        await conn.commit()

    print(f"\n{'='*60}")
    print(f"  ADST Analysis")
    print(f"  ID:       {analysis_id}")
    print(f"  Dataset:  {dataset_path}")
    print(f"  Target:   {args.target}")
    print(f"  Task:     {task_type}")
    print(f"  Question: {args.question[:70]}")
    print(f"{'='*60}\n")

    # ── Build and run workflow ────────────────────────────────────────────────
    from src.graph.workflow import build_workflow
    workflow = build_workflow(settings)

    try:
        final_state = await workflow.ainvoke(initial_state)
    except Exception as exc:
        print(f"\nERROR: Pipeline failed: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1

    # ── Print summary ─────────────────────────────────────────────────────────
    completed   = final_state.get("completed_steps", [])
    exp_score   = final_state.get("experience_score", 0.0)
    eval_s      = final_state.get("evaluation_summary", {})
    best_model  = eval_s.get("best_model", "?")
    best_metrics = eval_s.get("best_metrics", {})
    primary     = eval_s.get("primary_metric", "score")
    best_val    = best_metrics.get(primary, 0.0)
    reports_dir = Path(settings.paths.reports_dir) / analysis_id
    n_reports   = len(list(reports_dir.glob("*.html"))) if reports_dir.exists() else 0

    print(f"\n{'='*60}")
    print(f"  Analysis Complete")
    print(f"  Steps completed:  {len(completed)}/{10}")
    print(f"  Best model:       {best_model}")
    print(f"  {primary}:        {float(best_val or 0):.4f}")
    print(f"  Experience score: {float(exp_score or 0):.3f}")
    print(f"  Reports:          {n_reports} files in {reports_dir}")
    print(f"{'='*60}\n")

    return 0


def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    exit_code = asyncio.run(_run(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
