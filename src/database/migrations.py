"""
src/database/migrations.py
--------------------------
Schema initialisation and version tracking.

Called once at application startup — idempotent (CREATE TABLE IF NOT EXISTS).
No ORM metadata.create_all() — explicit SQL gives us full control
over indexes and pragma settings.
"""

from __future__ import annotations

import aiosqlite

from src.core.logging import get_logger

log = get_logger("migrations")

_SCHEMA_VERSION = 1

_DDL_STATEMENTS = [
    # ── Version tracking ────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS schema_version (
        version     INTEGER PRIMARY KEY,
        applied_at  TEXT NOT NULL DEFAULT (datetime('now'))
    )
    """,

    # ── Datasets ────────────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS datasets (
        id                   TEXT PRIMARY KEY,
        name                 TEXT NOT NULL,
        filepath             TEXT NOT NULL,
        fingerprint_sha256   TEXT NOT NULL,
        n_rows               INTEGER,
        n_cols               INTEGER,
        target_col           TEXT,
        task_type            TEXT,
        class_imbalance      REAL DEFAULT 0.0,
        schema_snapshot      TEXT,
        created_at           TEXT DEFAULT (datetime('now'))
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_datasets_fingerprint ON datasets(fingerprint_sha256)",

    # ── Analyses ────────────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS analyses (
        id                TEXT PRIMARY KEY,
        dataset_id        TEXT REFERENCES datasets(id),
        user_question     TEXT,
        status            TEXT DEFAULT 'running',
        leakage_risk      REAL DEFAULT 0.0,
        memory_context    TEXT,
        experience_score  REAL,
        learning_report   TEXT,
        started_at        TEXT DEFAULT (datetime('now')),
        completed_at      TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_analyses_dataset ON analyses(dataset_id)",
    "CREATE INDEX IF NOT EXISTS idx_analyses_status  ON analyses(status)",

    # ── Agent runs ───────────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS agent_runs (
        id                TEXT PRIMARY KEY,
        analysis_id       TEXT REFERENCES analyses(id),
        agent_name        TEXT NOT NULL,
        model_used        TEXT,
        status            TEXT DEFAULT 'running',
        latency_ms        REAL DEFAULT 0.0,
        tool_calls        INTEGER DEFAULT 0,
        retrieval_calls   INTEGER DEFAULT 0,
        self_eval_scores  TEXT,
        started_at        TEXT DEFAULT (datetime('now')),
        ended_at          TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_agent_runs_analysis ON agent_runs(analysis_id)",
    "CREATE INDEX IF NOT EXISTS idx_agent_runs_agent    ON agent_runs(agent_name)",

    # ── Agent messages ───────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS agent_messages (
        id            TEXT PRIMARY KEY,
        agent_run_id  TEXT REFERENCES agent_runs(id),
        sender        TEXT NOT NULL,
        recipient     TEXT NOT NULL,
        message_type  TEXT NOT NULL,
        payload       TEXT,
        trace_id      TEXT NOT NULL,
        sent_at       TEXT DEFAULT (datetime('now'))
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_messages_trace ON agent_messages(trace_id)",

    # ── EDA results ─────────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS eda_results (
        id                 TEXT PRIMARY KEY,
        analysis_id        TEXT REFERENCES analyses(id),
        summary_stats      TEXT,
        correlation_matrix TEXT,
        outlier_report     TEXT,
        class_balance      TEXT,
        created_at         TEXT DEFAULT (datetime('now'))
    )
    """,

    # ── Leakage reports ──────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS leakage_reports (
        id               TEXT PRIMARY KEY,
        analysis_id      TEXT REFERENCES analyses(id),
        risk_score       REAL NOT NULL,
        risk_level       TEXT NOT NULL,
        flagged_features TEXT,
        explanations     TEXT,
        verdict          TEXT,
        created_at       TEXT DEFAULT (datetime('now'))
    )
    """,

    # ── Experiments ──────────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS experiments (
        id               TEXT PRIMARY KEY,
        analysis_id      TEXT REFERENCES analyses(id),
        mlflow_run_id    TEXT,
        model_type       TEXT NOT NULL,
        hyperparameters  TEXT,
        status           TEXT DEFAULT 'pending',
        started_at       TEXT DEFAULT (datetime('now'))
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_experiments_analysis ON experiments(analysis_id)",

    # ── Models ───────────────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS models (
        id            TEXT PRIMARY KEY,
        experiment_id TEXT REFERENCES experiments(id),
        name          TEXT NOT NULL,
        artifact_path TEXT,
        cv_score      REAL,
        rank          INTEGER DEFAULT 0,
        trained_at    TEXT DEFAULT (datetime('now'))
    )
    """,

    # ── Evaluations ──────────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS evaluations (
        id                      TEXT PRIMARY KEY,
        model_id                TEXT REFERENCES models(id),
        classification_metrics  TEXT,
        regression_metrics      TEXT,
        is_best                 INTEGER DEFAULT 0,
        evaluated_at            TEXT DEFAULT (datetime('now'))
    )
    """,

    # ── Recommendations ──────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS recommendations (
        id            TEXT PRIMARY KEY,
        analysis_id   TEXT REFERENCES analyses(id),
        agent_source  TEXT,
        category      TEXT,
        content       TEXT,
        priority      TEXT DEFAULT 'medium',
        created_at    TEXT DEFAULT (datetime('now'))
    )
    """,

    # ── Plots ────────────────────────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS plots (
        id           TEXT PRIMARY KEY,
        analysis_id  TEXT REFERENCES analyses(id),
        plot_type    TEXT,
        filepath     TEXT,
        title        TEXT,
        plot_meta    TEXT,
        created_at   TEXT DEFAULT (datetime('now'))
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_plots_analysis ON plots(analysis_id)",

    # ── Agent evaluation scorecards ───────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS agent_scorecards (
        id                   TEXT PRIMARY KEY,
        analysis_id          TEXT REFERENCES analyses(id),
        agent_name           TEXT NOT NULL,
        task_success         INTEGER,
        output_quality       REAL,
        tool_usage_accuracy  REAL,
        retrieval_quality    REAL,
        reasoning_depth      REAL,
        latency_ms           REAL,
        failure_modes        TEXT,
        created_at           TEXT DEFAULT (datetime('now'))
    )
    """,

    # ── Longitudinal performance ──────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS longitudinal_metrics (
        id                       TEXT PRIMARY KEY,
        analysis_id              TEXT REFERENCES analyses(id),
        completion_rate          REAL,
        best_model_primary_score REAL,
        total_latency_s          REAL,
        memory_hit_rate          REAL,
        leakage_risk_score       REAL,
        experience_score         REAL,
        created_at               TEXT DEFAULT (datetime('now'))
    )
    """,
]


async def init_db(db_path: str) -> None:
    """
    Create all tables and indexes if they do not exist.
    Safe to call multiple times — fully idempotent.
    """
    import os
    os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)

    async with aiosqlite.connect(db_path) as conn:
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute("PRAGMA foreign_keys=ON")
        await conn.execute("PRAGMA synchronous=NORMAL")

        for stmt in _DDL_STATEMENTS:
            await conn.execute(stmt)

        # Record schema version if not already present
        await conn.execute(
            "INSERT OR IGNORE INTO schema_version (version) VALUES (?)",
            (_SCHEMA_VERSION,),
        )
        await conn.commit()

    log.info("migrations.done", db_path=db_path, version=_SCHEMA_VERSION)


async def get_schema_version(db_path: str) -> int:
    """Return the current schema version recorded in the DB."""
    async with aiosqlite.connect(db_path) as conn:
        cursor = await conn.execute(
            "SELECT MAX(version) FROM schema_version"
        )
        row = await cursor.fetchone()
        return int(row[0]) if row and row[0] is not None else 0
