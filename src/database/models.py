"""
SQLAlchemy ORM models -- 11 normalized tables.
All PKs are UUIDs stored as strings for SQLite compatibility.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON, Boolean, DateTime, Float, ForeignKey,
    Integer, String, Text, func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class Dataset(Base):
    __tablename__ = "datasets"

    id:                 Mapped[str]      = mapped_column(String, primary_key=True, default=_uuid)
    name:               Mapped[str]      = mapped_column(String, nullable=False)
    filepath:           Mapped[str]      = mapped_column(String, nullable=False)
    fingerprint_sha256: Mapped[str]      = mapped_column(String, nullable=False, index=True)
    n_rows:             Mapped[int]      = mapped_column(Integer)
    n_cols:             Mapped[int]      = mapped_column(Integer)
    target_col:         Mapped[str]      = mapped_column(String)
    task_type:          Mapped[str]      = mapped_column(String)
    class_imbalance:    Mapped[float]    = mapped_column(Float, default=0.0)
    schema_snapshot:    Mapped[Any]      = mapped_column(JSON)
    created_at:         Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    analyses: Mapped[list["Analysis"]] = relationship(back_populates="dataset")


class Analysis(Base):
    __tablename__ = "analyses"

    id:               Mapped[str]      = mapped_column(String, primary_key=True, default=_uuid)
    dataset_id:       Mapped[str]      = mapped_column(ForeignKey("datasets.id"))
    user_question:    Mapped[str]      = mapped_column(Text)
    status:           Mapped[str]      = mapped_column(String, default="running")
    leakage_risk:     Mapped[float]    = mapped_column(Float, default=0.0)
    memory_context:   Mapped[Any]      = mapped_column(JSON)
    experience_score: Mapped[float]    = mapped_column(Float, nullable=True)
    learning_report:  Mapped[Any]      = mapped_column(JSON, nullable=True)
    started_at:       Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    completed_at:     Mapped[datetime] = mapped_column(DateTime, nullable=True)

    dataset:          Mapped["Dataset"]           = relationship(back_populates="analyses")
    agent_runs:       Mapped[list["AgentRun"]]    = relationship(back_populates="analysis")
    eda_results:      Mapped[list["EDAResult"]]   = relationship(back_populates="analysis")
    leakage_reports:  Mapped[list["LeakageReport"]] = relationship(back_populates="analysis")
    experiments:      Mapped[list["Experiment"]]  = relationship(back_populates="analysis")
    recommendations:  Mapped[list["Recommendation"]] = relationship(back_populates="analysis")
    plots:            Mapped[list["Plot"]]         = relationship(back_populates="analysis")


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id:                 Mapped[str]      = mapped_column(String, primary_key=True, default=_uuid)
    analysis_id:        Mapped[str]      = mapped_column(ForeignKey("analyses.id"))
    agent_name:         Mapped[str]      = mapped_column(String)
    model_used:         Mapped[str]      = mapped_column(String)
    status:             Mapped[str]      = mapped_column(String, default="running")
    latency_ms:         Mapped[float]    = mapped_column(Float, default=0.0)
    tool_calls:         Mapped[int]      = mapped_column(Integer, default=0)
    retrieval_calls:    Mapped[int]      = mapped_column(Integer, default=0)
    self_eval_scores:   Mapped[Any]      = mapped_column(JSON, nullable=True)
    started_at:         Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    ended_at:           Mapped[datetime] = mapped_column(DateTime, nullable=True)

    analysis:  Mapped["Analysis"]           = relationship(back_populates="agent_runs")
    messages:  Mapped[list["AgentMessage"]] = relationship(back_populates="agent_run")


class AgentMessage(Base):
    __tablename__ = "agent_messages"

    id:            Mapped[str]      = mapped_column(String, primary_key=True, default=_uuid)
    agent_run_id:  Mapped[str]      = mapped_column(ForeignKey("agent_runs.id"), nullable=True)
    sender:        Mapped[str]      = mapped_column(String)
    recipient:     Mapped[str]      = mapped_column(String)
    message_type:  Mapped[str]      = mapped_column(String)
    payload:       Mapped[Any]      = mapped_column(JSON)
    trace_id:      Mapped[str]      = mapped_column(String, index=True)
    sent_at:       Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    agent_run: Mapped["AgentRun"] = relationship(back_populates="messages")


class EDAResult(Base):
    __tablename__ = "eda_results"

    id:                Mapped[str]      = mapped_column(String, primary_key=True, default=_uuid)
    analysis_id:       Mapped[str]      = mapped_column(ForeignKey("analyses.id"))
    summary_stats:     Mapped[Any]      = mapped_column(JSON)
    correlation_matrix: Mapped[Any]     = mapped_column(JSON)
    outlier_report:    Mapped[Any]      = mapped_column(JSON)
    class_balance:     Mapped[Any]      = mapped_column(JSON)
    created_at:        Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    analysis: Mapped["Analysis"] = relationship(back_populates="eda_results")


class LeakageReport(Base):
    __tablename__ = "leakage_reports"

    id:             Mapped[str]      = mapped_column(String, primary_key=True, default=_uuid)
    analysis_id:    Mapped[str]      = mapped_column(ForeignKey("analyses.id"))
    risk_score:     Mapped[float]    = mapped_column(Float)
    risk_level:     Mapped[str]      = mapped_column(String)
    flagged_features: Mapped[Any]    = mapped_column(JSON)
    explanations:   Mapped[Any]      = mapped_column(JSON)
    verdict:        Mapped[str]      = mapped_column(Text)
    created_at:     Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    analysis: Mapped["Analysis"] = relationship(back_populates="leakage_reports")


class Experiment(Base):
    __tablename__ = "experiments"

    id:              Mapped[str]      = mapped_column(String, primary_key=True, default=_uuid)
    analysis_id:     Mapped[str]      = mapped_column(ForeignKey("analyses.id"))
    mlflow_run_id:   Mapped[str]      = mapped_column(String, nullable=True)
    model_type:      Mapped[str]      = mapped_column(String)
    hyperparameters: Mapped[Any]      = mapped_column(JSON)
    status:          Mapped[str]      = mapped_column(String, default="pending")
    started_at:      Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    analysis: Mapped["Analysis"]  = relationship(back_populates="experiments")
    models:   Mapped[list["Model"]] = relationship(back_populates="experiment")


class Model(Base):
    __tablename__ = "models"

    id:            Mapped[str]      = mapped_column(String, primary_key=True, default=_uuid)
    experiment_id: Mapped[str]      = mapped_column(ForeignKey("experiments.id"))
    name:          Mapped[str]      = mapped_column(String)
    artifact_path: Mapped[str]      = mapped_column(String)
    cv_score:      Mapped[float]    = mapped_column(Float)
    rank:          Mapped[int]      = mapped_column(Integer, default=0)
    trained_at:    Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    experiment:  Mapped["Experiment"]      = relationship(back_populates="models")
    evaluations: Mapped[list["Evaluation"]] = relationship(back_populates="model")


class Evaluation(Base):
    __tablename__ = "evaluations"

    id:                    Mapped[str]      = mapped_column(String, primary_key=True, default=_uuid)
    model_id:              Mapped[str]      = mapped_column(ForeignKey("models.id"))
    classification_metrics: Mapped[Any]    = mapped_column(JSON, nullable=True)
    regression_metrics:    Mapped[Any]     = mapped_column(JSON, nullable=True)
    is_best:               Mapped[bool]    = mapped_column(Boolean, default=False)
    evaluated_at:          Mapped[datetime]= mapped_column(DateTime, server_default=func.now())

    model: Mapped["Model"] = relationship(back_populates="evaluations")


class Recommendation(Base):
    __tablename__ = "recommendations"

    id:           Mapped[str]      = mapped_column(String, primary_key=True, default=_uuid)
    analysis_id:  Mapped[str]      = mapped_column(ForeignKey("analyses.id"))
    agent_source: Mapped[str]      = mapped_column(String)
    category:     Mapped[str]      = mapped_column(String)
    content:      Mapped[str]      = mapped_column(Text)
    priority:     Mapped[str]      = mapped_column(String, default="medium")
    created_at:   Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    analysis: Mapped["Analysis"] = relationship(back_populates="recommendations")


class Plot(Base):
    __tablename__ = "plots"

    id:          Mapped[str]      = mapped_column(String, primary_key=True, default=_uuid)
    analysis_id: Mapped[str]      = mapped_column(ForeignKey("analyses.id"))
    plot_type:   Mapped[str]      = mapped_column(String)
    filepath:    Mapped[str]      = mapped_column(String)
    title:       Mapped[str]      = mapped_column(String)
    plot_meta:   Mapped[Any]      = mapped_column(JSON, nullable=True)   # renamed: 'metadata' is reserved
    created_at:  Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    analysis: Mapped["Analysis"] = relationship(back_populates="plots")
