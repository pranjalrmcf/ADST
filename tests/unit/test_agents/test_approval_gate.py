"""
Unit tests: ApprovalGate.

Tests cover passthrough mode, CLI mode (stdin mocked),
Streamlit mode (import mocked), and reject/modify paths.
"""

from __future__ import annotations

import pytest
from unittest.mock import patch, AsyncMock, MagicMock
from src.agents.approval_gate import (
    ApprovalGate,
    _print_gate_header,
    _is_streamlit,
)
from src.agents.leakage_detection import (
    _strip_think_tags,
    _build_recommendation,
)
from src.core.config import Settings
from src.core.exceptions import ApprovalRejectedError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _settings(approval_mode: bool = False) -> Settings:
    s = Settings()
    s.workflow.human_approval_mode = approval_mode
    return s


def _gate(approval_mode: bool = False) -> ApprovalGate:
    return ApprovalGate(_settings(approval_mode))


# ---------------------------------------------------------------------------
# Passthrough mode tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_passthrough_always_approves():
    gate   = _gate(approval_mode=False)
    result = await gate.evaluate("post_leakage", "Test summary", {}, {})
    assert result["approval_gates"]["post_leakage"] == "approved"


@pytest.mark.asyncio
async def test_passthrough_does_not_raise():
    gate = _gate(approval_mode=False)
    # Should never raise regardless of state
    result = await gate.evaluate("post_review", "Any summary", {}, {})
    assert "approval_gates" in result


# ---------------------------------------------------------------------------
# CLI mode tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cli_approve_on_a_input():
    gate = _gate(approval_mode=True)
    with patch("src.agents.approval_gate._is_streamlit", return_value=False), \
         patch("src.agents.approval_gate._prompt_stdin", return_value="a"):
        result = await gate.evaluate("post_leakage", "summary", {}, {})
    assert result["approval_gates"]["post_leakage"] == "approved"


@pytest.mark.asyncio
async def test_cli_approve_on_empty_input():
    gate = _gate(approval_mode=True)
    with patch("src.agents.approval_gate._is_streamlit", return_value=False), \
         patch("src.agents.approval_gate._prompt_stdin", return_value=""):
        result = await gate.evaluate("post_leakage", "summary", {}, {})
    assert result["approval_gates"]["post_leakage"] == "approved"


@pytest.mark.asyncio
async def test_cli_reject_raises_error():
    gate = _gate(approval_mode=True)
    with patch("src.agents.approval_gate._is_streamlit", return_value=False), \
         patch("src.agents.approval_gate._prompt_stdin", return_value="r"), \
         pytest.raises(ApprovalRejectedError) as exc_info:
        await gate.evaluate("post_leakage", "summary", {}, {})
    assert exc_info.value.gate_name == "post_leakage"


@pytest.mark.asyncio
async def test_cli_reject_with_full_word():
    gate = _gate(approval_mode=True)
    with patch("src.agents.approval_gate._is_streamlit", return_value=False), \
         patch("src.agents.approval_gate._prompt_stdin", return_value="reject"), \
         pytest.raises(ApprovalRejectedError):
        await gate.evaluate("post_evaluation", "summary", {}, {})


@pytest.mark.asyncio
async def test_cli_modify_records_notes():
    gate = _gate(approval_mode=True)
    with patch("src.agents.approval_gate._is_streamlit", return_value=False), \
         patch("src.agents.approval_gate._prompt_stdin", return_value="m"), \
         patch("builtins.input", return_value="Drop col_x before training"):
        result = await gate.evaluate("post_leakage", "summary", {}, {})
    assert result["approval_gates"]["post_leakage"] == "modified"
    notes = result["approval_notes"]["post_leakage"]
    assert "Drop col_x" in notes["notes"]


# ---------------------------------------------------------------------------
# Streamlit mode tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_streamlit_pending_when_no_decision():
    gate = _gate(approval_mode=True)
    with patch("src.agents.approval_gate._is_streamlit", return_value=True):
        result = await gate.evaluate("post_leakage", "summary", {}, state={})
    assert result["approval_gates"]["post_leakage"] == "pending"
    assert result.get("approval_pending") == "post_leakage"


@pytest.mark.asyncio
async def test_streamlit_returns_existing_decision():
    gate  = _gate(approval_mode=True)
    state = {"approval_gates": {"post_leakage": "approved"}}
    with patch("src.agents.approval_gate._is_streamlit", return_value=True):
        result = await gate.evaluate("post_leakage", "summary", {}, state=state)
    assert result["approval_gates"]["post_leakage"] == "approved"


@pytest.mark.asyncio
async def test_streamlit_rejected_raises():
    gate  = _gate(approval_mode=True)
    state = {"approval_gates": {"post_leakage": "rejected"}}
    with patch("src.agents.approval_gate._is_streamlit", return_value=True), \
         pytest.raises(ApprovalRejectedError):
        await gate.evaluate("post_leakage", "summary", {}, state=state)


# ---------------------------------------------------------------------------
# Summary builder tests
# ---------------------------------------------------------------------------

def test_build_leakage_summary():
    leakage_out = {
        "risk_level": "high",
        "risk_score": 0.72,
        "final_flagged": ["user_id", "target_score"],
        "recommendation": "Drop user_id and target_score.",
    }
    summary, details = ApprovalGate.build_leakage_summary(leakage_out)
    assert "HIGH" in summary
    assert "0.72" in summary
    assert details["risk_level"] == "HIGH"
    assert len(details["flagged"]) == 2


def test_build_evaluation_summary():
    eval_out = {
        "best_model": "XGBoost",
        "primary_metric": "f1_weighted",
        "best_score": 0.8432,
        "ranked_models": [{"model": "xgb", "score": 0.84}],
    }
    summary, details = ApprovalGate.build_evaluation_summary(eval_out)
    assert "XGBoost" in summary
    assert "0.8432" in summary
    assert details["best_model"] == "XGBoost"


def test_build_review_summary():
    rev_out = {
        "overall_verdict": "Deploy with caution",
        "recommendations": [{"text": "Monitor drift"}] * 3,
        "top_issues": ["Class imbalance"],
    }
    summary, details = ApprovalGate.build_review_summary(rev_out)
    assert "3" in summary
    assert "Deploy with caution" in summary


# ---------------------------------------------------------------------------
# Conditions tests
# ---------------------------------------------------------------------------

def test_gate_post_leakage_approved():
    from src.graph.conditions import gate_post_leakage
    state = {"approval_gates": {"post_leakage": "approved"}}
    assert gate_post_leakage(state) == "continue"


def test_gate_post_leakage_rejected():
    from src.graph.conditions import gate_post_leakage
    state = {"approval_gates": {"post_leakage": "rejected"}}
    assert gate_post_leakage(state) == "stop"


def test_gate_post_leakage_pending():
    from src.graph.conditions import gate_post_leakage
    state = {"approval_gates": {"post_leakage": "pending"}}
    assert gate_post_leakage(state) == "stop"


def test_gate_post_leakage_modified_continues():
    from src.graph.conditions import gate_post_leakage
    state = {"approval_gates": {"post_leakage": "modified"}}
    assert gate_post_leakage(state) == "continue"


def test_gate_post_evaluation_approved():
    from src.graph.conditions import gate_post_evaluation
    state = {"approval_gates": {"post_evaluation": "approved"}}
    assert gate_post_evaluation(state) == "continue"


def test_gate_post_review_rejected():
    from src.graph.conditions import gate_post_review
    state = {"approval_gates": {"post_review": "rejected"}}
    assert gate_post_review(state) == "stop"


def test_rca_needed_when_underperforming():
    from src.graph.conditions import rca_needed
    state = {"evaluation_summary": {"underperforming": True}}
    assert rca_needed(state) == "rca"


def test_rca_not_needed_when_ok():
    from src.graph.conditions import rca_needed
    state = {"evaluation_summary": {"underperforming": False}}
    assert rca_needed(state) == "skip"


def test_pipeline_has_errors():
    from src.graph.conditions import pipeline_has_errors
    assert pipeline_has_errors({"errors": ["critical failure"]}) == "abort"
    assert pipeline_has_errors({"errors": []}) == "continue"
    assert pipeline_has_errors({}) == "continue"
