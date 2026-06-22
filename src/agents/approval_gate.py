"""
src/agents/approval_gate.py
----------------------------
Human Approval Gate — runs at three checkpoints in the workflow.

Modes:
  1. Passthrough (default)
     human_approval_mode = false in config.yaml
     Always returns "approved". Zero user interaction.

  2. CLI mode
     Activated when workflow launched via main.py --approval-mode
     Prints a summary to stdout, waits for stdin input.

  3. Streamlit mode
     Activated when running inside the Streamlit UI.
     Sets a pending flag in WorkflowState. The UI polls and renders
     an approval widget. User decision is written back into state.

Gate names:
  post_leakage     — after LeakageDetectionAgent, before Experimentation
  post_evaluation  — after EvaluationAgent, before Reviewer
  post_review      — after ReviewerAgent, before Learning

Each gate receives a structured summary and can:
  approve   — pipeline continues unchanged
  reject    — pipeline halts (ApprovalRejectedError raised)
  modify    — pipeline continues with user notes recorded in state

The gate is fully deterministic — no LLM calls.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from typing import Any

from src.core.exceptions import ApprovalRejectedError
from src.core.enums import ApprovalDecision
from src.core.logging import get_logger

log = get_logger("approval_gate")


class ApprovalGate:
    """
    Standalone approval gate — not a BaseAgent subclass because it has
    no model, no MCP calls, and no A2A messages.
    Injected directly into LangGraph nodes.
    """

    def __init__(self, settings: Any) -> None:
        self.settings = settings

    async def evaluate(
        self,
        gate_name: str,
        summary: str,
        details: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Evaluate a gate checkpoint.

        Returns a dict of state updates:
          approval_gates: {gate_name: decision}
          approval_notes: {gate_name: user_notes}

        Raises ApprovalRejectedError if the user rejects.
        """
        mode = self.settings.workflow.human_approval_mode

        if not mode:
            # Passthrough — always approve
            log.debug("approval_gate.passthrough", gate=gate_name)
            return self._build_result(gate_name, "approved", "")

        # Determine runtime environment
        if _is_streamlit():
            return await self._streamlit_gate(gate_name, summary, details, state)
        else:
            return await self._cli_gate(gate_name, summary, details)

    # ── CLI mode ──────────────────────────────────────────────────────────────

    async def _cli_gate(
        self,
        gate_name: str,
        summary: str,
        details: dict[str, Any],
    ) -> dict[str, Any]:
        _print_gate_header(gate_name, summary, details)

        loop   = asyncio.get_event_loop()
        answer = await loop.run_in_executor(None, _prompt_stdin)
        answer = answer.strip().lower()

        if answer in ("r", "reject", "no", "n"):
            log.warning("approval_gate.rejected", gate=gate_name)
            raise ApprovalRejectedError(gate_name, "User rejected at CLI gate.")

        if answer in ("m", "modify"):
            notes  = await loop.run_in_executor(None, lambda: input("  Notes: "))
            result = self._build_result(gate_name, "modified", notes)
            log.info("approval_gate.modified", gate=gate_name)
            return result

        # Default: approve
        log.info("approval_gate.approved", gate=gate_name)
        return self._build_result(gate_name, "approved", "")

    # ── Streamlit mode ────────────────────────────────────────────────────────

    async def _streamlit_gate(
        self,
        gate_name: str,
        summary: str,
        details: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        """
        In Streamlit, we cannot block waiting for user input in an async
        LangGraph node.  Instead we:
          1. Mark the gate as PENDING in state.
          2. The Streamlit page polls WorkflowState and renders the approval UI.
          3. When the user clicks Approve/Reject/Modify, the page writes the
             decision back into state and re-invokes the workflow.

        For now: if the gate is already decided in state, return that decision.
        If not yet decided, mark as pending and return "pending" (workflow
        node will recognise this and halt the graph for UI interaction).
        """
        existing_gates = state.get("approval_gates", {})
        if gate_name in existing_gates:
            decision = existing_gates[gate_name]
            if decision == "rejected":
                raise ApprovalRejectedError(gate_name, "User rejected in Streamlit UI.")
            return self._build_result(gate_name, decision, "")

        # Not yet decided — mark pending
        log.info("approval_gate.pending_streamlit", gate=gate_name)
        return {
            "approval_gates": {**existing_gates, gate_name: "pending"},
            "approval_pending": gate_name,
            "approval_summary": summary,
            "approval_details": details,
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build_result(
        gate_name: str,
        decision: str,
        notes: str,
    ) -> dict[str, Any]:
        return {
            "approval_gates": {gate_name: decision},
            "approval_notes": {gate_name: {
                "decision":   decision,
                "notes":      notes,
                "decided_at": datetime.now(timezone.utc).isoformat(),
            }},
        }

    # ── Convenience factories per gate ────────────────────────────────────────

    @staticmethod
    def build_leakage_summary(leakage_out: dict[str, Any]) -> tuple[str, dict]:
        risk   = leakage_out.get("risk_level", "unknown").upper()
        score  = leakage_out.get("risk_score", 0.0)
        flagged = leakage_out.get("final_flagged", [])
        summary = (
            f"Leakage Detection complete. Risk: {risk} ({score:.2f}). "
            f"{len(flagged)} feature(s) flagged."
        )
        details = {
            "risk_level":   risk,
            "risk_score":   score,
            "flagged":      flagged[:10],
            "recommendation": leakage_out.get("recommendation", "")[:500],
        }
        return summary, details

    @staticmethod
    def build_evaluation_summary(eval_out: dict[str, Any]) -> tuple[str, dict]:
        best   = eval_out.get("best_model", "unknown")
        metric = eval_out.get("primary_metric", "score")
        value  = eval_out.get("best_score", 0.0)
        summary = f"Evaluation complete. Best model: {best} ({metric}={value:.4f})."
        details = {
            "best_model":     best,
            "primary_metric": metric,
            "best_score":     value,
            "ranked_models":  eval_out.get("ranked_models", [])[:5],
        }
        return summary, details

    @staticmethod
    def build_review_summary(reviewer_out: dict[str, Any]) -> tuple[str, dict]:
        n_recs  = len(reviewer_out.get("recommendations", []))
        verdict = reviewer_out.get("overall_verdict", "see report")
        summary = f"Review complete. {n_recs} recommendation(s). Verdict: {verdict}."
        details = {
            "verdict":         verdict,
            "n_recommendations": n_recs,
            "top_issues":      reviewer_out.get("top_issues", [])[:5],
        }
        return summary, details


# ---------------------------------------------------------------------------
# Pure CLI helpers
# ---------------------------------------------------------------------------

def _print_gate_header(gate_name: str, summary: str, details: dict) -> None:
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  APPROVAL GATE: {gate_name.upper()}")
    print(f"{sep}")
    print(f"  {summary}")
    print()
    for k, v in details.items():
        if isinstance(v, list):
            print(f"  {k}: {', '.join(str(x) for x in v[:5])}")
        elif isinstance(v, str) and len(v) > 80:
            print(f"  {k}: {v[:80]}...")
        else:
            print(f"  {k}: {v}")
    print(f"{sep}")
    print("  Options: [A]pprove  [R]eject  [M]odify")


def _prompt_stdin() -> str:
    try:
        return input("  Decision [A/R/M, default=A]: ")
    except (EOFError, KeyboardInterrupt):
        return "a"   # non-interactive env — auto-approve


def _is_streamlit() -> bool:
    """Detect if we are running inside a Streamlit session."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except ImportError:
        return False
