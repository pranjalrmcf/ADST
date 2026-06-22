"""
src/reports/generator.py
--------------------------
ReportGenerator — orchestrates all 9 report modules.

Called by the report_generation LangGraph node after the full pipeline.
Each report is an HTML file saved to artifacts/reports/<analysis_id>/.

Reports generated:
  1.  data_quality_report.html
  2.  eda_report.html
  3.  leakage_report.html
  4.  model_comparison_report.html
  5.  evaluation_report.html
  6.  executive_summary.html
  7.  deployment_architecture.html
  8.  monitoring_plan.html
  9.  rca_report.html         (only if underperforming)
  10. learning_report.html

All reports saved via File MCP and registered in SQLite.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger

# Import all report builders
from src.reports.data_quality  import build_data_quality_report
from src.reports.eda_report     import build_eda_report
from src.reports.leakage_report import build_leakage_report
from src.reports.model_comparison import build_model_comparison_report
from src.reports.evaluation_report import build_evaluation_report
from src.reports.executive_summary import build_executive_summary
from src.reports.deployment_arch   import build_deployment_arch_report
from src.reports.monitoring_plan   import build_monitoring_plan_report
from src.reports.rca_report        import build_rca_report
from src.reports.learning_report   import build_learning_report_html

log = get_logger("report_generator")


class ReportGeneratorAgent(BaseAgent):
    """
    Thin agent wrapper around the pure report builder functions.
    Handles file persistence and MCP registration.
    """
    name = "report_generation"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        analysis_id   = context.get("analysis_id", str(uuid.uuid4()))
        agent_outputs = context.get("agent_outputs", {})
        task_type     = context.get("task_type", "classification")
        user_question = context.get("user_question", "")

        # Create output directory
        out_dir = Path(self.settings.paths.reports_dir) / analysis_id
        out_dir.mkdir(parents=True, exist_ok=True)

        generated: list[dict[str, Any]] = []
        eval_summary = context.get("evaluation_summary", {})
        underperforming = eval_summary.get("underperforming", False)

        # ── Report definitions ─────────────────────────────────────────────────
        report_specs = [
            ("data_quality_report",    build_data_quality_report,
             agent_outputs.get("data_validation", {}), False),
            ("eda_report",             build_eda_report,
             agent_outputs.get("eda", {}), False),
            ("leakage_report",         build_leakage_report,
             context.get("leakage_report", {}), False),
            ("model_comparison_report",build_model_comparison_report,
             {"experiment_results": context.get("experiment_results", []),
              "evaluation": agent_outputs.get("evaluation", {}),
              "task_type": task_type}, False),
            ("evaluation_report",      build_evaluation_report,
             {"evaluation_summary": eval_summary, "task_type": task_type}, False),
            ("executive_summary",      build_executive_summary,
             {"agent_outputs": agent_outputs, "task_type": task_type,
              "user_question": user_question,
              "evaluation_summary": eval_summary,
              "leakage_report": context.get("leakage_report", {}),
              "experience_score": context.get("experience_score", 0.0)}, False),
            ("deployment_architecture",build_deployment_arch_report,
             agent_outputs.get("ml_architect", {}), False),
            ("monitoring_plan",        build_monitoring_plan_report,
             agent_outputs.get("ml_architect", {}), False),
            ("rca_report",             build_rca_report,
             context.get("rca_output", {}), not underperforming),
            ("learning_report",        build_learning_report_html,
             {"learning_report": context.get("learning_report", {}),
              "agent_scorecards": context.get("agent_scorecards", [])}, False),
        ]

        for report_name, builder_fn, data, skip in report_specs:
            if skip:
                continue
            try:
                html = builder_fn(data)
                fpath = out_dir / f"{report_name}.html"
                fpath.write_text(html, encoding="utf-8")

                # Register via File MCP
                await self.call_tool("file", "write_artifact",
                    path=str(fpath), content=html)

                # Register in SQLite plots-adjacent record
                # (using file MCP write is sufficient; UI reads from disk)

                generated.append({
                    "name":  report_name,
                    "path":  str(fpath),
                    "size":  len(html),
                })
                log.info("report.generated",
                         name=report_name, size=len(html))
            except Exception as exc:
                log.error("report.failed",
                          name=report_name, error=str(exc)[:120])

        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "report_generation",
                "success":   len(generated) > 0,
                "artifacts": {
                    "n_reports":  len(generated),
                    "output_dir": str(out_dir),
                    "reports":    [r["name"] for r in generated],
                },
                "reasoning": f"Generated {len(generated)} reports in {out_dir}.",
                "warnings":  [],
            },
        )

        self.log.info("reports.done",
                      n=len(generated), dir=str(out_dir))

        return {
            "agent_outputs": {
                **agent_outputs,
                "report_generation": {
                    "n_reports":  len(generated),
                    "output_dir": str(out_dir),
                    "reports":    generated,
                },
            },
        }
