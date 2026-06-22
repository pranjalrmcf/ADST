"""
src/mcp/mlflow_server.py
------------------------
MLflow MCP Server — experiment tracking tools.

Tools exposed:
  start_run(experiment_name, params, tags?)  -> {run_id}
  log_metrics(run_id, metrics)               -> {success}
  log_params(run_id, params)                 -> {success}
  log_artifact(run_id, local_path)           -> {success}
  end_run(run_id, status?)                   -> {success}
  compare_runs(experiment_name)              -> list[run_dicts]
  get_best_run(experiment_name, metric, mode) -> run_dict
"""

from __future__ import annotations

from typing import Any

import mlflow
import mlflow.sklearn

from src.mcp.base_server import BaseMCPServer
from src.core.exceptions import MCPError
from src.core.logging import get_logger

log = get_logger(__name__)


class MLflowMCPServer(BaseMCPServer):
    server_name = "mlflow"

    def __init__(self, settings: Any) -> None:
        import os
        self.settings = settings
        # Allow filesystem backend without the migration warning
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        tracking_uri  = f"file://{settings.paths.mlflow_uri}"
        mlflow.set_tracking_uri(tracking_uri)
        log.info("mlflow_mcp.init", tracking_uri=tracking_uri)

    @property
    def tools(self) -> list[str]:
        return [
            "start_run", "log_metrics", "log_params",
            "log_artifact", "end_run", "compare_runs", "get_best_run",
        ]

    async def call(self, tool: str, **kwargs: Any) -> Any:
        await self._validate_tool(tool)
        dispatch = {
            "start_run":    self._start_run,
            "log_metrics":  self._log_metrics,
            "log_params":   self._log_params,
            "log_artifact": self._log_artifact,
            "end_run":      self._end_run,
            "compare_runs": self._compare_runs,
            "get_best_run": self._get_best_run,
        }
        try:
            return await dispatch[tool](**kwargs)
        except MCPError:
            raise
        except Exception as exc:
            raise MCPError("mlflow", tool, str(exc)) from exc

    # ── Tool implementations ─────────────────────────────────────────────────

    async def _start_run(
        self,
        experiment_name: str,
        params: dict[str, Any],
        tags: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        mlflow.set_experiment(experiment_name)
        run = mlflow.start_run(tags=tags or {})
        mlflow.log_params({str(k): str(v) for k, v in params.items()})
        run_id = run.info.run_id
        log.info("mlflow_mcp.start_run", run_id=run_id, experiment=experiment_name)
        return {"run_id": run_id, "experiment": experiment_name}

    async def _log_metrics(
        self, run_id: str, metrics: dict[str, float], step: int | None = None
    ) -> dict[str, Any]:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(
                {k: float(v) for k, v in metrics.items()},
                step=step,
            )
        log.debug("mlflow_mcp.log_metrics", run_id=run_id, n=len(metrics))
        return {"success": True}

    async def _log_params(
        self, run_id: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_params({str(k): str(v) for k, v in params.items()})
        return {"success": True}

    async def _log_artifact(
        self, run_id: str, local_path: str
    ) -> dict[str, Any]:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifact(local_path)
        log.debug("mlflow_mcp.log_artifact", run_id=run_id, path=local_path)
        return {"success": True}

    async def _end_run(
        self, run_id: str, status: str = "FINISHED"
    ) -> dict[str, Any]:
        mlflow.end_run(status=status)
        log.info("mlflow_mcp.end_run", run_id=run_id, status=status)
        return {"success": True}

    async def _compare_runs(
        self, experiment_name: str
    ) -> list[dict[str, Any]]:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            return []
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
        )
        if runs.empty:
            return []
        return runs.to_dict(orient="records")

    async def _get_best_run(
        self,
        experiment_name: str,
        metric: str,
        mode: str = "max",   # "max" | "min"
    ) -> dict[str, Any]:
        runs = await self._compare_runs(experiment_name)
        if not runs:
            return {}
        metric_col = f"metrics.{metric}"
        valid = [r for r in runs if metric_col in r and r[metric_col] is not None]
        if not valid:
            return {}
        best = (
            max(valid, key=lambda r: r[metric_col])
            if mode == "max"
            else min(valid, key=lambda r: r[metric_col])
        )
        return best
