"""
src/mcp/plot_server.py
----------------------
Plot MCP Server — matplotlib figure persistence and retrieval.

Tools exposed:
  save_plot(fig_bytes, plot_type, analysis_id, title, metadata?) -> {path, id}
  get_plot(plot_id)                                              -> {path, base64}
  list_plots(analysis_id)                                        -> list[plot_dicts]
  delete_plot(plot_id)                                           -> {success}
"""

from __future__ import annotations

import base64
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.mcp.base_server import BaseMCPServer
from src.core.exceptions import MCPError
from src.core.logging import get_logger

log = get_logger(__name__)


class PlotMCPServer(BaseMCPServer):
    server_name = "plot"

    def __init__(self, settings: Any) -> None:
        self.settings  = settings
        self.plots_dir = Path(settings.paths.plots_dir)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        # In-memory index (also persisted to plots table via SQLite MCP)
        self._index: dict[str, dict[str, Any]] = {}

    @property
    def tools(self) -> list[str]:
        return ["save_plot", "get_plot", "list_plots", "delete_plot"]

    async def call(self, tool: str, **kwargs: Any) -> Any:
        await self._validate_tool(tool)
        dispatch = {
            "save_plot":   self._save_plot,
            "get_plot":    self._get_plot,
            "list_plots":  self._list_plots,
            "delete_plot": self._delete_plot,
        }
        try:
            return await dispatch[tool](**kwargs)
        except MCPError:
            raise
        except Exception as exc:
            raise MCPError("plot", tool, str(exc)) from exc

    # ── Tool implementations ─────────────────────────────────────────────────

    async def _save_plot(
        self,
        fig_bytes: bytes | str,
        plot_type: str,
        analysis_id: str,
        title: str,
        metadata: dict[str, Any] | None = None,
        fmt: str = "png",
    ) -> dict[str, Any]:
        """
        Persist a matplotlib figure (as bytes or base64 string).

        Parameters
        ----------
        fig_bytes    Raw PNG/SVG bytes, or base64-encoded string.
        plot_type    e.g. "correlation_matrix", "target_distribution".
        analysis_id  Links the plot to an analysis run.
        title        Human-readable plot title.
        metadata     Optional extra key-value metadata.
        fmt          File extension: "png" | "svg" (default "png").
        """
        plot_id = str(uuid.uuid4())

        # Decode if base64
        if isinstance(fig_bytes, str):
            raw_bytes = base64.b64decode(fig_bytes)
        else:
            raw_bytes = fig_bytes

        # Write to disk: artifacts/plots/<analysis_id>/<plot_type>_<id>.png
        subdir  = self.plots_dir / analysis_id
        subdir.mkdir(parents=True, exist_ok=True)
        filename = f"{plot_type}_{plot_id[:8]}.{fmt}"
        filepath = subdir / filename
        filepath.write_bytes(raw_bytes)

        record = {
            "id":          plot_id,
            "analysis_id": analysis_id,
            "plot_type":   plot_type,
            "filepath":    str(filepath),
            "title":       title,
            "plot_meta":   json.dumps(metadata or {}),
            "created_at":  datetime.now(timezone.utc).isoformat(),
        }
        self._index[plot_id] = record

        log.info("plot_mcp.saved", plot_id=plot_id, path=str(filepath))
        return {"id": plot_id, "path": str(filepath), "title": title}

    async def _get_plot(self, plot_id: str) -> dict[str, Any]:
        if plot_id not in self._index:
            raise MCPError("plot", "get_plot", f"Plot '{plot_id}' not found in index")

        record   = self._index[plot_id]
        filepath = Path(record["filepath"])
        if not filepath.exists():
            raise MCPError("plot", "get_plot", f"Plot file missing: {filepath}")

        raw_bytes = filepath.read_bytes()
        b64       = base64.b64encode(raw_bytes).decode("ascii")
        return {
            "id":        plot_id,
            "path":      str(filepath),
            "base64":    b64,
            "plot_type": record["plot_type"],
            "title":     record["title"],
        }

    async def _list_plots(self, analysis_id: str) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in rec.items() if k != "base64"}
            for rec in self._index.values()
            if rec.get("analysis_id") == analysis_id
        ]

    async def _delete_plot(self, plot_id: str) -> dict[str, Any]:
        if plot_id not in self._index:
            return {"success": False, "reason": "not found"}
        record   = self._index.pop(plot_id)
        filepath = Path(record["filepath"])
        if filepath.exists():
            filepath.unlink()
        return {"success": True, "id": plot_id}


# ── Utility: save a matplotlib Figure to bytes for the MCP ──────────────────

def figure_to_bytes(fig: Any, fmt: str = "png", dpi: int = 150) -> bytes:
    """
    Convert a matplotlib Figure to PNG bytes without saving to disk.
    Used by agents to prepare the fig_bytes argument for save_plot().
    """
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.read()
