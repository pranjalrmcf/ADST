"""
src/mcp/file_server.py
----------------------
File MCP Server — dataset access tools.

Tools exposed:
  read_dataset(path, nrows?)       -> dict with records + schema
  list_datasets(directory?)        -> list of dataset metadata dicts
  write_artifact(path, content)    -> {success, path}
  read_artifact(path)              -> {content}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.mcp.base_server import BaseMCPServer
from src.core.exceptions import MCPError
from src.core.logging import get_logger

log = get_logger(__name__)

_SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


class FileMCPServer(BaseMCPServer):
    server_name = "file"

    def __init__(self, settings: Any) -> None:
        self.settings  = settings
        self.data_dir  = Path(settings.paths.data_dir)
        self.artifacts_dir = Path(settings.paths.artifacts_dir)

    @property
    def tools(self) -> list[str]:
        return ["read_dataset", "list_datasets", "write_artifact", "read_artifact"]

    async def call(self, tool: str, **kwargs: Any) -> Any:
        await self._validate_tool(tool)
        dispatch = {
            "read_dataset":   self._read_dataset,
            "list_datasets":  self._list_datasets,
            "write_artifact": self._write_artifact,
            "read_artifact":  self._read_artifact,
        }
        try:
            return await dispatch[tool](**kwargs)
        except MCPError:
            raise
        except Exception as exc:
            raise MCPError("file", tool, str(exc)) from exc

    # ── Tool implementations ─────────────────────────────────────────────────

    async def _read_dataset(
        self,
        path: str,
        nrows: int | None = None,
    ) -> dict[str, Any]:
        fpath = Path(path)
        if not fpath.exists():
            raise MCPError("file", "read_dataset", f"File not found: {path}")

        suffix = fpath.suffix.lower()
        if suffix not in _SUPPORTED_EXTENSIONS:
            raise MCPError(
                "file", "read_dataset",
                f"Unsupported file type '{suffix}'. Supported: {_SUPPORTED_EXTENSIONS}"
            )

        log.info("file_mcp.read_dataset", path=path, nrows=nrows)

        if suffix == ".csv":
            df = pd.read_csv(fpath, nrows=nrows, low_memory=False)
        else:
            df = pd.read_excel(fpath, nrows=nrows)

        schema = {col: str(dtype) for col, dtype in df.dtypes.items()}
        return {
            "n_rows":   len(df),
            "n_cols":   len(df.columns),
            "columns":  df.columns.tolist(),
            "schema":   schema,
            "records":  df.to_dict(orient="records"),
            "path":     str(fpath.resolve()),
        }

    async def _list_datasets(self, directory: str | None = None) -> list[dict[str, Any]]:
        scan_dir = Path(directory) if directory else self.data_dir
        results  = []
        for fpath in sorted(scan_dir.rglob("*")):
            if fpath.suffix.lower() in _SUPPORTED_EXTENSIONS:
                try:
                    stat = fpath.stat()
                    results.append({
                        "name":       fpath.name,
                        "path":       str(fpath),
                        "size_bytes": stat.st_size,
                        "extension":  fpath.suffix.lower(),
                    })
                except OSError:
                    pass
        log.info("file_mcp.list_datasets", found=len(results))
        return results

    async def _write_artifact(self, path: str, content: str) -> dict[str, Any]:
        fpath = Path(path)
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")
        log.info("file_mcp.write_artifact", path=str(fpath))
        return {"success": True, "path": str(fpath)}

    async def _read_artifact(self, path: str) -> dict[str, Any]:
        fpath = Path(path)
        if not fpath.exists():
            raise MCPError("file", "read_artifact", f"Artifact not found: {path}")
        content = fpath.read_text(encoding="utf-8")
        return {"content": content, "path": str(fpath)}
