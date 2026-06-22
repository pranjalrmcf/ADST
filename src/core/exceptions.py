"""Typed exception hierarchy for ADST."""


class ADSTError(Exception):
    """Base exception for all ADST errors."""


class ConfigError(ADSTError):
    """Invalid or missing configuration."""


class AgentError(ADSTError):
    """Agent execution failure."""
    def __init__(self, agent_name: str, message: str) -> None:
        self.agent_name = agent_name
        super().__init__(f"[{agent_name}] {message}")


class MCPError(ADSTError):
    """MCP server tool call failure."""
    def __init__(self, server: str, tool: str, message: str) -> None:
        self.server = server
        self.tool = tool
        super().__init__(f"MCP[{server}.{tool}]: {message}")


class MemoryError(ADSTError):
    """ChromaDB / embedding failure."""


class DatabaseError(ADSTError):
    """SQLite / SQLAlchemy failure."""


class LeakageError(ADSTError):
    """Leakage detection pipeline failure."""


class ApprovalRejectedError(ADSTError):
    """Human rejected a workflow gate -- stops pipeline gracefully."""
    def __init__(self, gate_name: str, reason: str = "") -> None:
        self.gate_name = gate_name
        super().__init__(f"Approval rejected at gate '{gate_name}': {reason}")


class DataValidationError(ADSTError):
    """Dataset failed critical validation checks."""


class ModelTrainingError(ADSTError):
    """Experimentation / training failure."""
