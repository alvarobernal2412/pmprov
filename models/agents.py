"""Agent and execution-environment models."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class AgentType(str, Enum):
    """Distinguishes human analysts from automated scripts / systems."""

    HUMAN = "human"
    AUTOMATED = "automated"
    AI = "ai"


class Agent(BaseModel):
    """
    Represents the entity (human or system) that performs an AnalysisStep.

    UML attributes: agentId, agentType (plus name, model and config for AI agents)
    """

    agent_id: str = Field(..., description="Unique identifier for the agent.")
    agent_type: AgentType = Field(
        ..., description="Whether the agent is a human analyst or an automated system."
    )
    username: Optional[str] = Field(
        None, description="OS username of the agent, captured at session start."
    )
    name: Optional[str] = Field(None, description="Display name of the agent.")
    model: Optional[str] = Field(
        None, description="Model identifier for an AI agent (e.g., 'claude-fable-5-2')."
    )
    config: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Model configuration (system prompt version, effort, temperature, tools). "
            "Must be JSON-serialisable and must hold no secrets (API keys, tokens): "
            "it is stored in the provenance database."
        ),
    )


class RuntimeEnvironment(BaseModel):
    """
    Captures the execution environment of an AnalysisStep to enable reproducibility (R2).

    UML attributes: envId, toolVersion, libraryVersions, runtime
    """

    env_id: str = Field(..., description="Unique identifier for this environment snapshot.")
    tool_version: str = Field(
        ..., description="Version of the primary analysis tool (e.g., Python 3.11)."
    )
    library_versions: dict[str, str] = Field(
        default_factory=dict,
        description="Map of library name → version string (e.g., {'pandas': '2.2.1'}).",
    )
    runtime: Optional[str] = Field(
        None,
        description="Free-form description of the runtime platform (OS, hardware, etc.).",
    )


__all__ = [
    "AgentType",
    "Agent",
    "RuntimeEnvironment",
]
