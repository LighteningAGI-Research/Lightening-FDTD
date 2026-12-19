"""Lightening FDTD client layer: shared protocol + local (serverless) + remote clients.

The default mode is serverless: :class:`~lightening_fdtd.client.local.LocalClient`
operates directly on local files with zero FastAPI dependency. ``--server <url>``
switches to :class:`~lightening_fdtd.client.remote.RemoteClient` (httpx + SSE),
which transparently uploads local GDS / mesh / material files as ``asset:<sha256>``.
"""

from __future__ import annotations

from .local import LocalClient
from .protocol import (
    AssetInfo,
    Capabilities,
    ErrorEnvelope,
    ExecutionRequest,
    JobRequest,
    JobState,
    JobSummary,
    ScaffoldRequest,
    ScaffoldResponse,
    ValidateRequest,
    ValidateResponse,
)
from .remote import RemoteClient

__all__ = [
    "LocalClient",
    "RemoteClient",
    "AssetInfo",
    "Capabilities",
    "ErrorEnvelope",
    "ExecutionRequest",
    "JobRequest",
    "JobState",
    "JobSummary",
    "ScaffoldRequest",
    "ScaffoldResponse",
    "ValidateRequest",
    "ValidateResponse",
]
