"""Antigravity agent evaluation harness built on UK AISI inspect_ai."""
from __future__ import annotations

__version__ = "0.1.0"

# Ensure local-openai ModelAPI provider is registered with inspect_ai on import.
from agy_eval import local_model as _local_model  # noqa: F401
