"""Antigravity agent evaluation harness built on UK AISI inspect_ai."""
from __future__ import annotations

from typing import Any

__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    if name == "_local_model":
        from agy_eval import local_model

        return local_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
