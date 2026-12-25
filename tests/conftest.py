"""Pytest configuration for portable clean-HOME execution."""
from __future__ import annotations

from pathlib import Path

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    _ = config
    scripts_dir = Path.home() / ".gemini" / "config" / "scripts"
    if scripts_dir.is_dir():
        return
    skip_live = pytest.mark.skip(
        reason=f"live_host tests require installed host scripts under {scripts_dir}"
    )
    for item in items:
        if "live_host" in item.keywords:
            item.add_marker(skip_live)
