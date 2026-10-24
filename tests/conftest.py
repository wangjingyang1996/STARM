"""Pytest configuration for GitHub STARM tests.

Ensures the project root is on sys.path for imports.
"""

from __future__ import annotations

import sys
from pathlib import Path


def pytest_configure(config):
    """Add project root to sys.path before running tests."""
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))