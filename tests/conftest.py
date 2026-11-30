"""Shared pytest configuration for all test packages.

Also applies to tests/integration (tests/unit/conftest.py stays unit-only).
"""

from __future__ import annotations

from project6_1.core.config.settings import AppSettings

# Tests never read the developer's real .env file: settings are built from
# explicit env vars / constructor kwargs only. pydantic's synthesized
# __init__ does not expose the `_env_file` kwarg to type checkers, so this
# replaces the per-call `_env_file=None` overrides in tests.
AppSettings.model_config["env_file"] = None
