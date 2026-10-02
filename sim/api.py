"""Experimental v0 public boundary for CLC-Bench pool treatments.

This module deliberately exposes only JSON-compatible values. CLC-Bench uses
the package CLI out of process while the GPL distribution boundary is open.
"""

from __future__ import annotations

from typing import Any

from .benchmark import capabilities as _capabilities
from .benchmark import run_benchmark as _run_benchmark
from .market_profiles import get_profile, list_profiles


def capabilities() -> dict[str, Any]:
    return _capabilities()


def profiles() -> list[dict[str, Any]]:
    return [profile.resolved() for profile in list_profiles()]


def resolve_profile(profile_id: str) -> dict[str, Any]:
    return get_profile(profile_id).resolved()


def run_benchmark(request: object) -> dict[str, Any]:
    return _run_benchmark(request)
