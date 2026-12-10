"""Merging a configured fragment into a tool's declared JSON schema."""

from typing import Any


def merge_schema(base: Any, patch: Any) -> Any:
    """``patch`` laid over ``base``: objects merge key by key, recursively;
    any other value (a list such as ``required``, a string, a number)
    replaces the one in ``base``. Neither argument is changed."""
    if not isinstance(base, dict) or not isinstance(patch, dict):
        return patch
    merged = dict(base)
    for key, value in patch.items():
        merged[key] = merge_schema(base.get(key), value) if key in base else value
    return merged
