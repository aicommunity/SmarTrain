#!/usr/bin/env python3
"""CLI facade: implementation in smartrain.services.analyze.cli_commands."""

from __future__ import annotations

from typing import Any

from smartrain.services.analyze import cli_commands as _impl
from smartrain.services.analyze import workflow_dispatch as _dispatch

build_analyze_arg_parser = _impl.build_analyze_arg_parser
main = _impl.main
prompt_choice = _impl.prompt_choice
prompt_int = _impl.prompt_int
prompt_text = _impl.prompt_text


def __getattr__(name: str) -> Any:
    return getattr(_dispatch, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
