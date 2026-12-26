"""Workflow facade: model-test CLI."""

from __future__ import annotations

from smartrain.services.testing import model_test_cli_service as _impl
from smartrain.services.testing import model_test_cli_surface as _surface

has_complete_test_artifacts = _surface.has_complete_test_artifacts
has_matching_test_artifacts = _surface.has_matching_test_artifacts
is_interactive_allowed = _surface.is_interactive_allowed
preferred_run_model_path = _surface.preferred_run_model_path
print_numbered_options = _surface.print_numbered_options
prompt_choice = _surface.prompt_choice
prompt_text = _surface.prompt_text
prompt_yes_no = _surface.prompt_yes_no
subprocess = _surface.subprocess

main = _impl.main
build_model_test_arg_parser = _impl.build_model_test_arg_parser


def __getattr__(name: str):
    return getattr(_impl, name)
