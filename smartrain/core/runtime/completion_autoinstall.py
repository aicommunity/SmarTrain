"""Best-effort automatic shell completion setup."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_STATE_ENV = "SMARTRAIN_AUTO_COMPLETION_RUNNING"
_DISABLE_ENV = "SMARTRAIN_DISABLE_AUTO_COMPLETION"

# Typer builds complete_var as ``_{prog.replace('-','_').upper()}_COMPLETE``.
# When invoked as ``python -m smartrain``, prog becomes ``python -m smartrain``
# and PowerShell gets invalid ``$Env:_PYTHON _M SMARTRAIN_COMPLETE``.
_ENV_SPACED_RE = re.compile(
    r"\$Env:([A-Za-z_][A-Za-z0-9_]*(?: +[A-Za-z0-9_]+)+)",
    re.IGNORECASE,
)
_CMD_PYTHON_M_RE = re.compile(
    r"(Register-ArgumentCompleter\s+-Native\s+-CommandName)\s+python\s+-m\s+smartrain\b",
    re.IGNORECASE,
)
_PIPE_PYTHON_M_RE = re.compile(
    r"(?m)^(\s*)python\s+-m\s+smartrain\s*\|",
    re.IGNORECASE,
)


def _state_file() -> Path:
    root = (
        os.environ.get("XDG_STATE_HOME")
        or os.path.join(os.path.expanduser("~"), ".local", "state")
    )
    return Path(root) / "smartrain" / "completion_autoinstall.json"


def _should_skip(argv: list[str]) -> bool:
    if os.environ.get(_DISABLE_ENV, "").strip() in {"1", "true", "yes"}:
        return True
    if os.environ.get(_STATE_ENV, "").strip() == "1":
        return True
    if os.environ.get("_SMARTRAIN_COMPLETE", "").strip():
        return True
    if os.environ.get("CI", "").strip():
        return True
    if "--install-completion" in argv or "--show-completion" in argv:
        return True
    return False


def _already_attempted() -> bool:
    path = _state_file()
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return bool(payload.get("attempted"))
    except Exception:
        return True


def _mark_attempted(success: bool, error: str = "") -> None:
    path = _state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"attempted": True, "success": bool(success), "error": str(error)}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_complete_var(prog_name: str) -> str:
    """Build a PowerShell/POSIX-safe ``_*_COMPLETE`` env var name."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(prog_name).replace("-", "_"))
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = "SMARTRAIN"
    return f"_{cleaned.upper()}_COMPLETE"


def sanitize_powershell_completion_text(text: str) -> str:
    """Fix Typer/Click PowerShell scripts that embed spaces in ``$Env:`` names."""

    def _fix_env(match: re.Match[str]) -> str:
        name = re.sub(r"\s+", "_", match.group(1))
        name = re.sub(r"_+", "_", name).rstrip("_")
        if not name.startswith("_"):
            name = f"_{name}"
        return f"$Env:{name}"

    out = _ENV_SPACED_RE.sub(_fix_env, text)
    out = _CMD_PYTHON_M_RE.sub(r"\1 smartrain", out)
    out = _PIPE_PYTHON_M_RE.sub(r"\1smartrain |", out)
    return out


def powershell_profile_paths() -> list[Path]:
    """Candidate Windows PowerShell profile paths (may not exist)."""
    home = Path.home()
    docs = home / "Documents"
    return [
        docs / "WindowsPowerShell" / "Microsoft.PowerShell_profile.ps1",
        docs / "PowerShell" / "Microsoft.PowerShell_profile.ps1",
    ]


def repair_powershell_profile(path: Path) -> bool:
    """Sanitize a profile in place. Returns True if the file was changed."""
    if not path.is_file():
        return False
    try:
        original = path.read_text(encoding="utf-8")
    except OSError:
        return False
    fixed = sanitize_powershell_completion_text(original)
    if fixed == original:
        return False
    try:
        path.write_text(fixed, encoding="utf-8")
    except OSError:
        return False
    return True


def repair_powershell_profiles() -> list[Path]:
    """Repair known PowerShell profiles; return paths that were modified."""
    changed: list[Path] = []
    for path in powershell_profile_paths():
        if repair_powershell_profile(path):
            changed.append(path)
    return changed


def _install_completion_command() -> list[str]:
    """Prefer the ``smartrain`` console script so Typer prog_name stays clean."""
    exe = shutil.which("smartrain")
    if exe:
        return [exe, "--install-completion"]
    return [sys.executable, "-m", "smartrain", "--install-completion"]


def ensure_completion_auto_setup(argv: list[str]) -> None:
    """Try one-time completion installation; never raise to caller."""
    if _should_skip(argv):
        return
    if _already_attempted():
        # Still repair previously broken profiles on later launches.
        try:
            repair_powershell_profiles()
        except Exception:
            pass
        return
    env = os.environ.copy()
    env[_STATE_ENV] = "1"
    try:
        proc = subprocess.run(
            _install_completion_command(),
            capture_output=True,
            text=True,
            timeout=20,
            env=env,
        )
        repair_powershell_profiles()
        _mark_attempted(
            success=(proc.returncode == 0),
            error=(proc.stderr or proc.stdout or "").strip()[:400],
        )
    except Exception as exc:
        try:
            repair_powershell_profiles()
        except Exception:
            pass
        _mark_attempted(success=False, error=str(exc))
