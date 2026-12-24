"""Best-effort version/environment info, shared by ``marla version`` and metadata.json."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# codecarbon/optuna are optional extras (the `carbon`/`optuna` groups) --
# "not installed" is the correct, expected value for a plain platform
# install that never opted into either, not an error.
_TRACKED_MODULES = (
    "torch",
    "torch_geometric",
    "spade",
    "pydantic",
    "typer",
    "nasimemu",
    "transformers",
    "accelerate",
    "codecarbon",
    "optuna",
)


def collect_dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for module_name in _TRACKED_MODULES:
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[module_name] = "not installed"
    return versions


def python_version() -> str:
    return sys.version.split()[0]


def _git(args: list[str], cwd: Path | None) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=5, check=False, cwd=cwd
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def source_directory() -> Path:
    """Directory of the ``marla`` package that is actually imported -- which,
    with ``PYTHONPATH`` pointing at another worktree, need not be the
    current working directory's checkout."""
    import marla

    return Path(marla.__file__).resolve().parent


def git_commit() -> str | None:
    """Commit of the git checkout containing the *imported* ``marla``
    package (``None`` outside a git checkout).

    Earlier versions ran ``git rev-parse HEAD`` in the current working
    directory, which recorded the launch directory's HEAD instead of the
    executed code whenever ``PYTHONPATH`` selected another worktree.
    """
    return _git(["rev-parse", "HEAD"], source_directory()) or None


def launch_directory_git_commit() -> str | None:
    """HEAD of the current working directory's checkout (what ``git_commit``
    used to record), kept for comparison only."""
    return _git(["rev-parse", "HEAD"], None) or None


def code_provenance() -> dict[str, object]:
    """Which code is executing: the imported package path, its checkout's
    commit and root, and whether tracked files differ from that commit
    (untracked files are ignored, so gitignored experiment outputs inside
    the checkout do not count)."""
    source = source_directory()
    status = _git(["status", "--porcelain", "--untracked-files=no"], source)
    git_dir = _git(["rev-parse", "--absolute-git-dir"], source)
    common_dir = _git(["rev-parse", "--path-format=absolute", "--git-common-dir"], source)
    return {
        "source_path": str(source),
        "repository_root": _git(["rev-parse", "--show-toplevel"], source),
        "git_commit": git_commit(),
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], source),
        "git_dirty": None if status is None else bool(status),
        # A linked worktree (git worktree add) has its own git dir under the
        # main repository's common dir.
        "git_linked_worktree": None if git_dir is None or common_dir is None else git_dir != common_dir,
        "launch_directory_git_commit": launch_directory_git_commit(),
    }
