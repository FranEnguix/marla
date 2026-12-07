"""metadata.json must record the commit of the code that is actually executing.

Experiments run a clean git worktree through ``PYTHONPATH`` while launching
from another checkout; the commit of the launch directory then differs from
the executed code (research/comparisons/marla_architecture_improvements).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import marla
from marla.utils import versions


def _head(path: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=path,
                          check=True).stdout.strip()


def test_git_commit_is_the_imported_package_checkout_not_the_launch_directory(tmp_path, monkeypatch):
    package_dir = Path(marla.__file__).resolve().parent
    expected = _head(package_dir)
    # Launch from a different git repository: the old implementation
    # recorded this repository's HEAD.
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "x"],
                   cwd=tmp_path, check=True)
    other = _head(tmp_path)
    monkeypatch.chdir(tmp_path)

    assert versions.git_commit() == expected
    provenance = versions.code_provenance()
    assert provenance["git_commit"] == expected
    assert provenance["launch_directory_git_commit"] == other != expected
    assert provenance["source_path"] == str(package_dir)
    assert Path(provenance["repository_root"]).resolve() in package_dir.parents
    assert isinstance(provenance["git_dirty"], bool)


def test_launch_outside_any_repository_still_records_the_executed_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    provenance = versions.code_provenance()
    assert provenance["git_commit"] == _head(Path(marla.__file__).resolve().parent)
    assert provenance["launch_directory_git_commit"] is None


def test_dirty_status_ignores_untracked_files(monkeypatch):
    calls = []

    def fake_git(args, cwd):
        calls.append(args)
        return "" if args[0] == "status" else "abc"

    monkeypatch.setattr(versions, "_git", fake_git)
    assert versions.code_provenance()["git_dirty"] is False
    assert ["status", "--porcelain", "--untracked-files=no"] in calls
