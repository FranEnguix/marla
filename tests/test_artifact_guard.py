"""The session-wide historical-artifact guard of tests/conftest.py."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

_spec = importlib.util.spec_from_file_location("_marla_tests_conftest", Path(__file__).with_name("conftest.py"))
_conftest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_conftest)
_artifact_snapshot, artifact_changes = _conftest._artifact_snapshot, _conftest.artifact_changes


def test_guard_detects_created_modified_and_deleted_files(tmp_path, monkeypatch):
    (tmp_path / "runs" / "exp" / "r1").mkdir(parents=True)
    (tmp_path / "research" / "study").mkdir(parents=True)
    kept = tmp_path / "runs" / "exp" / "r1" / "config.yaml"
    kept.write_text("a")
    gone = tmp_path / "research" / "study" / "report.md"
    gone.write_text("b")
    monkeypatch.delenv("MARLA_TEST_ARTIFACT_GUARD_IGNORE", raising=False)
    before = _artifact_snapshot(tmp_path)

    kept.write_text("overwritten by a test")
    os.utime(kept, ns=(before["runs/exp/r1/config.yaml"][0] + 10**9,) * 2)
    gone.unlink()
    (tmp_path / "runs" / "exp" / "r1" / "metadata.json").write_text("{}")

    changes = artifact_changes(before, _artifact_snapshot(tmp_path))
    assert "modified runs/exp/r1/config.yaml" in changes
    assert "deleted research/study/report.md" in changes
    assert "created runs/exp/r1/metadata.json" in changes


def test_guard_ignores_only_listed_directories(tmp_path, monkeypatch):
    (tmp_path / "research" / "active").mkdir(parents=True)
    (tmp_path / "research" / "frozen").mkdir(parents=True)
    monkeypatch.setenv("MARLA_TEST_ARTIFACT_GUARD_IGNORE", "research/active")
    before = _artifact_snapshot(tmp_path)
    (tmp_path / "research" / "active" / "log.txt").write_text("x")
    (tmp_path / "research" / "frozen" / "log.txt").write_text("x")
    assert artifact_changes(before, _artifact_snapshot(tmp_path)) == ["created research/frozen/log.txt"]
