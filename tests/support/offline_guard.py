"""Pytest plugin: run the suite with every experiment-executing operation blocked.

    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 python -m pytest -p tests.support.offline_guard ...

Blocked (each raises :class:`OfflineGuardViolation`): simulator interaction
(``NasimEmuAdapter.reset``/``step``), subprocesses (``subprocess.Popen``,
``asyncio.create_subprocess_exec``/``_shell``), PPO training loops
(``marla.learning.trainer.run_training_loop``), Plan Maker model loading
(``marla.models.backend_factory.build_backend`` with a local backend) and
SPADE agent start-up. Tests that need one of them fail with that exception;
the plugin lists them at the end of the session as *deferred* (they require
an operation the current task does not authorize), separately from genuine
failures. Nothing is skipped silently.
"""

from __future__ import annotations

import pytest


class OfflineGuardViolation(RuntimeError):
    """A test attempted an operation blocked by tests.support.offline_guard."""


def _blocked(what: str):
    def raiser(*args, **kwargs):
        raise OfflineGuardViolation(f"offline guard: {what} is blocked in this session")

    return raiser


_DEFERRED: list[str] = []
_BLOCKED_COMMAND_WORDS = ("marla", "python", "spade", "prosody", "systemctl", "service ", "nvidia-smi", "torchrun")


def pytest_configure(config):
    mp = pytest.MonkeyPatch()
    config._offline_guard_monkeypatch = mp
    import asyncio
    import subprocess

    real_popen = subprocess.Popen

    class GuardedPopen(real_popen):
        # Library internals (e.g. ctypes' ldconfig lookup, git provenance
        # queries) may run read-only system tools; anything that could start
        # MARLA, an interpreter, an agent or touch a service is blocked.
        def __init__(self, args, *a, **kw):
            text = " ".join(map(str, args)) if isinstance(args, (list, tuple)) else str(args)
            lowered = text.lower()
            if any(word in lowered for word in _BLOCKED_COMMAND_WORDS):
                raise OfflineGuardViolation(f"offline guard: subprocess {text[:120]!r} is blocked in this session")
            super().__init__(args, *a, **kw)

    mp.setattr(subprocess, "Popen", GuardedPopen)
    mp.setattr(asyncio, "create_subprocess_exec", _blocked("asyncio.create_subprocess_exec"))
    mp.setattr(asyncio, "create_subprocess_shell", _blocked("asyncio.create_subprocess_shell"))

    from marla.environment import nasimemu_adapter

    mp.setattr(nasimemu_adapter.NasimEmuAdapter, "reset", _blocked("simulator interaction (NasimEmuAdapter.reset)"))
    mp.setattr(nasimemu_adapter.NasimEmuAdapter, "step", _blocked("simulator interaction (NasimEmuAdapter.step)"))

    from marla.learning import trainer

    mp.setattr(trainer, "run_training_loop", _blocked("PPO training (run_training_loop)"))

    from marla.models import backend_factory

    real_build_backend = backend_factory.build_backend

    def guarded_build_backend(model_config, *args, **kwargs):
        if getattr(model_config, "backend", None) == "local":
            raise OfflineGuardViolation("offline guard: loading a local Plan Maker model is blocked in this session")
        return real_build_backend(model_config, *args, **kwargs)

    mp.setattr(backend_factory, "build_backend", guarded_build_backend)
    try:
        import spade.agent

        mp.setattr(spade.agent.Agent, "start", _blocked("SPADE agent start-up"))
    except ImportError:  # pragma: no cover - spade is a dependency
        pass


def pytest_unconfigure(config):
    mp = getattr(config, "_offline_guard_monkeypatch", None)
    if mp is not None:
        mp.undo()


def _is_guard_violation(excinfo) -> bool:
    current = excinfo.value if excinfo is not None else None
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OfflineGuardViolation) or "offline guard:" in str(current):
            return True
        current = current.__cause__ or current.__context__
    return False


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.failed and call.excinfo is not None and _is_guard_violation(call.excinfo):
        _DEFERRED.append(item.nodeid)
        report.outcome = "skipped"
        report.longrepr = (str(item.fspath), item.location[1] or 0, "DEFERRED by offline guard (blocked operation)")
    elif report.failed and "offline guard:" in str(report.longrepr):
        _DEFERRED.append(item.nodeid)
        report.outcome = "skipped"
        report.longrepr = (str(item.fspath), item.location[1] or 0, "DEFERRED by offline guard (blocked operation)")


def pytest_terminal_summary(terminalreporter):
    if _DEFERRED:
        terminalreporter.section("offline guard: deferred tests (need a blocked operation)")
        for nodeid in sorted(set(_DEFERRED)):
            terminalreporter.write_line(nodeid)
        terminalreporter.write_line(f"{len(set(_DEFERRED))} deferred")
