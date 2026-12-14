# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A failed NIXL registration must not leave a half-initialized manager behind.

Regression cover for a restored replica that could never serve P2P. Observed on a
CRIU-restored vLLM worker: ``register_tensors`` hit ``ibv_reg_mr ... Bad address``
because one tensor still pointed into an unbacked ``cuMemAddressReserve`` range
(PROT_NONE) that wake-up had not re-materialized. The exception was swallowed --
correctly, P2P is best-effort -- but the agent created moments earlier stayed
alive, and with it the metadata listener socket on MX_METADATA_PORT + device_id.

That single leak produced both halves of the failure:

  * the re-registration that runs after restore died on "Address already in use",
    so one recoverable failure became permanent for the life of the process; and
  * ``publish_metadata`` treats a non-None manager as "ready to serve", so the
    worker advertised itself to the MX server anyway and peers selected a source
    that could not transfer a byte.

Run: pytest tests/test_nixl_registration_failure.py
"""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from modelexpress.load_strategy import base
from modelexpress.load_strategy.context import LoadContext


class FakeManager:
    """Stand-in for NixlTransferManager recording teardown."""

    def __init__(self, shutdown_raises: bool = False):
        self.tensor_descriptors: list[object] = []
        self.shutdown_calls = 0
        self.shutdown_raises = shutdown_raises

    def register_tensors(self, tensors):
        raise RuntimeError("NIXL_ERR_BACKEND")

    def register_arena(self, arena, tensors):
        raise RuntimeError("NIXL_ERR_BACKEND")

    def register_additional_tensors(self, tensors):
        raise RuntimeError("NIXL_ERR_BACKEND")

    def shutdown(self):
        self.shutdown_calls += 1
        if self.shutdown_raises:
            raise RuntimeError("agent already gone")


def _ctx():
    return LoadContext(
        model_config=SimpleNamespace(),
        load_config=SimpleNamespace(),
        target_device=torch.device("cpu"),
        local_rank=0,
        p2p_enabled=True,
        p2p_role="main",
        shared_nixl_manager=None,
        global_rank=0,
        worker_rank=0,
        device_id=0,
        tensors={"w": object()},
        nixl_manager=None,
        vmm_arena=None,
        adapter=MagicMock(),
        accelerator_backend=SimpleNamespace(name="cuda"),
        mx_client=MagicMock(),
        identity=MagicMock(),
        worker_id="w0",
        source_ready_fn=None,
    )


@pytest.fixture
def patched(monkeypatch):
    """Take the environment checks out of the picture; they are not under test."""
    monkeypatch.setattr(base, "is_nixl_available", lambda: True)
    monkeypatch.setattr(base, "_metadata_publication_configured", lambda ctx: True)


def test_failed_registration_tears_down_the_manager(patched):
    """The leaked agent is what wedges the port, so it must be shut down."""
    manager = FakeManager()
    ctx = _ctx()

    with patch.object(base, "_init_nixl_manager", return_value=manager):
        base.register_tensors(MagicMock(), ctx, reuse_discovered=True)

    assert manager.shutdown_calls == 1, "agent must be released, not leaked"
    assert ctx.nixl_manager is None


def test_failed_registration_does_not_publish(patched):
    """A source that cannot transfer must not be advertised to the MX server."""
    manager = FakeManager()
    ctx = _ctx()

    with patch.object(base, "_init_nixl_manager", return_value=manager):
        base.register_tensors(MagicMock(), ctx, reuse_discovered=True)

    with patch.object(base, "publish_metadata_and_ready") as publish:
        base.publish_metadata(ctx)

    publish.assert_not_called()


def test_retry_after_failure_can_build_a_fresh_manager(patched):
    """The point of the teardown: the next attempt is not poisoned by the first.

    Previously ctx.nixl_manager stayed set, so the retry either reused a dead
    manager or raced a still-bound port. Clearing it lets _init_nixl_manager run
    again and bind cleanly.
    """
    ctx = _ctx()
    with patch.object(base, "_init_nixl_manager", return_value=FakeManager()):
        base.register_tensors(MagicMock(), ctx, reuse_discovered=True)
    assert ctx.nixl_manager is None

    healthy = MagicMock()
    healthy.tensor_descriptors = []
    with patch.object(base, "_init_nixl_manager", return_value=healthy) as init:
        base.register_tensors(MagicMock(), ctx, reuse_discovered=True)

    init.assert_called_once()
    assert ctx.nixl_manager is healthy
    healthy.register_tensors.assert_called_once()


def test_shutdown_failure_still_clears_the_manager(patched):
    """Teardown is best-effort, but the reference must go regardless.

    If shutdown() itself fails the port may stay bound -- nothing we can do -- but
    keeping the manager would additionally advertise a dead source.
    """
    manager = FakeManager(shutdown_raises=True)
    ctx = _ctx()

    with patch.object(base, "_init_nixl_manager", return_value=manager):
        base.register_tensors(MagicMock(), ctx, reuse_discovered=True)

    assert ctx.nixl_manager is None


def test_failed_draft_registration_keeps_the_shared_manager(patched):
    """A draft registers into the main load's agent, which it must not shut down."""
    shared = FakeManager()
    ctx = _ctx()
    ctx.p2p_role = "draft"
    ctx.shared_nixl_manager = shared

    base.register_tensors(MagicMock(), ctx, reuse_discovered=True)

    assert shared.shutdown_calls == 0, "the main load still serves from this agent"
    assert ctx.nixl_manager is None


def test_listener_failure_names_the_port_setting(patched, monkeypatch):
    monkeypatch.setenv("MX_METADATA_PORT", "5555")
    ctx = _ctx()
    ctx.device_id = 2

    with patch.object(
        base, "_init_nixl_manager", side_effect=RuntimeError("Address already in use")
    ), patch.object(base.logger, "warning") as warning:
        base.register_tensors(MagicMock(), ctx, reuse_discovered=True)

    message = warning.call_args.args[0]
    assert "5557 = MX_METADATA_PORT (5555) + device_id (2)" in message
    assert "Address already in use" in message
    assert ctx.nixl_manager is None


class _SuccessManager:
    def __init__(self):
        self.tensor_descriptors: list[object] = []
        self.shutdown_calls = 0

    def register_tensors(self, tensors):
        pass

    def shutdown(self):
        self.shutdown_calls += 1


def _discovery_ctx():
    ctx = _ctx()
    ctx.tensors = {}
    ctx.accelerator_backend = SimpleNamespace(name="cuda", set_device=MagicMock())
    ctx.adapter.discover_tensors.return_value = {"w": torch.zeros(4)}
    return ctx


def test_ppu_overlaps_agent_init_with_discovery(patched, monkeypatch):
    monkeypatch.setattr(base, "is_ppu_device", lambda: True)
    monkeypatch.setattr(base, "undiscovered_parameters", lambda *a, **k: [])
    manager = _SuccessManager()
    ctx = _discovery_ctx()
    started = threading.Event()

    def _init(*args, **kwargs):
        started.set()
        return manager

    def _discover(result):
        assert started.wait(5), "agent init must run during discovery on PPU"
        return {"w": torch.zeros(4)}

    ctx.adapter.discover_tensors.side_effect = _discover
    with patch.object(base, "_init_nixl_manager", side_effect=_init):
        base.register_tensors(MagicMock(), ctx)

    assert ctx.nixl_manager is manager


def test_non_ppu_keeps_serial_agent_init(patched, monkeypatch):
    monkeypatch.setattr(base, "is_ppu_device", lambda: False)
    monkeypatch.setattr(base, "undiscovered_parameters", lambda *a, **k: [])
    order = []
    manager = _SuccessManager()
    ctx = _discovery_ctx()
    ctx.adapter.discover_tensors.side_effect = lambda result: (
        order.append("discover"),
        {"w": torch.zeros(4)},
    )[1]

    def _init(*args, **kwargs):
        order.append("init")
        return manager

    with patch.object(base, "_init_nixl_manager", side_effect=_init):
        base.register_tensors(MagicMock(), ctx)

    assert order == ["discover", "init"]
    assert ctx.nixl_manager is manager


def test_ppu_discovery_failure_shuts_down_background_agent(patched, monkeypatch):
    monkeypatch.setattr(base, "is_ppu_device", lambda: True)
    monkeypatch.setattr(base, "undiscovered_parameters", lambda *a, **k: [])
    manager = _SuccessManager()
    ctx = _discovery_ctx()
    ctx.adapter.discover_tensors.side_effect = RuntimeError("walk failed")

    with patch.object(base, "_init_nixl_manager", return_value=manager):
        base.register_tensors(MagicMock(), ctx)

    assert manager.shutdown_calls == 1, "background agent must not leak the port"
    assert ctx.nixl_manager is None


@pytest.mark.parametrize("signal", [asyncio.CancelledError, KeyboardInterrupt])
def test_ppu_cancellation_releases_background_agent_and_propagates(
    patched, monkeypatch, signal
):
    """Cancellation bypasses ``except Exception``; the listener port must still
    be released, and the signal must not be swallowed by the degrade path."""
    monkeypatch.setattr(base, "is_ppu_device", lambda: True)
    monkeypatch.setattr(base, "undiscovered_parameters", lambda *a, **k: [])
    manager = _SuccessManager()
    ctx = _discovery_ctx()
    started = threading.Event()

    def _init(*args, **kwargs):
        started.set()
        return manager

    def _discover(result):
        assert started.wait(5), "agent init must be in flight before cancellation"
        raise signal()

    ctx.adapter.discover_tensors.side_effect = _discover
    with patch.object(base, "_init_nixl_manager", side_effect=_init):
        with pytest.raises(signal):
            base.register_tensors(MagicMock(), ctx)

    assert manager.shutdown_calls == 1, "cancellation must not leak the port"
    assert ctx.nixl_manager is None


def test_ppu_thread_start_failure_degrades_gracefully(patched, monkeypatch):
    monkeypatch.setattr(base, "is_ppu_device", lambda: True)
    monkeypatch.setattr(base, "undiscovered_parameters", lambda *a, **k: [])
    ctx = _discovery_ctx()

    class _NoStart:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

        def join(self):
            raise AssertionError("must not join an unstarted thread")

    monkeypatch.setattr(base.threading, "Thread", _NoStart)
    with patch.object(base, "_init_nixl_manager") as init:
        base.register_tensors(MagicMock(), ctx)

    assert ctx.nixl_manager is None
    init.assert_not_called()


def test_ppu_rebinds_device_on_the_calling_thread(patched, monkeypatch):
    monkeypatch.setattr(base, "is_ppu_device", lambda: True)
    monkeypatch.setattr(base, "undiscovered_parameters", lambda *a, **k: [])
    ctx = _discovery_ctx()
    ctx.device_id = 2
    calls = []
    ctx.accelerator_backend.set_device.side_effect = lambda d: calls.append(
        (d, threading.get_ident())
    )
    manager = _SuccessManager()

    with patch.object(base, "_init_nixl_manager", return_value=manager):
        base.register_tensors(MagicMock(), ctx)

    assert calls[-1] == (2, threading.get_ident())
    assert ctx.nixl_manager is manager
