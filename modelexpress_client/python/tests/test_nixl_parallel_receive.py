# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parallel receive via helper agents (MX_NIXL_NUM_AGENTS).

One UCX worker serializes intra-node cuda_ipc copies; sharding a receive
across independent agents runs them in parallel. These tests pin the
contract: default off, registration mirrored, descriptors sharded exactly
once across agents, and fallback to the primary agent whenever the helpers
cannot serve the receive.

Run: pytest tests/test_nixl_parallel_receive.py
"""

from __future__ import annotations

import torch

from modelexpress import nixl_transfer, p2p_pb2
from modelexpress.nixl_transfer import NixlTransferManager
from modelexpress.types import TensorDescriptor


class FakeAgent:
    def __init__(self, name, config=None):
        self.name = name
        self.registered = []
        self.deregistered = []
        self.removed = []
        self.prepped = []
        self.handles = []
        self.transferred = []
        self.released = []
        self.fetched = set()

    def register_memory(self, payload, mem_type=None, backends=None):
        self.registered.append((payload, mem_type))
        return object()

    def deregister_memory(self, registered):
        self.deregistered.append(registered)

    def get_agent_metadata(self):
        return b"md-" + self.name.encode()

    def add_remote_agent(self, metadata):
        return "src"

    def fetch_remote_metadata(self, name, ip, port):
        self.fetched.add(name)

    def check_remote_metadata(self, name):
        return name in self.fetched

    def remove_remote_agent(self, name):
        self.removed.append(name)

    def prep_xfer_dlist(self, agent_name, xfer_list, mem_type, backends=None):
        self.prepped.append((agent_name, list(xfer_list), mem_type))
        return ("prep", self.name, len(self.prepped))

    def make_prepped_xfer(self, operation, local_xfer_side, local_indices,
                          remote_xfer_side, remote_indices, backends=None):
        handle = ("handle", self.name, len(self.handles))
        self.handles.append(handle)
        return handle

    def transfer(self, handle):
        self.transferred.append(handle)

    def check_xfer_state(self, handle):
        return "DONE"

    def release_xfer_handle(self, handle):
        self.released.append(handle)


def _make_manager(monkeypatch, backend, num_agents=None, agent_cls=FakeAgent):
    if num_agents is None:
        monkeypatch.delenv("MX_NIXL_NUM_AGENTS", raising=False)
    else:
        monkeypatch.setenv("MX_NIXL_NUM_AGENTS", str(num_agents))
    monkeypatch.setattr(nixl_transfer, "NIXL_AVAILABLE", True)
    monkeypatch.setattr(nixl_transfer, "NixlAgent", agent_cls)
    monkeypatch.setattr(nixl_transfer, "nixl_agent_config", lambda **kw: None)
    mgr = NixlTransferManager(
        agent_name="tgt", device_id=0, accelerator_backend=backend
    )
    mgr.initialize()
    return mgr


def _catalog(n=8):
    tensors = {f"t{i}": torch.zeros(1024, dtype=torch.float16) for i in range(n)}
    source = [
        TensorDescriptor(
            name=name,
            addr=0x10000 + i * 4096,
            size=t.numel() * t.element_size(),
            device_id=0,
            dtype=str(t.dtype),
            mem_type=p2p_pb2.TENSOR_MEMORY_TYPE_DRAM,
        )
        for i, (name, t) in enumerate(tensors.items())
    ]
    return tensors, source


def _remote_addrs(agent):
    return [d[0] for name, descs, _ in agent.prepped if name == "src" for d in descs]


class TestParallelReceive:
    def test_default_off_keeps_single_agent(self, monkeypatch, mock_accelerator_backend_cls):
        mgr = _make_manager(monkeypatch, mock_accelerator_backend_cls())
        assert mgr._recv_agents == []
        tensors, source = _catalog()
        mgr.register_tensors(tensors)
        total, count, _ = mgr.receive_from_source(b"src-md", source)
        assert (total, count) == (8 * 2048, 8)
        assert len(mgr._agent.prepped) == 2
        assert len(_remote_addrs(mgr._agent)) == 8

    def test_helpers_shard_registration_and_per_tensor_receive(
        self, monkeypatch, mock_accelerator_backend_cls
    ):
        mgr = _make_manager(monkeypatch, mock_accelerator_backend_cls(), num_agents=4)
        agents = [mgr._agent] + mgr._recv_agents
        assert len(agents) == 4
        tensors, source = _catalog()
        mgr.register_tensors(tensors)
        local_addrs = {t.data_ptr() for t in tensors.values()}
        helper_addrs = [
            d[0]
            for helper in mgr._recv_agents
            for payload, _ in helper.registered
            for d in payload
        ]
        assert len(helper_addrs) == len(local_addrs)
        assert set(helper_addrs) == local_addrs

        total, count, _ = mgr.receive_from_source(b"src-md", source)
        assert (total, count) == (8 * 2048, 8)
        flat = [addr for a in agents for addr in _remote_addrs(a)]
        assert sorted(flat) == sorted(d.addr for d in source)
        assert sum(len(a.handles) for a in agents) == 8
        assert all(len(a.handles) >= 1 for a in mgr._recv_agents)
        for agent in agents:
            assert agent.transferred == agent.handles
            assert agent.released == agent.handles

    def test_p2p_endpoint_lets_helpers_fetch_metadata(
        self, monkeypatch, mock_accelerator_backend_cls
    ):
        mgr = _make_manager(monkeypatch, mock_accelerator_backend_cls(), num_agents=4)
        tensors, source = _catalog()
        mgr.register_tensors(tensors)
        mgr._remote_agents["src"] = ("127.0.0.1", 5555)
        total, count, _ = mgr.receive_from_source(
            b"", source, remote_agent_name="src"
        )
        assert (total, count) == (8 * 2048, 8)
        assert all(a.fetched == {"src"} for a in mgr._recv_agents)
        assert sum(len(a.handles) for a in mgr._recv_agents) == 8

    def test_empty_metadata_falls_back_to_primary(
        self, monkeypatch, mock_accelerator_backend_cls
    ):
        mgr = _make_manager(monkeypatch, mock_accelerator_backend_cls(), num_agents=4)
        tensors, source = _catalog()
        mgr.register_tensors(tensors)
        mgr.receive_from_source(b"", source, remote_agent_name="src")
        assert len(_remote_addrs(mgr._agent)) == 8
        assert all(a.prepped == [] for a in mgr._recv_agents)

    def test_catalog_mutation_falls_back_to_primary(
        self, monkeypatch, mock_accelerator_backend_cls
    ):
        mgr = _make_manager(monkeypatch, mock_accelerator_backend_cls(), num_agents=4)
        tensors, source = _catalog()
        mgr.register_tensors(tensors)
        extra = torch.zeros(8, dtype=torch.float16)
        mgr.register_additional_tensors({"extra": extra})
        assert not mgr._recv_synced
        source.append(
            TensorDescriptor(
                name="extra",
                addr=extra.data_ptr(),
                size=extra.numel() * extra.element_size(),
                device_id=0,
                dtype=str(extra.dtype),
                mem_type=p2p_pb2.TENSOR_MEMORY_TYPE_DRAM,
            )
        )
        mgr.receive_from_source(b"src-md", source)
        assert all(a.prepped == [] for a in mgr._recv_agents)

    def test_contiguous_tensors_coalesce_into_one_read(
        self, monkeypatch, mock_accelerator_backend_cls
    ):
        mgr = _make_manager(monkeypatch, mock_accelerator_backend_cls(), num_agents=4)
        buf = torch.zeros(4096, dtype=torch.float16)
        mgr.register_tensors({"whole": buf})
        views = {f"t{i}": buf[i * 1024 : (i + 1) * 1024] for i in range(4)}
        source = [
            TensorDescriptor(
                name=f"t{i}",
                addr=0x10000 + i * 2048,
                size=2048,
                device_id=0,
                dtype="torch.float16",
                mem_type=p2p_pb2.TENSOR_MEMORY_TYPE_DRAM,
            )
            for i in range(4)
        ]
        total, count, _ = mgr.receive_from_source(
            b"src-md", source, destination_tensors=views
        )
        assert (total, count) == (4 * 2048, 4)
        agents = [mgr._agent] + mgr._recv_agents
        assert sum(len(a.handles) for a in agents) == 1

    def test_prep_failure_retries_per_tensor(
        self, monkeypatch, mock_accelerator_backend_cls
    ):
        class PickyAgent(FakeAgent):
            def prep_xfer_dlist(self, agent_name, xfer_list, mem_type, backends=None):
                if any(d[1] > 2048 for d in xfer_list):
                    raise RuntimeError("NIXL_ERR_NOT_FOUND")
                return super().prep_xfer_dlist(
                    agent_name, xfer_list, mem_type, backends
                )

        mgr = _make_manager(
            monkeypatch, mock_accelerator_backend_cls(), num_agents=4,
            agent_cls=PickyAgent,
        )
        buf = torch.zeros(4096, dtype=torch.float16)
        mgr.register_tensors({"whole": buf})
        views = {f"t{i}": buf[i * 1024 : (i + 1) * 1024] for i in range(4)}
        source = [
            TensorDescriptor(
                name=f"t{i}",
                addr=0x10000 + i * 2048,
                size=2048,
                device_id=0,
                dtype="torch.float16",
                mem_type=p2p_pb2.TENSOR_MEMORY_TYPE_DRAM,
            )
            for i in range(4)
        ]
        total, count, _ = mgr.receive_from_source(
            b"src-md", source, destination_tensors=views
        )
        assert (total, count) == (4 * 2048, 4)
        agents = [mgr._agent] + mgr._recv_agents
        assert sum(len(a.handles) for a in agents) == 4

    def test_shutdown_cleans_helper_state(self, monkeypatch, mock_accelerator_backend_cls):
        mgr = _make_manager(monkeypatch, mock_accelerator_backend_cls(), num_agents=4)
        tensors, source = _catalog()
        mgr.register_tensors(tensors)
        mgr.receive_from_source(b"src-md", source)
        helpers = list(mgr._recv_agents)
        mgr.shutdown()
        for helper in helpers:
            assert helper.deregistered
            assert helper.removed == ["src"]
        assert mgr._recv_agents == []
