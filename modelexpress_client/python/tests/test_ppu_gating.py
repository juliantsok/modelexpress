# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PPU gating: the PPU-specific load paths must stay off on other platforms.

Run: pytest tests/test_ppu_gating.py
"""

import pytest

from modelexpress import nixl_transfer


@pytest.fixture(autouse=True)
def _reset_detection(monkeypatch):
    monkeypatch.setattr(nixl_transfer, "_PPU_DEVICE", None)


def _device(monkeypatch, name, available=True):
    monkeypatch.setattr(nixl_transfer.torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(nixl_transfer.torch.cuda, "get_device_name", lambda i: name)


def test_ppu_detected_by_device_name(monkeypatch):
    _device(monkeypatch, "ZW-M890P")
    assert nixl_transfer.is_ppu_device() is True


def test_other_accelerators_are_not_ppu(monkeypatch):
    _device(monkeypatch, "NVIDIA B200")
    assert nixl_transfer.is_ppu_device() is False


def test_no_accelerator_is_not_ppu(monkeypatch):
    _device(monkeypatch, "ZW-M890P", available=False)
    assert nixl_transfer.is_ppu_device() is False


def test_detection_is_cached(monkeypatch):
    _device(monkeypatch, "ZW-M890P")
    assert nixl_transfer.is_ppu_device() is True
    _device(monkeypatch, "NVIDIA B200")
    assert nixl_transfer.is_ppu_device() is True

