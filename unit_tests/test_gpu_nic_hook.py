"""The hook a vLLM container's Python imports to keep each rank on its own GPU's RDMA device."""

import importlib.util
import sys
import types

import pytest

import production_test_framework.vllm.server as server

HOOK = server.GPU_NIC_HOOK


@pytest.fixture
def nixl(tmp_path, monkeypatch):
    """A NIXL wheel's _api module, not imported yet, whose agent records the UCX devices it sees."""
    package = tmp_path / "nixl_fake"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "_api.py").write_text(
        "import os\n"
        "class nixl_agent:\n"
        "    def __init__(self, name):\n"
        "        self.name, self.devices = name, os.environ.get('UCX_NET_DEVICES')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv("UCX_NET_DEVICES", raising=False)
    yield "nixl_fake._api"
    for name in ("nixl_fake", "nixl_fake._api"):
        sys.modules.pop(name, None)


def _gpu(monkeypatch, device):
    """A torch whose process has set CUDA *device*, or none when *device* is None."""
    cuda = types.SimpleNamespace(
        is_initialized=lambda: device is not None,
        current_device=lambda: device,
        get_device_properties=lambda index: types.SimpleNamespace(pci_bus_id=f"0000:{index:02x}:00.0"),
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))


def _load_hook(monkeypatch, nics):
    """Imports the hook as the .pth does, with MOSAIC_GPU_NICS set to *nics*."""
    monkeypatch.setenv("MOSAIC_GPU_NICS", nics)
    # The hook's finder goes in a copy of meta_path, which the test's end puts back
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    spec = importlib.util.spec_from_file_location("mosaic_gpu_nic", HOOK)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_each_rank_sends_over_its_own_gpus_device(nixl, monkeypatch, capsys):
    _load_hook(monkeypatch, "mlx5_0:1,mlx5_1:1,mlx5_2:1")
    _gpu(monkeypatch, 1)
    agent = importlib.import_module(nixl).nixl_agent("rank1")
    assert (agent.name, agent.devices) == ("rank1", "mlx5_1:1")
    assert "cuda:1 at PCI 0000:01:00.0 sends over mlx5_1:1" in capsys.readouterr().err


def test_a_process_without_a_gpu_keeps_every_device(nixl, monkeypatch, capsys):
    monkeypatch.setenv("UCX_NET_DEVICES", "mlx5_0:1,mlx5_1:1")
    _load_hook(monkeypatch, "mlx5_0:1,mlx5_1:1")
    _gpu(monkeypatch, None)
    assert importlib.import_module(nixl).nixl_agent("api").devices == "mlx5_0:1,mlx5_1:1"
    assert "keeps every device" in capsys.readouterr().err


def test_without_nics_nothing_is_patched(nixl, monkeypatch):
    _load_hook(monkeypatch, "")
    _gpu(monkeypatch, 0)
    assert importlib.import_module(nixl).nixl_agent("rank0").devices is None
