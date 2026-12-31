"""
Imported at the start of every Python process of a vLLM container, from a .pth file: when
MOSAIC_GPU_NICS lists an RDMA device for each of the container's GPUs, in CUDA device order,
each process's NIXL agent sends its KV cache over its own GPU's device alone. vLLM gives every
rank the same UCX devices, and UCX then puts all ranks on the first of them that are as near.
Only a process that imports NIXL has its agent patched, when it does.
"""

import os
import sys

NICS = [nic for nic in os.environ.get("MOSAIC_GPU_NICS", "").split(",") if nic]


def _say(message):
    print(f"mosaic_gpu_nic: {message}", file=sys.stderr, flush=True)


def _pin(api):
    """Make *api*'s NIXL agents send over the device of the process's GPU."""
    init = api.nixl_agent.__init__

    def on_own_nic(self, *args, **kwargs):
        import torch

        # A rank's worker has set its GPU by now; any other process keeps every device
        device = torch.cuda.current_device() if torch.cuda.is_initialized() else None
        if device is None or device >= len(NICS):
            _say(f"pid {os.getpid()} keeps every device: it has no GPU of the {len(NICS)} listed")
        else:
            os.environ["UCX_NET_DEVICES"] = NICS[device]
            bus = getattr(torch.cuda.get_device_properties(device), "pci_bus_id", "?")
            _say(f"cuda:{device} at PCI {bus} sends over {NICS[device]}")
        init(self, *args, **kwargs)

    api.nixl_agent.__init__ = on_own_nic


class _OnImport:
    """Patches NIXL's agent once its module loads: nixl._api, or the wheel's own, such as nixl_cu13._api."""

    def find_spec(self, name, path=None, target=None):
        if not (name.startswith("nixl") and name.endswith("._api")):
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(name, path, target)
            if spec and spec.loader:

                def exec_module(module, load=spec.loader.exec_module):
                    load(module)
                    if hasattr(module, "nixl_agent"):
                        _pin(module)

                spec.loader.exec_module = exec_module
                return spec
        return None


if NICS:
    sys.meta_path.insert(0, _OnImport())
