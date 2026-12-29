# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for starting vLLM in docker on a host."""

import json
import shlex
from unittest.mock import MagicMock, patch

import pytest

from production_test_framework.host import Host
from production_test_framework.ssh import CommandResult
from production_test_framework.vllm import server
from production_test_framework.vllm.mooncake_store import MooncakeStore, rdma_devices, rdma_ports
from production_test_framework.vllm.server import (
    AMD,
    NVIDIA,
    Node,
    Pool,
    VllmDeployment,
    VllmError,
    aggregated_workers,
    check_cpu_offload_fits,
    check_docker,
    cuda_cache,
    detect_gpus,
    disaggregated_workers,
    gpu_memory,
    hf_cache,
    link_speeds,
    needed_gpus,
    network_interface,
    placed_workers,
)

OK = CommandResult(0, "", "")

#: ``amd-smi static --asic --vram --json`` as amd-smi 26 prints it, for two GPUs.
AMD_SMI_STATIC = """{"gpu_data": [
  {"gpu": 0, "asic": {"market_name": "AMD Radeon AI PRO R9700"}, "vram": {"size": {"value": 32624, "unit": "MB"}}},
  {"gpu": 1, "asic": {"market_name": "AMD Radeon AI PRO R9700"}, "vram": {"size": {"value": 32624, "unit": "MB"}}}
]}"""
NO_NVIDIA_DRIVER = CommandResult(9, "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.", "")


class FakeHost:
    """A host that records the commands run on it and answers from *replies*, by first word match."""

    def __init__(self, local=True, tools=("nvidia-smi",), replies=None):
        self.local = local
        self.hostname = "localhost" if local else "gpu-node"
        self.address = self.hostname
        self.home = "/home/alice"
        self.tools = tools
        self.replies = replies or {}
        self.commands: list[list[str]] = []
        self.written: dict[str, str] = {}
        self.free: dict[str, int] = {}

    def __str__(self):
        return self.address

    def _reply(self, command):
        self.commands.append(command)
        line = " ".join(command)
        return next((reply for prefix, reply in self.replies.items() if line.startswith(prefix)), OK)

    def run(self, command, timeout=60, stdin_data=None):
        return self._reply(command)

    def shell(self, script, *args, timeout=60, stdin_data=None):
        return self._reply(list(args))

    def which(self, tool):
        return f"/usr/bin/{tool}" if tool in self.tools else None

    def getenv(self, name):
        return None

    def free_bytes(self, path):
        return self.free.get(path)

    def write_file(self, path, text):
        self.written[path] = text
        return OK

    def docker_runs(self):
        return [command for command in self.commands if command[:2] == ["docker", "run"]]


class TestWorkers:
    def test_aggregated_takes_the_first_gpus(self):
        (worker,) = aggregated_workers(8080, 4, hostname="gpu-node")
        assert (worker.role, worker.gpus, worker.url) == ("server", (0, 1, 2, 3), "http://gpu-node:8080")

    def test_disaggregated_gives_each_worker_its_gpus_and_ports(self):
        workers = disaggregated_workers(Pool(workers=2, tensor_parallel=1), Pool(tensor_parallel=2))
        assert [(w.role, w.port, w.gpus, w.side_channel_port) for w in workers] == [
            ("prefill", 8100, (0,), 5600),
            ("prefill", 8101, (1,), 5601),
            ("decode", 8200, (2, 3), 5602),
        ]
        assert needed_gpus(workers) == [0, 1, 2, 3]
        assert workers[0].router_url == "http://localhost:8100"


class TestContainerEnv:
    @pytest.mark.parametrize(
        ("vendor", "name", "env"),
        [
            (server.AMD, "AMD Radeon AI PRO R9700", {"HSA_ENABLE_IPC_MODE_LEGACY": "0"}),
            (server.AMD, "AMD Instinct MI300X", {}),
            (server.NVIDIA, "NVIDIA H100 80GB HBM3", {}),
        ],
    )
    def test_only_radeon_needs_legacy_ipc_off(self, vendor, name, env):
        gpus = server.HostGpus(vendor, (server.Gpu(0, name, 1 << 30),))
        assert gpus.container_env == env


class TestPrerequisites:
    def test_no_driver(self):
        with pytest.raises(VllmError, match="No GPU driver found on this host"):
            gpu_memory(FakeHost(tools=()))

    def test_amd_gpus_from_amd_smi(self):
        host = FakeHost(tools=("amd-smi",), replies={"amd-smi": CommandResult(0, AMD_SMI_STATIC, "")})
        found = detect_gpus(host)
        assert found.vendor is AMD and found.name == "AMD Radeon AI PRO R9700"
        assert found.memory == {0: 32624 * 1024**2, 1: 32624 * 1024**2}

    def test_older_amd_smi_prints_a_bare_list_after_a_warning(self):
        entries = AMD_SMI_STATIC.removeprefix('{"gpu_data": ').removesuffix("}")
        host = FakeHost(tools=("amd-smi",), replies={"amd-smi": CommandResult(0, "WARNING: x\n" + entries, "")})
        assert detect_gpus(host).memory == {0: 32624 * 1024**2, 1: 32624 * 1024**2}

    def test_nvidia_smi_without_nvidia_gpus_falls_back_to_amd(self):
        host = FakeHost(
            tools=("nvidia-smi", "amd-smi"),
            replies={"nvidia-smi": NO_NVIDIA_DRIVER, "amd-smi": CommandResult(0, AMD_SMI_STATIC, "")},
        )
        assert detect_gpus(host).vendor is AMD

    def test_nvidia_is_used_when_it_lists_gpus(self):
        host = FakeHost(
            tools=("nvidia-smi", "amd-smi"),
            replies={
                "nvidia-smi": CommandResult(0, "0, NVIDIA RTX PRO 2000, 16384", ""),
                "amd-smi": CommandResult(0, AMD_SMI_STATIC, ""),
            },
        )
        assert detect_gpus(host).vendor is NVIDIA

    def test_neither_vendor_listing_gpus_says_what_to_check_for_both(self):
        host = FakeHost(
            tools=("nvidia-smi", "amd-smi"),
            replies={"nvidia-smi": NO_NVIDIA_DRIVER, "amd-smi": CommandResult(0, '{"gpu_data": []}', "")},
        )
        with pytest.raises(
            VllmError, match="NVIDIA driver.*amd-smi works but lists no GPUs.*NVIDIA Container.*/dev/kfd"
        ):
            detect_gpus(host)

    def test_nvidia_smi_failing_says_what_to_check(self):
        host = FakeHost(replies={"nvidia-smi": CommandResult(9, "", "NVML: Driver Not Loaded")})
        with pytest.raises(VllmError, match="Driver Not Loaded.*NVIDIA Container Toolkit"):
            gpu_memory(host)

    def test_memory_by_index(self):
        host = FakeHost(
            replies={"nvidia-smi": CommandResult(0, "0, NVIDIA RTX PRO 2000, 16384\n1, NVIDIA RTX PRO 2000, 16384", "")}
        )
        assert gpu_memory(host) == {0: 16 * 1024**3, 1: 16 * 1024**3}

    def test_docker_without_the_group(self):
        host = FakeHost(local=False, replies={"docker info": CommandResult(1, "", "permission denied")})
        with pytest.raises(VllmError, match="on gpu-node .permission denied.*docker group"):
            check_docker(host)

    @pytest.mark.parametrize("available_kib, fits", [(200 * 2**20, True), (100 * 2**20, False)])
    def test_cpu_offload_must_leave_host_memory_free(self, available_kib, fits):
        host = FakeHost(local=False, replies={"awk": CommandResult(0, f"{available_kib}\n", "")})
        if fits:
            check_cpu_offload_fits(host, 128 * 2**30, "CPU offload")
            return
        with pytest.raises(VllmError, match="CPU offload needs 128 GiB of host memory on gpu-node, but only 100 GiB"):
            check_cpu_offload_fits(host, 128 * 2**30, "CPU offload")

    def test_host_memory_unknown_is_not_checked(self):
        check_cpu_offload_fits(FakeHost(replies={"awk": CommandResult(1, "", "no /proc")}), 2**50, "CPU offload")

    def test_cpu_offload_must_leave_shared_memory_free(self):
        host = FakeHost(local=False)
        host.free["/dev/shm"] = 136 * 2**30
        check_cpu_offload_fits(host, 128 * 2**30, "CPU offload")
        host.free["/dev/shm"] -= 2**30
        with pytest.raises(VllmError, match="needs 128 GiB in /dev/shm on gpu-node, .* only 135 GiB .* 8 GiB is kept"):
            check_cpu_offload_fits(host, 128 * 2**30, "CPU offload")

    def test_shared_memory_unknown_is_not_checked(self):
        host = FakeHost(replies={"awk": CommandResult(0, f"{2**31}\n", "")})
        check_cpu_offload_fits(host, 2**40, "CPU offload")

    def test_link_speeds_leave_out_unknown_ones(self):
        lines = "/sys/class/net/eno1/speed:25000\n/sys/class/net/enp1s0/speed:-1\n/sys/class/net/br0/speed:0\n"
        host = FakeHost(replies={"grep": CommandResult(0, lines, "")})
        assert link_speeds(host, ["eno1", "enp1s0", "br0"]) == {"eno1": 25000}
        assert link_speeds(host, []) == {}

    def test_hf_cache(self):
        assert hf_cache(FakeHost(), "/data/hf") == "/data/hf"
        assert hf_cache(FakeHost(local=False)) == "/home/alice/.cache/huggingface"

    def test_cuda_cache(self):
        assert cuda_cache(FakeHost(local=False)) == "/home/alice/.cache/vllm-cuda"


def _deployment(host, workers, log_dir, **kwargs):
    return VllmDeployment(host, "acme/model", workers, f"http://{host.hostname}:8080", log_dir=log_dir, **kwargs)


class TestDeployment:
    @pytest.fixture(autouse=True)
    def serving(self):
        with patch.object(server, "serves", return_value=True) as serves:
            yield serves

    def test_aggregated_runs_one_server(self, tmp_path):
        host = FakeHost()
        deployment = _deployment(host, aggregated_workers(8080, 2), log_dir=tmp_path, args={"max_model_len": 65536})
        deployment.start()
        (run,) = host.docker_runs()
        assert run[run.index("--gpus") + 1] == '"device=0,1"'
        assert run[-1] == "vllm serve acme/model --port 8080 --tensor-parallel-size 2 --max-model-len 65536"
        assert run[run.index("--entrypoint") + 1] == "/bin/bash"
        assert run[-3:-1] == ["openmosaic/mosaic-vllm:latest", "-c"]
        assert deployment.worker_containers == deployment.containers

    def test_amd_gets_the_rocm_devices_and_image(self, tmp_path):
        host = FakeHost()
        _deployment(host, aggregated_workers(8080, 2), log_dir=tmp_path, vendor=AMD).start()
        (run,) = host.docker_runs()
        assert "--gpus" not in run
        assert run[run.index("--device") + 1] == "/dev/kfd" and "HIP_VISIBLE_DEVICES=0,1" in run
        assert run[run.index("--pid") + 1] == "host"
        assert server.VLLM_IMAGES[AMD] in run

    def test_an_image_given_replaces_the_vendors(self, tmp_path):
        host = FakeHost()
        _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path, vendor=AMD, image="rocm/vllm:rdna").start()
        (run,) = host.docker_runs()
        assert "rocm/vllm:rdna" in run and server.VLLM_IMAGES[AMD] not in run

    @pytest.mark.parametrize(
        ("workers", "kv_transfer", "image"),
        [
            (disaggregated_workers(Pool(), Pool()), "nixl-push", "vllm/vllm-openai:v0.34.0"),
            (disaggregated_workers(Pool(), Pool()), "nixl", server.VLLM_IMAGE),
            (aggregated_workers(8080, 1), "nixl-push", server.VLLM_IMAGE),
        ],
    )
    def test_a_push_on_nvidia_takes_an_image_that_has_it(self, tmp_path, workers, kv_transfer, image):
        assert _deployment(FakeHost(), workers, log_dir=tmp_path, kv_transfer=kv_transfer).image == image

    @pytest.mark.parametrize("tier", [{"store": MooncakeStore()}, {"cpu_offload": 2**30}])
    @pytest.mark.parametrize("workers", [aggregated_workers(8080, 1), disaggregated_workers(Pool(), Pool())])
    def test_a_store_or_cpu_offload_on_nvidia_takes_an_image_that_has_it(self, tmp_path, workers, tier):
        deployment = _deployment(FakeHost(), workers, log_dir=tmp_path, kv_transfer="nixl", **tier)
        assert deployment.image == server.PUSH_VLLM_IMAGES[server.NVIDIA]
        assert server.default_image(AMD, offload=True) == server.ROCM_VLLM_IMAGE

    def test_prefill_pushes_by_default(self, tmp_path):
        deployment = _deployment(FakeHost(), disaggregated_workers(Pool(), Pool()), log_dir=tmp_path)
        assert deployment.kv_transfer == "nixl-push"
        assert deployment.image == server.PUSH_VLLM_IMAGES[NVIDIA]

    def test_an_image_given_is_kept_for_a_push(self, tmp_path):
        workers = disaggregated_workers(Pool(), Pool())
        deployment = _deployment(FakeHost(), workers, log_dir=tmp_path, kv_transfer="nixl-push", image="mine:1")
        assert deployment.image == "mine:1"
        assert server.default_image(AMD, "nixl-push") == server.ROCM_VLLM_IMAGE

    @pytest.mark.parametrize("vendor", [NVIDIA, AMD])
    @pytest.mark.parametrize("image", [None, "mine:1"])
    def test_a_push_runs_its_images_with_the_push_patches(self, tmp_path, vendor, image):
        host = FakeHost()
        workers = disaggregated_workers(Pool(), Pool())
        deployment = _deployment(host, workers, log_dir=tmp_path, kv_transfer="nixl-push", vendor=vendor, image=image)
        base = deployment.image
        with (
            patch.object(server, "push_heartbeat_image", return_value="patched:1") as build,
            patch.object(server, "push_router_image", return_value="router-patched:1") as build_router,
        ):
            deployment.start()
        build.assert_called_once_with(host, base)
        build_router.assert_called_once_with(host, server.ROUTER_IMAGE)
        prefill, decode, router = host.docker_runs()
        assert "patched:1" in prefill and "patched:1" in decode
        assert "router-patched:1" in router

    def test_a_push_runs_a_router_image_given_as_it_is(self, tmp_path):
        host = FakeHost()
        workers = disaggregated_workers(Pool(), Pool())
        deployment = _deployment(host, workers, log_dir=tmp_path, kv_transfer="nixl-push", router_image="my-router:1")
        with (
            patch.object(server, "push_heartbeat_image", return_value="patched:1"),
            patch.object(server, "push_router_image") as build_router,
        ):
            deployment.start()
        build_router.assert_not_called()
        *_, router = host.docker_runs()
        assert "my-router:1" in router

    @pytest.mark.parametrize(
        ("workers", "kv_transfer"),
        [(disaggregated_workers(Pool(), Pool()), "nixl"), (aggregated_workers(8080, 1), "nixl-push")],
    )
    def test_only_a_push_is_patched(self, tmp_path, workers, kv_transfer):
        with (
            patch.object(server, "push_heartbeat_image") as build,
            patch.object(server, "push_router_image") as build_router,
        ):
            _deployment(FakeHost(), workers, log_dir=tmp_path, kv_transfer=kv_transfer).start()
        build.assert_not_called()
        build_router.assert_not_called()

    def test_a_failed_patch_build_stops_the_start(self, tmp_path):
        host = FakeHost()
        deployment = _deployment(host, disaggregated_workers(Pool(), Pool()), log_dir=tmp_path, kv_transfer="nixl-push")
        error = server.PushPatchError("no patch for vLLM 0.19.0")
        with patch.object(server, "push_heartbeat_image", side_effect=error), pytest.raises(VllmError, match="0.19.0"):
            deployment.start()
        assert host.docker_runs() == []

    def test_a_failed_router_patch_build_stops_the_start(self, tmp_path):
        host = FakeHost()
        deployment = _deployment(host, disaggregated_workers(Pool(), Pool()), log_dir=tmp_path, kv_transfer="nixl-push")
        error = server.PushPatchError("no patch for vllm-router v0.1.9")
        with (
            patch.object(server, "push_heartbeat_image", return_value="patched:1"),
            patch.object(server, "push_router_image", side_effect=error),
            pytest.raises(VllmError, match="v0.1.9"),
        ):
            deployment.start()
        assert host.docker_runs() == []

    def test_nvidia_mounts_the_hosts_cuda_cache_made_first(self, tmp_path):
        host = FakeHost(local=False)
        _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path).start()
        (run,) = host.docker_runs()
        assert f"/home/alice/.cache/vllm-cuda:{server.CONTAINER_CUDA_CACHE}" in run
        assert f"CUDA_CACHE_MAXSIZE={server.CUDA_CACHE_MAX_BYTES}" in run
        mkdir = host.commands.index(["mkdir", "-p", "/home/alice/.cache/vllm-cuda"])
        assert mkdir < host.commands.index(run)

    def test_amd_has_no_cuda_cache(self, tmp_path):
        host = FakeHost()
        _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path, vendor=AMD).start()
        (run,) = host.docker_runs()
        assert not any(server.CONTAINER_CUDA_CACHE in part or "CUDA_CACHE" in part for part in run)

    def test_env_given_overrides_the_cuda_cache_size(self, tmp_path):
        host = FakeHost()
        env = {"CUDA_CACHE_MAXSIZE": 1024}
        _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path, env=env, cuda_cache_dir="/data/cuda").start()
        (run,) = host.docker_runs()
        assert f"/data/cuda:{server.CONTAINER_CUDA_CACHE}" in run
        assert run.index("CUDA_CACHE_MAXSIZE=1024") > run.index(f"CUDA_CACHE_MAXSIZE={server.CUDA_CACHE_MAX_BYTES}")

    def test_env_given_is_set_in_the_container(self, tmp_path):
        host = FakeHost()
        env = {"HSA_ENABLE_IPC_MODE_LEGACY": 0}
        _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path, vendor=AMD, env=env).start()
        (run,) = host.docker_runs()
        assert run[run.index("HSA_ENABLE_IPC_MODE_LEGACY=0") - 1] == "--env"

    def test_disaggregated_starts_the_router_after_the_workers(self, tmp_path):
        host = FakeHost(local=False)
        workers = disaggregated_workers(Pool(), Pool())
        deployment = _deployment(host, workers, log_dir=tmp_path, kv_transfer="nixl", name="agentx")
        deployment.start()
        prefill, decode, router = host.docker_runs()
        assert "--kv-transfer-config" in prefill[-1] and "VLLM_NIXL_SIDE_CHANNEL_PORT=5601" in decode
        command = router[router.index(server.ROUTER_IMAGE) + 1 :]
        assert command[:2] == ["vllm-router", "--vllm-pd-disaggregation"]
        assert command[2:6] == ["--prefill", "http://localhost:8100", "--decode", "http://localhost:8200"]
        assert command[command.index("--port") + 1] == "8080"
        assert command[command.index("--policy") + 1] == "round_robin"
        assert "--disable-retries" in command and "--disable-circuit-breaker" in command
        assert router[router.index("--ulimit") + 1] == f"nofile={server.ROUTER_OPEN_FILES}:{server.ROUTER_OPEN_FILES}"
        assert len(deployment.worker_containers) == 2 and deployment.containers[-1].startswith("agentx-router-")

    def test_a_store_starts_its_master_first_and_only_prefill_uses_it(self, tmp_path):
        host = FakeHost()
        workers = disaggregated_workers(Pool(), Pool())
        with patch.object(server, "master_capacity", side_effect=[None, 0, 0]):
            store = MooncakeStore("32GB", "rdma", "mlx5_0")
            _deployment(host, workers, log_dir=tmp_path, kv_transfer="nixl", store=store).start()
        master, prefill, decode, _ = host.docker_runs()
        assert master[master.index("--entrypoint") + 1] == "mooncake_master" and "--metrics_port=9003" in master
        assert "PYTHONHASHSEED=0" in prefill and "MOONCAKE_CONFIG_PATH=/tmp/mooncake.json" in prefill
        assert '"global_segment_size": "32GB"' in prefill[-1] and '"device_name": "mlx5_0"' in prefill[-1]
        assert prefill[-1].index("NixlConnector") < prefill[-1].index("MooncakeStoreConnector")
        assert "MooncakeStoreConnector" not in decode[-1] and "NixlConnector" in decode[-1]
        assert "/dev/infiniband" in prefill and "memlock=-1" in prefill and "/dev/infiniband" not in decode

    def test_an_aggregated_server_uses_the_store_alone(self, tmp_path):
        host = FakeHost()
        with patch.object(server, "master_capacity", side_effect=[None, 0, 0]):
            _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path, store=MooncakeStore()).start()
        worker = host.docker_runs()[1]
        assert "MooncakeStoreConnector" in worker[-1] and "MultiConnector" not in worker[-1]
        assert "/dev/infiniband" not in worker

    @staticmethod
    def _transfer_config(run):
        argv = shlex.split(run[-1])
        return json.loads(argv[argv.index("--kv-transfer-config") + 1]) if "--kv-transfer-config" in argv else None

    def test_cpu_offload_nests_beside_nixl_on_prefill_alone(self, tmp_path):
        host = FakeHost()
        workers = disaggregated_workers(Pool(), Pool())
        _deployment(host, workers, log_dir=tmp_path, kv_transfer="nixl", cpu_offload=64 * 2**30).start()
        prefill, decode, _ = host.docker_runs()
        nixl = {
            "kv_connector": "NixlConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"kv_lease_duration": server.PULL_KV_LEASE_S},
        }
        offload = {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"cpu_bytes_to_use": 64 * 2**30},
        }
        assert self._transfer_config(prefill) == {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"connectors": [nixl, offload]},
        }
        assert self._transfer_config(decode) == nixl

    def test_an_aggregated_server_uses_cpu_offload_alone(self, tmp_path):
        host = FakeHost()
        _deployment(host, aggregated_workers(8080, 2), log_dir=tmp_path, cpu_offload=2**30).start()
        (worker,) = host.docker_runs()
        assert self._transfer_config(worker) == {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"cpu_bytes_to_use": 2**30},
        }

    def test_a_store_and_cpu_offload_are_not_both_used(self, tmp_path):
        deployment = _deployment(
            FakeHost(), aggregated_workers(8080, 1), log_dir=tmp_path, store=MooncakeStore(), cpu_offload=2**30
        )
        with pytest.raises(VllmError, match="a Mooncake store or CPU offload, not both"):
            deployment.start()

    def test_a_store_already_running_is_not_replaced(self, tmp_path):
        with (
            patch.object(server, "master_capacity", return_value=0),
            pytest.raises(VllmError, match="a Mooncake master already answers"),
        ):
            _deployment(FakeHost(), aggregated_workers(8080, 1), log_dir=tmp_path, store=MooncakeStore()).start()

    def test_hf_token_goes_on_stdin(self, tmp_path):
        host = FakeHost()
        with patch.object(host, "shell", wraps=host.shell) as shell:
            _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path, hf_token="hf_secret").start()
        assert shell.call_args.kwargs["stdin_data"] == "hf_secret\n"
        assert not any("hf_secret" in part for command in host.commands for part in command)

    def test_a_container_still_dying_is_removed_after_the_others(self, tmp_path, caplog):
        host = FakeHost()
        deployment = _deployment(host, aggregated_workers(8080, 2), log_dir=tmp_path)
        deployment.containers[:] = ["a", "b", "c"]
        with patch.object(server, "force_remove_container", side_effect=[False, True, True, True]) as remove:
            deployment.stop()
        assert [call.args[0] for call in remove.call_args_list] == ["a", "b", "c", "a"]
        assert not caplog.records and not deployment.containers

    def test_a_container_that_stays_is_named(self, tmp_path, caplog):
        host = FakeHost(local=False)
        deployment = _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path)
        deployment.containers[:] = ["a", "b"]
        with patch.object(server, "force_remove_container", side_effect=[False, True, False]):
            deployment.stop()
        assert "Could not remove a on gpu-node; remove it with docker rm --force" in caplog.text

    def test_a_failed_docker_run_is_still_removed(self, tmp_path):
        failed = CommandResult(125, "", "Unable to find image 'x'\ndocker: nvidia-container-cli: initialization error")
        host = FakeHost(replies={"docker run": failed})
        with (
            patch.object(server, "force_remove_container") as remove,
            pytest.raises(VllmError, match="nvidia-container-cli.*\n.*NVIDIA Container Toolkit"),
        ):
            with _deployment(host, aggregated_workers(8080, 1), tmp_path):
                pass
        assert remove.call_args.args[0].startswith("vllm-") and remove.call_args.kwargs["host"] is host

    @pytest.mark.parametrize("kv_transfer, connector", [("nixl", "NixlConnector"), ("nixl-push", "NixlPushConnector")])
    def test_prefill_and_decode_agree_on_who_moves_the_kv_cache(self, tmp_path, kv_transfer, connector):
        host = FakeHost()
        with patch.object(server, "master_capacity", side_effect=[None, 0, 0]):
            _deployment(
                host,
                disaggregated_workers(Pool(), Pool()),
                log_dir=tmp_path,
                store=MooncakeStore(),
                kv_transfer=kv_transfer,
            ).start()
        _, prefill, decode, _ = host.docker_runs()
        assert f'"{connector}"' in prefill[-1] and f'"{connector}"' in decode[-1]

    @pytest.mark.parametrize("kv_transfer, lease", [("nixl", server.PULL_KV_LEASE_S), ("nixl-push", None)])
    def test_a_pull_holds_the_kv_cache_longer_than_vllms_lease(self, tmp_path, kv_transfer, lease):
        host = FakeHost()
        _deployment(host, disaggregated_workers(Pool(), Pool()), log_dir=tmp_path, kv_transfer=kv_transfer).start()
        for run in host.docker_runs()[:2]:
            argv = shlex.split(run[-1])
            config = json.loads(argv[argv.index("--kv-transfer-config") + 1])
            assert config.get("kv_connector_extra_config", {}).get("kv_lease_duration") == lease

    def test_an_unknown_kv_transfer(self, tmp_path):
        workers = disaggregated_workers(Pool(), Pool())
        with pytest.raises(VllmError, match="'lmcache' is not one of nixl"):
            _deployment(FakeHost(), workers, log_dir=tmp_path, kv_transfer="lmcache").start()

    def test_a_server_that_exits_fails_with_its_log(self, tmp_path, serving):
        serving.return_value = False
        host = FakeHost(
            replies={"docker inspect": CommandResult(0, "false", ""), "docker logs": CommandResult(0, "CUDA OOM", "")}
        )
        with pytest.raises(VllmError, match=r"exited; its log is .*\.log:\nCUDA OOM"):
            _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path, startup_timeout=0.1).start()

    def test_a_kv_cache_too_small_for_one_request_says_what_to_change(self, tmp_path, serving):
        log = (
            "Model loading took 8.81 GiB memory\nValueError: To serve at least one request with the models's max "
            "seq len (65536), (4.5 GiB KV cache is needed, which is larger than the available KV cache memory "
            "(4.46 GiB). Based on the available memory, the estimated maximum model length is 64976."
        )
        serving.return_value = False
        host = FakeHost(
            replies={
                "docker inspect": CommandResult(0, "false", ""),
                "docker logs": CommandResult(0, log, ""),
                "nvidia-smi": CommandResult(0, "0, NVIDIA RTX PRO 2000, 16311", ""),
            }
        )
        with pytest.raises(VllmError, match=r"exited; its log is .*\.log\.\nvLLM had 4\.46 GiB") as raised:
            _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path, startup_timeout=0.1).start()
        assert "max_model_len: 64976" in str(raised.value)


@pytest.mark.parametrize(
    ("ports", "fastest"),
    [
        ("", {}),
        ("mlx5_0:1 1: DOWN 400 Gb/sec (4X NDR)", {}),
        (
            "mlx5_1:1 4: ACTIVE 400 Gb/sec (4X NDR)\nmlx5_0:1 1: DOWN 400 Gb/sec (4X NDR)\n"
            "mlx5_0:2 4: ACTIVE 400 Gb/sec (4X NDR)\nmlx5_2:1 4: ACTIVE 25 Gb/sec (1X EDR)\n"
            "mlx5_3:1 1: DOWN 800 Gb/sec (4X XDR)",
            {"mlx5_0": "mlx5_0:2", "mlx5_1": "mlx5_1:1"},
        ),
    ],
)
def test_rdma_devices_are_the_fastest_with_a_link_on_their_port_with_one(ports, fastest):
    host = Host()
    with patch.object(host, "shell", return_value=CommandResult(0, ports, "")):
        assert rdma_ports(host) == fastest
        assert rdma_devices(host) == list(fastest)


#: nvidia-smi topo -m on an 8-GPU machine, cut to 4 GPUs: two 100G NICs beside each pair, a
#: 25G NIC within the first NUMA node, the header underlined as nvidia-smi prints it
TOPO = (
    "\x1b[4m\tGPU0\tGPU1\tGPU2\tGPU3\tNIC0\tNIC1\tNIC2\tNIC3\tNIC4\tCPU Affinity\tNUMA Affinity\x1b[0m\n"
    "GPU0\t X \tPIX\tSYS\tSYS\tPXB\tPXB\tNODE\tSYS\tSYS\t0-15\t0\n"
    "GPU1\tPIX\t X \tSYS\tSYS\tPXB\tPXB\tNODE\tSYS\tSYS\t0-15\t0\n"
    "GPU2\tSYS\tSYS\t X \tPIX\tSYS\tSYS\tSYS\tPXB\tPXB\t16-31\t1\n"
    "GPU3\tSYS\tSYS\tPIX\t X \tSYS\tSYS\tSYS\tPXB\tPXB\t16-31\t1\n"
    "NIC0\tPXB\tPXB\tSYS\tSYS\t X \tPIX\tNODE\tSYS\tSYS\n"
    "\nLegend:\n\n  X    = Self\n  PIX  = Connection traversing at most a single PCIe bridge\n\n"
    "NIC Legend:\n\n  NIC0: mlx5_0\n  NIC1: mlx5_1\n  NIC2: mlx5_4\n  NIC3: mlx5_6\n  NIC4: mlx5_7\n"
)
#: The fastest devices with a link up, on their port: mlx5_7's second
FAST = {"mlx5_0": "mlx5_0:1", "mlx5_1": "mlx5_1:1", "mlx5_6": "mlx5_6:1", "mlx5_7": "mlx5_7:2"}
NO_MLX5_1 = {device: port for device, port in FAST.items() if device != "mlx5_1"}
FIRST_PAIR = {device: FAST[device] for device in ("mlx5_0", "mlx5_1")}


@pytest.mark.parametrize(
    ("fastest", "topo", "nics"),
    [
        # Each GPU the nearest of the fastest devices, the pair beside two GPUs shared one each
        (FAST, CommandResult(0, TOPO, ""), ("mlx5_0:1", "mlx5_1:1", "mlx5_6:1", "mlx5_7:2")),
        # One device up beside the pair: both GPUs take it
        (NO_MLX5_1, CommandResult(0, TOPO, ""), ("mlx5_0:1", "mlx5_0:1", "mlx5_6:1", "mlx5_7:2")),
        # The other NUMA node's GPUs take the devices across, when none is up on theirs
        (FIRST_PAIR, CommandResult(0, TOPO, ""), ("mlx5_0:1", "mlx5_1:1", "mlx5_0:1", "mlx5_1:1")),
        ({}, CommandResult(0, TOPO, ""), ()),
        # No nvidia-smi, or it fails
        (FAST, CommandResult(127, "", "nvidia-smi: not found"), ()),
        (FAST, CommandResult(0, "", ""), ()),
    ],
)
def test_gpu_nics_are_the_nearest_fastest_devices_spread_over_the_gpus(fastest, topo, nics):
    host = FakeHost(local=False, replies={"nvidia-smi topo": topo})
    with patch.object(server, "rdma_ports", return_value=fastest):
        assert server.gpu_nics(host) == nics


IP_ADDR = CommandResult(
    0,
    "1: lo    inet 127.0.0.1/8 scope host lo\n"
    "2: enp13s0f0np0    inet 192.168.0.180/16 brd 192.168.255.255 scope global enp13s0f0np0\n"
    "3: tailscale0    inet 100.74.87.91/32 scope global tailscale0\n",
    "",
)


def _node_host(name, rdma=None, address=None):
    """
    A node whose interfaces are IP_ADDR's, and one on the rail network at *address* if given, with
    the RDMA device and port *rdma* under each.
    """
    rail = f"4: enp241s0f0np0    inet {address}/24 scope global enp241s0f0np0\n" if address else ""
    addresses = CommandResult(0, IP_ADDR.stdout + rail, "")
    replies = {"ip -o -4 addr": addresses} | ({"enp": CommandResult(0, f"{rdma}\n", "")} if rdma else {})
    host = FakeHost(local=False, replies=replies)
    host.hostname = host.address = name
    return host


NODES = [Node("host2", "192.168.0.180", 8), Node("host1", "192.168.0.146", 8)]


class TestNodes:
    @pytest.fixture(autouse=True)
    def serving(self):
        with patch.object(server, "serves", return_value=True):
            yield

    def test_workers_fill_their_roles_nodes_in_order(self):
        workers = placed_workers({"prefill": (Pool(3, 2), NODES[:1]), "decode": (Pool(2, 4), NODES[1:])})
        assert [(w.role, w.hostname, w.gpus, w.port) for w in workers] == [
            ("prefill", "host2", (0, 1), 8100),
            ("prefill", "host2", (2, 3), 8101),
            ("prefill", "host2", (4, 5), 8102),
            ("decode", "host1", (0, 1, 2, 3), 8200),
            ("decode", "host1", (4, 5, 6, 7), 8201),
        ]
        assert [w.side_channel_port for w in workers] == [5600, 5601, 5602, 5603, 5604]
        assert workers[0].router_url == "http://192.168.0.180:8100" and workers[0].url == "http://host2:8100"

    def test_a_roles_workers_are_spread_over_its_nodes_in_turn(self):
        workers = placed_workers({"prefill": (Pool(2, 4), NODES), "decode": (Pool(2, 4), NODES)})
        assert [(w.role, w.hostname, w.gpus) for w in workers] == [
            ("prefill", "host2", (0, 1, 2, 3)),
            ("prefill", "host1", (0, 1, 2, 3)),
            ("decode", "host2", (4, 5, 6, 7)),
            ("decode", "host1", (4, 5, 6, 7)),
        ]

    def test_roles_sharing_a_node_share_its_gpus(self):
        workers = placed_workers({"prefill": (Pool(1, 4), NODES), "decode": (Pool(2, 4), NODES)})
        assert [(w.hostname, w.gpus) for w in workers] == [
            ("host2", (0, 1, 2, 3)),
            ("host2", (4, 5, 6, 7)),
            ("host1", (0, 1, 2, 3)),
        ]

    def test_workers_that_do_not_fit_their_nodes(self):
        with pytest.raises(VllmError, match="3 decode workers at TP=4 do not fit the GPUs left on host1"):
            placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(3, 4), NODES[1:])})

    def test_a_worker_on_the_routers_host_alone_is_reached_there(self):
        (worker,) = aggregated_workers(8080, 1)
        assert worker.router_url == "http://localhost:8080"

    def test_the_interface_with_an_address(self):
        host = _node_host("host2")
        assert network_interface(host, "192.168.0.180") == "enp13s0f0np0"
        assert network_interface(host, "192.168.0.1") is None

    def test_each_worker_runs_on_its_node_and_the_router_reaches_them_at_their_addresses(self, tmp_path):
        target, host2, host1 = _node_host("host4"), _node_host("host2"), _node_host("host1")
        workers = placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(1, 4), NODES[1:])})
        deployment = _deployment(target, workers, log_dir=tmp_path, hosts=[host2, host1], kv_transfer="nixl")
        deployment.start()
        (prefill,), (decode,), (router,) = host2.docker_runs(), host1.docker_runs(), target.docker_runs()
        assert "VLLM_NIXL_SIDE_CHANNEL_HOST=192.168.0.180" in prefill and "VLLM_HOST_IP=192.168.0.180" in prefill
        assert "UCX_NET_DEVICES=enp13s0f0np0" in prefill and "VLLM_NIXL_SIDE_CHANNEL_HOST=192.168.0.146" in decode
        command = router[router.index(server.ROUTER_IMAGE) + 1 :]
        assert command[2:6] == ["--prefill", "http://192.168.0.180:8100", "--decode", "http://192.168.0.146:8200"]
        assert ["mkdir", "-p", "/home/alice/.cache/vllm-cuda"] in host2.commands
        with patch.object(server, "force_remove_container") as remove:
            deployment.stop()
        assert [call.kwargs["host"] for call in remove.call_args_list] == [host2, host1, target]

    def test_a_push_builds_the_patched_image_on_each_workers_host_and_the_target(self, tmp_path):
        target, host2, host1 = _node_host("host4"), _node_host("host2"), _node_host("host1")
        workers = placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(1, 4), NODES[1:])})
        deployment = _deployment(target, workers, log_dir=tmp_path, hosts=[host2, host1], kv_transfer="nixl-push")
        base = deployment.image
        with (
            patch.object(server, "push_heartbeat_image", return_value="patched:1") as build,
            patch.object(server, "push_router_image", return_value="router-patched:1") as build_router,
        ):
            deployment.start()
        assert [call.args for call in build.call_args_list] == [(target, base), (host2, base), (host1, base)]
        build_router.assert_called_once_with(target, server.ROUTER_IMAGE)
        (prefill,), (decode,) = host2.docker_runs(), host1.docker_runs()
        assert "patched:1" in prefill and "patched:1" in decode

    def test_kv_transfers_take_the_addresss_rdma_device_when_it_has_one(self, tmp_path):
        host2, host1 = _node_host("host2", rdma="mlx5_0:1"), _node_host("host1")
        workers = placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(1, 4), NODES[1:])})
        _deployment(_node_host("host4"), workers, log_dir=tmp_path, hosts=[host2, host1], kv_transfer="nixl").start()
        (prefill,), (decode,) = host2.docker_runs(), host1.docker_runs()
        assert "UCX_NET_DEVICES=mlx5_0:1" in prefill and "/dev/infiniband" in prefill and "IPC_LOCK" in prefill
        # Without an RDMA device the container gets none
        assert "/dev/infiniband" not in decode

    def test_the_rdma_device_of_an_interface_or_the_one_under_it(self):
        host = MagicMock()
        host.run.return_value = IP_ADDR
        host.shell.return_value = CommandResult(0, "mlx5_1:1\n", "")
        assert server.rdma_device(host, "192.168.0.180") == "mlx5_1:1"
        script, interface = host.shell.call_args.args
        assert '/sys/class/net/"$1"/lower_*/device/infiniband/*' in script and interface == "enp13s0f0np0"
        host.shell.return_value = CommandResult(0, "", "")
        assert server.rdma_device(host, "192.168.0.180") is None
        assert server.rdma_device(host, "10.9.9.9") is None

    def test_each_worker_gets_the_rdma_devices_of_its_gpus(self):
        nodes = [Node("host2", "192.168.0.180", 8, nics=tuple(f"mlx5_{i // 2}:1" for i in range(8))), NODES[1]]
        workers = placed_workers({"prefill": (Pool(2, 2), nodes[:1]), "decode": (Pool(1, 8), nodes[1:])})
        assert [w.nics for w in workers] == [("mlx5_0:1",) * 2, ("mlx5_1:1",) * 2, ()]
        workers = placed_workers({"prefill": (Pool(1, 4), nodes[:1]), "decode": (Pool(1, 8), nodes[1:])})
        assert workers[0].nics == ("mlx5_0:1", "mlx5_0:1", "mlx5_1:1", "mlx5_1:1")

    @pytest.mark.parametrize("nics", [("mlx5_0:1",), ("mlx5_0",) * 8], ids=["one for 8 GPUs", "no port"])
    def test_nics_are_a_device_and_port_for_each_gpu(self, nics):
        with pytest.raises(VllmError, match=f"host2 lists {len(nics)} nics for 8 GPUs"):
            Node("host2", "192.168.0.180", 8, nics=nics)

    @pytest.fixture
    def lima_rails(self):
        """
        host2's devices on the store's rail 10.77.7/24, and those with an address on any network (None):
        one network for each rail.
        """
        on = {"10.77.7.7": ["mlx5_1", "mlx5_3"], None: ["mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3", "mlx5_4"]}
        with patch.object(server, "rdma_devices_on", side_effect=lambda host, address=None: on[address]) as found:
            yield found

    @staticmethod
    def _prefill(tmp_path, host2, nics, store=None, store_address=None):
        """The docker run of a prefill worker on host2 at TP=4 with *nics*, beside a decode worker on host1."""
        nodes = [Node("host2", "192.168.0.180", 8, store_address=store_address, nics=nics), NODES[1]]
        workers = placed_workers({"prefill": (Pool(1, 4), nodes[:1]), "decode": (Pool(1, 4), nodes[1:])})
        hosts = [host2, _node_host("host1")]
        with patch.object(server, "master_capacity", side_effect=[None, 0, 0]):
            _deployment(
                _node_host("host1"), workers, log_dir=tmp_path, hosts=hosts, store=store, address="192.168.0.146"
            ).start()
        (prefill,) = host2.docker_runs()
        return prefill

    def test_kv_and_store_traffic_take_the_gpus_rdma_devices_on_their_networks(self, tmp_path, lima_rails):
        host2 = _node_host("host2", rdma="mlx5_0:1", address="10.77.7.7")
        nics = ("mlx5_0:1", "mlx5_1:1", "mlx5_2:1", "mlx5_3:2") * 2
        store = MooncakeStore("32GB", protocol="rdma", device_name="mlx5_0")
        prefill = self._prefill(tmp_path, host2, nics, store, store_address="10.77.7.7")
        assert "UCX_NET_DEVICES=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:2" in prefill
        # Each rank sends its KV cache over its own GPU's device, through the hook installed first
        assert "MOSAIC_GPU_NICS=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:2" in prefill
        assert prefill[-1].startswith(f"{server.GPU_NIC_HOOK_INSTALL} && printf")
        # The store's traffic leaves from the worker's store address, on the first of them on its network
        assert '"device_name": "mlx5_1"' in prefill[-1]
        # The KV cache takes the devices with an address on any network, the store those on its address's
        assert [call.args[1] for call in lima_rails.call_args_list] == [None, "10.77.7.7"]

    def test_gpu_devices_without_an_address_fail_rather_than_share_one(self, tmp_path, lima_rails):
        host2 = _node_host("host2", rdma="mlx5_4:1")
        shared = "host2: GPU devices mlx5_6:1 of the prefill worker have no IPv4 address and no InfiniBand port"
        with pytest.raises(VllmError, match=shared):
            self._prefill(tmp_path, host2, ("mlx5_6:1",) * 8, MooncakeStore("32GB", protocol="rdma"))
        # It fails before anything starts
        assert not host2.docker_runs()

    def test_a_node_whose_address_has_no_rdma_device_keeps_tcp(self, tmp_path, lima_rails):
        prefill = self._prefill(tmp_path, _node_host("host2"), ("mlx5_0:1",) * 8)
        assert "UCX_NET_DEVICES=enp13s0f0np0" in prefill and "/dev/infiniband" not in prefill
        lima_rails.assert_not_called()

    def test_the_rdma_devices_on_an_addresss_network(self):
        host = MagicMock()
        host.run.return_value = CommandResult(0, IP_ADDR.stdout + "4: bond0    inet 172.16.1.14/16 scope global\n", "")
        pairs = CommandResult(0, "mlx5_0 enp13s0f0np0\nmlx5_4 ens13f0np0\nmlx5_4 bond0\n", "")
        infiniband = CommandResult(0, "mlx5_8\n", "")
        host.shell.side_effect = lambda script: infiniband if script == server._INFINIBAND_DEVICES else pairs
        assert server.rdma_devices_on(host, "192.168.0.180") == ["mlx5_0"]
        # Through the bond over its interface
        assert server.rdma_devices_on(host, "172.16.1.14") == ["mlx5_4"]
        assert server.rdma_devices_on(host, "10.9.9.9") == []
        # Without an address: those with an address on any network, and those on InfiniBand
        assert server.rdma_devices_on(host) == ["mlx5_0", "mlx5_4", "mlx5_8"]

    def test_ucx_devices_given_in_env_are_kept(self, tmp_path):
        host2 = _node_host("host2")
        workers = placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(1, 4), NODES[:1])})
        env = {"UCX_NET_DEVICES": "mlx5_0:1"}
        _deployment(_node_host("host4"), workers, log_dir=tmp_path, hosts=[host2], env=env).start()
        prefill, _ = host2.docker_runs()
        assert "UCX_NET_DEVICES=mlx5_0:1" in prefill and not any(
            part.startswith("UCX_NET_DEVICES=enp") for part in prefill
        )

    def test_workers_on_nodes_reach_the_stores_master_at_its_address(self, tmp_path):
        target, host2 = _node_host("host1"), _node_host("host2")
        workers = placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(1, 4), NODES[1:])})
        store = MooncakeStore("32GB")
        with patch.object(server, "master_capacity", side_effect=[None, 0, 0]):
            _deployment(target, workers, log_dir=tmp_path, hosts=[host2], store=store, address="192.168.0.146").start()
        (prefill,) = host2.docker_runs()
        assert '"master_server_address": "192.168.0.146:50051"' in prefill[-1]

    def test_a_store_over_rdma_uses_each_nodes_own_device(self, tmp_path):
        target, host2 = _node_host("host1"), _node_host("host2", rdma="mlx5_4:1")
        workers = placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(1, 4), NODES[1:])})
        store = MooncakeStore("32GB", protocol="rdma", device_name="mlx5_0")
        with patch.object(server, "master_capacity", side_effect=[None, 0, 0]):
            _deployment(target, workers, log_dir=tmp_path, hosts=[host2], store=store, address="192.168.0.146").start()
        (prefill,) = host2.docker_runs()
        assert '"device_name": "mlx5_4"' in prefill[-1] and prefill.count("/dev/infiniband") == 1
        assert '"local_hostname": "192.168.0.180"' in prefill[-1]

    def test_workers_on_nodes_need_the_masters_address(self, tmp_path):
        workers = placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(1, 4), NODES[1:])})
        deployment = _deployment(_node_host("host1"), workers, log_dir=tmp_path, store=MooncakeStore())
        with pytest.raises(VllmError, match="address to reach the Mooncake store's master"):
            deployment.start()

    @pytest.fixture
    def store_server(self):
        """storehost, a store server whose master counts no memory until its client starts, then 100 GB."""
        storehost = _node_host("storehost", rdma="mlx5_2:1", address="10.77.7.100")
        with (
            patch.object(server, "mooncake_version", return_value="0.3.14") as version,
            patch.object(server, "store_server_image", return_value="mooncake-store-0.3.14:built") as image,
            patch.object(server, "master_capacity", side_effect=[None, 0, 100 << 30]) as capacity,
        ):
            yield storehost, version, image, capacity

    def test_a_store_server_holds_the_memory_and_the_workers_none(self, tmp_path, store_server):
        storehost, version, image, _ = store_server
        target, host2 = _node_host("host1"), _node_host("host2", rdma="mlx5_4:1")
        workers = placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(1, 4), NODES[1:])})
        store = MooncakeStore(
            "100GB", "rdma", host="storehost", address="10.77.7.100", master_port=50151, metrics_port=9103
        )
        _deployment(target, workers, log_dir=tmp_path, hosts=[host2, storehost], store=store).start()
        master, client = storehost.docker_runs()
        assert master[-4:-2] == ["mooncake-store-0.3.14:built", "--rpc_port=50151"] and "--metrics_port=9103" in master
        assert client[client.index("--entrypoint") + 1] == "mooncake_client" and "/dev/infiniband" in client
        assert {"--host=10.77.7.100", "--port=50152", "--device_names=mlx5_2", "--global_segment_size=100GB"} <= set(
            client
        )
        assert "--master_server_address=10.77.7.100:50151" in client
        (prefill,) = host2.docker_runs()
        assert '"master_server_address": "10.77.7.100:50151"' in prefill[-1]
        assert '"mode": "standalone-store"' in prefill[-1] and '"global_segment_size": 0' in prefill[-1]
        assert not any("mooncake_master" in run for run in target.docker_runs())
        # The store server's Mooncake is the one in the workers' image, read where a worker runs
        assert version.call_args.args[0] is host2 and image.call_args.args == (storehost, "0.3.14")

    def test_workers_reach_a_store_server_at_their_store_address(self, tmp_path, store_server):
        storehost, *_ = store_server
        host2 = _node_host("host2", rdma="mlx5_7:1", address="10.77.7.7")
        nodes = [Node("host2", "192.168.0.180", 8, store_address="10.77.7.7"), NODES[1]]
        workers = placed_workers({"prefill": (Pool(1, 4), nodes[:1]), "decode": (Pool(1, 4), nodes[1:])})
        store = MooncakeStore("100GB", "rdma", host="storehost", address="10.77.7.100")
        _deployment(_node_host("host1"), workers, log_dir=tmp_path, hosts=[host2, storehost], store=store).start()
        (prefill,) = host2.docker_runs()
        assert '"local_hostname": "10.77.7.7"' in prefill[-1] and '"device_name": "mlx5_7"' in prefill[-1]
        assert "VLLM_HOST_IP=192.168.0.180" in prefill

    def test_a_store_server_whose_client_mounts_nothing_fails(self, tmp_path, store_server):
        storehost, *_, capacity = store_server
        capacity.side_effect = [None, 0, 0]
        workers = placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(1, 4), NODES[1:])})
        store = MooncakeStore(host="storehost", address="10.77.7.100")
        hosts = [_node_host("host2"), storehost]
        deployment = _deployment(_node_host("host1"), workers, log_dir=tmp_path, hosts=hosts, store=store)
        with pytest.raises(VllmError, match="counts no memory from its client; the log of vllm-mooncake-store-"):
            deployment.start()

    def test_workers_on_the_target_alone_cannot_use_a_store_server(self, tmp_path):
        store = MooncakeStore(host="storehost", address="10.77.7.100")
        deployment = _deployment(_node_host("host1"), aggregated_workers(8080, 1), log_dir=tmp_path, store=store)
        with pytest.raises(VllmError, match="need addresses it reaches them at: place them on nodes"):
            deployment.start()

    def test_an_image_docker_cannot_run_names_why(self, tmp_path):
        host2 = _node_host("host2")
        host2.replies["docker run --rm"] = CommandResult(1, "", "Error: pull access denied for vllm/x")
        workers = placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(1, 4), NODES[1:])})
        store = MooncakeStore(host="storehost", address="10.77.7.100")
        deployment = _deployment(
            _node_host("host1"), workers, log_dir=tmp_path, hosts=[host2, _node_host("storehost")], store=store
        )
        with (
            patch.object(server, "master_capacity", return_value=None),
            pytest.raises(VllmError, match="could not read the Mooncake version in .* on host2: Error: pull access"),
        ):
            deployment.start()

    def test_a_store_server_needs_its_address(self, tmp_path):
        workers = placed_workers({"prefill": (Pool(1, 4), NODES[:1]), "decode": (Pool(1, 4), NODES[1:])})
        deployment = _deployment(_node_host("host1"), workers, log_dir=tmp_path, store=MooncakeStore(host="storehost"))
        with pytest.raises(VllmError, match="store's server storehost needs the address workers"):
            deployment.start()
