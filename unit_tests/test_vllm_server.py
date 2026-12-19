# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for starting vLLM in docker on a host."""

import json
import shlex
from unittest.mock import patch

import pytest

from production_test_framework.host import Host
from production_test_framework.ssh import CommandResult
from production_test_framework.vllm import server
from production_test_framework.vllm.mooncake_store import MooncakeStore, rdma_devices
from production_test_framework.vllm.server import (
    AMD,
    NVIDIA,
    Pool,
    VllmDeployment,
    VllmError,
    aggregated_workers,
    check_docker,
    cuda_cache,
    detect_gpus,
    disaggregated_workers,
    gpu_memory,
    hf_cache,
    needed_gpus,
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
        assert workers[0].local_url == "http://localhost:8100"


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

    @pytest.mark.parametrize("workers", [aggregated_workers(8080, 1), disaggregated_workers(Pool(), Pool())])
    def test_a_store_on_nvidia_takes_an_image_that_has_it(self, tmp_path, workers):
        deployment = _deployment(FakeHost(), workers, log_dir=tmp_path, kv_transfer="nixl", store=MooncakeStore())
        assert deployment.image == server.PUSH_VLLM_IMAGES[server.NVIDIA]
        assert server.default_image(AMD, store=True) == server.ROCM_VLLM_IMAGE

    def test_an_image_given_is_kept_for_a_push(self, tmp_path):
        workers = disaggregated_workers(Pool(), Pool())
        deployment = _deployment(FakeHost(), workers, log_dir=tmp_path, kv_transfer="nixl-push", image="mine:1")
        assert deployment.image == "mine:1"
        assert server.default_image(AMD, "nixl-push") == server.ROCM_VLLM_IMAGE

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
        deployment = _deployment(host, workers, log_dir=tmp_path, name="agentx")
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
        with patch.object(server, "master_answers", side_effect=[False, True, True]):
            _deployment(host, workers, log_dir=tmp_path, store=MooncakeStore("32GB", "rdma", "mlx5_0")).start()
        master, prefill, decode, _ = host.docker_runs()
        assert master[master.index("--entrypoint") + 1] == "mooncake_master" and "--metrics_port=9003" in master
        assert "PYTHONHASHSEED=0" in prefill and "MOONCAKE_CONFIG_PATH=/tmp/mooncake.json" in prefill
        assert '"global_segment_size": "32GB"' in prefill[-1] and '"device_name": "mlx5_0"' in prefill[-1]
        assert prefill[-1].index("NixlConnector") < prefill[-1].index("MooncakeStoreConnector")
        assert "MooncakeStoreConnector" not in decode[-1] and "NixlConnector" in decode[-1]
        assert "/dev/infiniband" in prefill and "memlock=-1" in prefill and "/dev/infiniband" not in decode

    def test_an_aggregated_server_uses_the_store_alone(self, tmp_path):
        host = FakeHost()
        with patch.object(server, "master_answers", side_effect=[False, True, True]):
            _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path, store=MooncakeStore()).start()
        worker = host.docker_runs()[1]
        assert "MooncakeStoreConnector" in worker[-1] and "MultiConnector" not in worker[-1]
        assert "/dev/infiniband" not in worker

    def test_a_store_already_running_is_not_replaced(self, tmp_path):
        with (
            patch.object(server, "master_answers", return_value=True),
            pytest.raises(VllmError, match="a Mooncake master already answers"),
        ):
            _deployment(FakeHost(), aggregated_workers(8080, 1), log_dir=tmp_path, store=MooncakeStore()).start()

    def test_hf_token_goes_on_stdin(self, tmp_path):
        host = FakeHost()
        with patch.object(host, "shell", wraps=host.shell) as shell:
            _deployment(host, aggregated_workers(8080, 1), log_dir=tmp_path, hf_token="hf_secret").start()
        assert shell.call_args.kwargs["stdin_data"] == "hf_secret\n"
        assert not any("hf_secret" in part for command in host.commands for part in command)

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
        with patch.object(server, "master_answers", side_effect=[False, True, True]):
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
    ("ports", "devices"),
    [
        ("", []),
        ("mlx5_0 1: DOWN 400 Gb/sec (4X NDR)", []),
        (
            "mlx5_1 4: ACTIVE 400 Gb/sec (4X NDR)\nmlx5_0 4: ACTIVE 400 Gb/sec (4X NDR)\n"
            "mlx5_2 4: ACTIVE 25 Gb/sec (1X EDR)\nmlx5_3 1: DOWN 800 Gb/sec (4X XDR)",
            ["mlx5_0", "mlx5_1"],
        ),
    ],
)
def test_rdma_devices_are_the_fastest_with_a_link(ports, devices):
    host = Host()
    with patch.object(host, "shell", return_value=CommandResult(0, ports, "")):
        assert rdma_devices(host) == devices
