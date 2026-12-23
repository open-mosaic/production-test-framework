# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
vLLM and vllm-router images patched so NIXL push does not hang.

- In vLLM 0.34 and 0.35, decode names a request in its push heartbeats by the router's id, not by
  prefill's, so prefill's lease on the request's KV cache (kv_lease_duration, 30 s) expires while
  the request waits on decode, and the request never gets its KV cache. HEARTBEAT_PATCH_DIR holds
  a patch for each of those versions and a Dockerfile that applies the one for its base image's.
- vllm-router 0.1.17 learns whether a prefill pushes only from a finished prefill, so until then
  it sends that prefill's requests one at a time and the rest to prefill and decode at once. Mixed
  under KV-cache pressure, they deadlock: prefill holds finished requests that decode has no room
  for, while decode holds blocks for requests that prefill has no room to start. ROUTER_PATCH_DIR
  holds a patch, for each router version, that has one request learn the mode while the others
  wait, and a Dockerfile that rebuilds the router binary of its base image's version with it.
  The deployment patches only the default router image; one it is given runs as it is.
"""

from pathlib import Path

from production_test_framework.docker import BUILD_TIMEOUT, ImageBuildError, build_image
from production_test_framework.host import Host

__all__ = [
    "BUILD_TIMEOUT",
    "HEARTBEAT_PATCH_DIR",
    "ROUTER_PATCH_DIR",
    "PushPatchError",
    "push_heartbeat_image",
    "push_router_image",
]

HEARTBEAT_PATCH_DIR = Path(__file__).parent / "push_heartbeat_patches"
ROUTER_PATCH_DIR = Path(__file__).parent / "push_router_patches"

#: A patched image could not be built
PushPatchError = ImageBuildError


def push_heartbeat_image(host: Host, base: str) -> str:
    """
    *base*, a vLLM image, with the NIXL push heartbeat patch for its vLLM version, built on *host*
    unless it is there already. Raises :class:`PushPatchError` when the build fails, as for a vLLM
    version with no patch.
    """
    return build_image(host, base, "vllm-push-heartbeat", HEARTBEAT_PATCH_DIR, "the NIXL push heartbeat patch", {})


def push_router_image(host: Host, base: str) -> str:
    """
    *base*, a vllm-router image, with its binary rebuilt from the router's source at *base*'s tag
    with the NIXL learning-turn patch for that version, built on *host* unless it is there
    already. Raises :class:`PushPatchError` when the build fails, as for a version with no patch.
    """
    ref = base.rsplit(":", 1)[1] if ":" in base.rsplit("/", 1)[-1] else "latest"
    return build_image(host, base, "vllm-router-push", ROUTER_PATCH_DIR, "the NIXL learning-turn patch", {"REF": ref})
