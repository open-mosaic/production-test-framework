# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2025 Delos Data, Inc.

"""
Helpers for tests that run part of their work in a container.
"""

import hashlib
import itertools
import logging
import os
import re
import subprocess
import time
from pathlib import Path

from .host import Host

__all__ = [
    "BUILD_TIMEOUT",
    "CONTAINER_LABEL",
    "ImageBuildError",
    "build_image",
    "docker_argv",
    "docker_available",
    "force_remove_container",
    "label_args",
    "list_containers_by_label",
    "remove_containers_by_label",
    "unique_container_name",
]

CONTAINER_LABEL = "production-test-framework.container"

#: Seconds allowed to build an image, which includes pulling its base and, for some, compiling
BUILD_TIMEOUT = 3600

_log = logging.getLogger(__name__)

REMOVE_RETRY_INTERVAL = 2.0

STILL_DYING = ("did not receive an exit event", "is already in progress")

# Distinguishes containers started by the same process; the pid distinguishes processes.
_sequence = itertools.count()


def docker_argv(*args: str, sudo: bool = False) -> list[str]:
    """
    Build a docker command line, optionally via ``sudo``.
    """
    prefix = ["sudo", "docker"] if sudo else ["docker"]
    return [*prefix, *args]


def _run_docker(*args: str, sudo: bool, timeout: float) -> subprocess.CompletedProcess | None:
    """Run a docker command, capturing its output; None when docker could not run or timed out."""
    try:
        return subprocess.run(
            docker_argv(*args, sudo=sudo), capture_output=True, text=True, timeout=timeout, check=False
        )
    except OSError, subprocess.SubprocessError:
        return None


def docker_available(*, sudo: bool = False, timeout: float = 15.0) -> bool:
    """
    True when the docker daemon answers ``docker info`` for this user.
    """
    completed = _run_docker("info", sudo=sudo, timeout=timeout)
    return completed is not None and completed.returncode == 0


def unique_container_name(base: str) -> str:
    """
    A container name unique to this process and run, e.g. ``inferencex-4821-0``.
    """
    return f"{base}-{os.getpid()}-{next(_sequence)}"


def label_args(name: str, extra: dict[str, str] | None = None) -> list[str]:
    """``docker run`` arguments tagging a container as started by this framework."""
    args = ["--label", f"{CONTAINER_LABEL}={name}"]
    for key, value in (extra or {}).items():
        args.extend(["--label", f"{key}={value}"])
    return args


def force_remove_container(name: str, *, sudo: bool = False, timeout: float = 30.0, host: Host | None = None) -> bool:
    """
    Remove *name*, killing it first if it is still running. True when it is gone. With *host*,
    the container is on that machine.
    """
    argv = docker_argv("rm", "--force", name, sudo=sudo)
    deadline = time.monotonic() + timeout
    while True:
        try:
            completed = subprocess.run(
                host.argv(argv) if host else argv,
                capture_output=True,
                text=True,
                timeout=max(deadline - time.monotonic(), 1.0),
                check=False,
            )
        except OSError, subprocess.SubprocessError:
            return False
        # `docker rm` on an absent container is the expected case after a clean run.
        if completed.returncode == 0 or "no such container" in completed.stderr.lower():
            return True
        still_dying = any(message in completed.stderr for message in STILL_DYING)
        if not still_dying or time.monotonic() + REMOVE_RETRY_INTERVAL >= deadline:
            return False
        time.sleep(REMOVE_RETRY_INTERVAL)


def list_containers_by_label(label: str = CONTAINER_LABEL, *, sudo: bool = False, timeout: float = 30.0) -> list[str]:
    """
    Container ids carrying *label*, running or not.
    """
    completed = _run_docker("ps", "--quiet", "--all", "--filter", f"label={label}", sudo=sudo, timeout=timeout)
    if completed is None or completed.returncode != 0:
        return []
    return completed.stdout.split()


def remove_containers_by_label(label: str = CONTAINER_LABEL, *, sudo: bool = False, timeout: float = 60.0) -> list[str]:
    """
    Force-remove every container carrying *label*; returns the ids it tried to remove.
    """
    container_ids = list_containers_by_label(label, sudo=sudo, timeout=timeout)
    if not container_ids:
        return []
    _run_docker("rm", "--force", *container_ids, sudo=sudo, timeout=timeout)
    return container_ids


class ImageBuildError(RuntimeError):
    """An image could not be built."""


def build_image(host: Host, base: str, repository: str, directory: Path, added: str, args: dict[str, str]) -> str:
    """
    *base* built on *host* from *directory*'s Dockerfile, with *args* as build args, unless it is
    there already: *base* with *added*, in *repository*. Its tag names *base* and *directory*'s
    files, so editing them builds it again. Raises :class:`ImageBuildError` when the build fails.
    """
    files = {path.name: path.read_text() for path in sorted(directory.iterdir()) if path.is_file()}
    digest = hashlib.sha256(repr((base, sorted(files.items()))).encode()).hexdigest()[:12]
    image = f"{repository}:{re.sub(r'[^A-Za-z0-9_.-]', '-', base)[:100]}-{digest}"
    if host.run(docker_argv("image", "inspect", image)).success:
        return image
    _log.info("Building %s: %s with %s", image, base, added)
    context = f"/tmp/{repository}-{digest}-{os.getpid()}"
    try:
        for name, text in files.items():
            if not (written := host.write_file(f"{context}/{name}", text)).success:
                raise ImageBuildError(f"could not write {context}/{name} on {host}: {written.stderr}")
        build_args = [arg for key, value in {"BASE": base, **args}.items() for arg in ("--build-arg", f"{key}={value}")]
        built = host.run(docker_argv("build", *build_args, "-t", image, context), timeout=BUILD_TIMEOUT)
    finally:
        host.run(["rm", "-rf", context])
    if not built.success:
        # The legacy builder prints a step's output on stdout, BuildKit on stderr.
        output = "\n".join([*built.stdout.splitlines()[-10:], *built.stderr.splitlines()[-10:]])
        raise ImageBuildError(f"could not build {base} with {added}:\n{output}")
    return image
