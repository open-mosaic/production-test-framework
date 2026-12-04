# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""gNMI Get and Set over JSON encodings, and helpers for reading the trees they return."""

import logging
from collections.abc import Callable
from typing import Any

import grpc
from pygnmi.client import gNMIclient, gNMIException
from pygnmi.create_gnmi_path import gnmi_path_generator

from production_test_framework.switch.exceptions import SwitchAPIError, SwitchNotSupportedError
from production_test_framework.switch.models import NetworkSwitchConfig

_log = logging.getLogger(__name__)

_TIMEOUT_S = 60

# The words a switch uses when it rejects a path it does not implement.
_UNSUPPORTED_HINTS = ("not supported", "unsupported", "not mapped", "not implemented")


class PathNotFound(SwitchAPIError):
    """The switch has nothing at the path."""


class GnmiClient:
    """gNMI sessions to one switch, in the JSON encoding it prefers."""

    def __init__(self, config: NetworkSwitchConfig) -> None:
        self._config = config
        self.encoding: str | None = None

    def call(self, what: str, call: Callable[[gNMIclient], Any]) -> Any:
        """Run call on a fresh gNMI session, picking the JSON encoding on first use."""
        try:
            with gNMIclient(
                target=(self._config.host, self._config.port),
                username=self._config.username,
                password=self._config.password,
                skip_verify=not self._config.verify_tls,
                gnmi_timeout=_TIMEOUT_S,
            ) as client:
                if self.encoding is None:
                    self.encoding = _pick_encoding(client.capabilities())
                return call(client)
        except (gNMIException, grpc.RpcError, grpc.FutureTimeoutError, OSError) as exc:
            raise _switch_error(what, exc) from exc

    def get(self, *paths: str) -> dict[str, Any]:
        """Everything the switch returns for paths, merged into one tree, with module prefixes
        dropped from names; empty when the switch has nothing there."""
        _log.debug(f"gNMI Get: {paths}")
        try:
            response = self.call(f"Get {list(paths)}", lambda c: c.get(path=list(paths), encoding=self.encoding))
        except PathNotFound:
            return {}
        tree: dict[str, Any] = {}
        for notification in (response or {}).get("notification") or []:
            prefix = _elems(notification.get("prefix"))
            for update in notification.get("update") or []:
                _merge(tree, prefix + _elems(update.get("path")), _strip_modules(update.get("val")))
        return tree

    def set(
        self,
        delete: list[str] | None = None,
        replace: list[tuple[str, Any]] | None = None,
        update: list[tuple[str, Any]] | None = None,
    ) -> None:
        """One gNMI Set transaction: the switch applies deletes, then replaces, then updates."""
        _log.debug(f"gNMI Set: delete={delete} replace={replace} update={update}")
        self.call(
            "Set",
            lambda c: c.set(
                delete=delete or None, replace=replace or None, update=update or None, encoding=self.encoding
            ),
        )

    def identity_value(self, module: str, name: str) -> str:
        """An identity as the encoding in use writes it: module-qualified in JSON_IETF."""
        return f"{module}:{name}" if self.encoding == "json_ietf" else name


# --- reading the tree --------------------------------------------------------


def dig(node: dict[str, Any], *names: str) -> dict[str, Any]:
    """The container at names under node; empty when any is missing."""
    for name in names:
        child = node.get(name) if isinstance(node, dict) else None
        if not isinstance(child, dict):
            return {}
        node = child
    return node


def list_entries(node: dict[str, Any], *names: str) -> list[dict[str, Any]]:
    """The entries of the list at names (the last one) under node."""
    entries = dig(node, *names[:-1]).get(names[-1])
    return [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []


def identity(value: Any) -> str:
    """An identity's name without its module ("openconfig-vlan-types:TRUNK" -> "TRUNK")."""
    return value.split(":")[-1] if isinstance(value, str) else ""


# --- building the tree -------------------------------------------------------


def _elems(path: str | None) -> list[tuple[str, dict[str, str]]]:
    """A path string's elements as (name, keys)."""
    if not path:
        return []
    return [(element.name.split(":")[-1], dict(element.key)) for element in gnmi_path_generator(path).elem]


def _merge(tree: dict[str, Any], elems: list[tuple[str, dict[str, str]]], value: Any) -> None:
    """Put value at elems in tree. A keyed element is a list entry holding its keys, as in the
    JSON encoding, so a tree built from several updates reads the same as one JSON value."""
    node = tree
    for i, (name, keys) in enumerate(elems):
        last = i == len(elems) - 1
        if keys:
            entries = node.setdefault(name, [])
            entry = next((e for e in entries if all(str(e.get(k)) == v for k, v in keys.items())), None)
            if entry is None:
                entry = dict(keys)
                entries.append(entry)
            node = entry
        elif last and not isinstance(value, dict):
            node[name] = value
            return
        else:
            node = node.setdefault(name, {})
    if isinstance(value, dict):
        _deep_merge(node, value)


def _deep_merge(target: dict[str, Any], source: dict[str, Any]) -> None:
    for name, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(name), dict):
            _deep_merge(target[name], value)
        elif isinstance(value, list) and isinstance(target.get(name), list):
            _merge_entries(target[name], value)
        else:
            target[name] = value


def _merge_entries(target: list[Any], source: list[Any]) -> None:
    """Merge each list entry into the target entry with the same keys, else append it."""
    for item in source:
        match = next((e for e in target if _same_entry(e, item)), None) if isinstance(item, dict) else None
        if match is not None:
            _deep_merge(match, item)
        elif isinstance(item, dict) or item not in target:
            target.append(item)


def _same_entry(a: Any, b: dict[str, Any]) -> bool:
    """Whether two list entries agree on every scalar leaf both hold; their keys are among those."""
    if not isinstance(a, dict):
        return False
    scalars = {k for k, v in a.items() if not isinstance(v, dict | list)}
    shared = [k for k, v in b.items() if k in scalars and not isinstance(v, dict | list)]
    return bool(shared) and all(str(a[k]) == str(b[k]) for k in shared)


def _strip_modules(value: Any) -> Any:
    """value with the "module:" prefix dropped from every name."""
    if isinstance(value, dict):
        return {name.split(":")[-1]: _strip_modules(child) for name, child in value.items()}
    if isinstance(value, list):
        return [_strip_modules(child) for child in value]
    return value


# --- errors ------------------------------------------------------------------


def _pick_encoding(capabilities: dict[str, Any] | None) -> str:
    supported = [str(e).lower() for e in (capabilities or {}).get("supported_encodings") or []]
    for encoding in ("json_ietf", "json"):
        if encoding in supported:
            return encoding
    raise SwitchNotSupportedError(f"the switch supports neither JSON encoding (it has {supported})")


def _rpc_error(exc: BaseException) -> grpc.RpcError | None:
    """The gRPC error behind exc; pygnmi wraps it in its own exception."""
    seen: BaseException | None = exc
    while seen is not None:
        if isinstance(seen, grpc.RpcError):
            return seen
        inner = getattr(seen, "orig_exc", None)
        seen = inner if isinstance(inner, BaseException) else seen.__cause__ or seen.__context__
    return None


def _switch_error(what: str, exc: BaseException) -> SwitchAPIError:
    rpc = _rpc_error(exc)
    code = rpc.code() if rpc is not None and hasattr(rpc, "code") else None
    details = (rpc.details() if rpc is not None and hasattr(rpc, "details") else None) or str(exc)
    if code == grpc.StatusCode.NOT_FOUND:
        return PathNotFound(f"gNMI {what}: {details}")
    if code == grpc.StatusCode.UNIMPLEMENTED or any(hint in details.lower() for hint in _UNSUPPORTED_HINTS):
        return SwitchNotSupportedError(f"gNMI {what}: not supported by the switch: {details}")
    return SwitchAPIError(f"gNMI {what} failed: {details}")
