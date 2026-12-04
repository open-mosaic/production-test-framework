# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Reading the OpenConfig models: list entries, ports, VLANs and components, from the trees gNMI returns."""

import re
from typing import Any

from production_test_framework.switch.models import Port
from production_test_framework.switch.openconfig.gnmi_client import dig, identity
from production_test_framework.switch.portname import PortNameResolver, notation_parser

_DATA_PORT = re.compile(r"^(swp|Ethernet|Eth)\d")


def entry_key(entry: dict[str, Any], name: str) -> Any:
    """A list entry's key leaf, which a switch may put at the entry, or only in config or state."""
    return entry.get(name, dig(entry, "config").get(name, dig(entry, "state").get(name)))


def to_port(interface: dict[str, Any]) -> Port:
    state = dig(interface, "state")
    admin, oper, description = state.get("admin-status"), state.get("oper-status"), state.get("description")
    return Port(
        id=entry_key(interface, "name"),
        admin_up=admin == "UP" if isinstance(admin, str) else None,
        oper_up=oper == "UP" if isinstance(oper, str) else None,
        description=description if isinstance(description, str) and description else None,
    )


def is_ethernet(interface: dict[str, Any]) -> bool:
    """Whether the interface is a physical Ethernet port; one with no type reported counts."""
    kind = identity(dig(interface, "state").get("type") or dig(interface, "config").get("type"))
    return not kind or kind == "ethernetCsmacd"


def data_port_names(interfaces: list[dict[str, Any]]) -> PortNameResolver:
    """A resolver for the data ports among interfaces."""
    names = [
        name
        for interface in interfaces
        if is_ethernet(interface) and _DATA_PORT.match(name := entry_key(interface, "name"))
    ]
    port_names = PortNameResolver(parser=notation_parser(names))
    port_names.learn(names)
    return port_names


def vlan_id_of(entry: dict[str, Any]) -> int | None:
    vid = entry_key(entry, "vlan-id")
    return int(vid) if str(vid).isdigit() else None


def trunk_ids(trunks: list[Any]) -> set[int]:
    """The VLAN IDs of a trunk-vlans leaf-list, whose items are IDs or "low..high" ranges."""
    ids: set[int] = set()
    for item in trunks:
        low, _, high = str(item).partition("..")
        if low.isdigit():
            ids.update(range(int(low), int(high or low) + 1))
    return ids


def vlans_carried(state: dict[str, Any]) -> set[int]:
    """The VLANs a port's switched-VLAN state carries."""
    if not state:
        return set()
    mode = identity(state.get("interface-mode"))
    if mode == "ACCESS":
        leaves = [state.get("access-vlan")]
    else:
        leaves = [state.get("native-vlan"), *(trunk_ids(state.get("trunk-vlans") or []))]
        if mode != "TRUNK":
            leaves.append(state.get("access-vlan"))
    return {int(v) for v in leaves if v is not None and str(v).isdigit()}


def trunks_without(trunks: list[Any], vid: int) -> list[Any]:
    """trunks without vid, splitting a range that holds it."""
    rest: list[Any] = []
    for item in trunks:
        low, _, high = str(item).partition("..")
        if not high:
            if not (low.isdigit() and int(low) == vid):
                rest.append(item)
            continue
        lo, hi = int(low), int(high)
        if not lo <= vid <= hi:
            rest.append(item)
            continue
        for a, b in ((lo, vid - 1), (vid + 1, hi)):
            if a == b:
                rest.append(a)
            elif a < b:
                rest.append(f"{a}..{b}")
    return rest


def state_of_type(components: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    """The state of the first component of type kind."""
    for component in components:
        state = dig(component, "state")
        if identity(state.get("type")) == kind:
            return state
    return {}
