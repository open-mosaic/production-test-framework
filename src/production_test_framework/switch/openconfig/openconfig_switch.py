# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Vendor-neutral switch driver over gNMI, using the OpenConfig models.

Each part of the ``NetworkSwitch`` interface maps to these OpenConfig paths, where
NI is ``network-instances/network-instance[name=<network_instance>]``:

    status                -> system/state, components/component/state
    ports / port          -> interfaces/interface/state
    vlans / vlan          -> NI/vlans (+ each port's ethernet/switched-vlan/state for members)
    lldp_neighbors        -> lldp/interfaces/interface/neighbors
    mac_table             -> NI/fdb/mac-table/entries
    port_bridge           -> ethernet/switched-vlan/state, NI/fdb/state/mac-learning
    flow_control          -> no OpenConfig model, raises SwitchNotSupportedError
    set_port_admin_state  -> interfaces/interface/config/enabled
    delete_vlan           -> delete NI/vlans/vlan, and the VLAN from each port's switched-vlan
    port_fec              -> ethernet/config/fec-mode
    set_port_fec          -> ethernet/config/fec-mode
    svi_address           -> interfaces/interface[name=<svi>]/routed-vlan
    set_svi_address       -> interfaces/interface[name=<svi>]/routed-vlan

Whatever the switch does not implement raises SwitchNotSupportedError.
"""

import logging
import re
import time
from ipaddress import ip_interface
from typing import Any

from production_test_framework.switch.exceptions import SwitchAPIError, SwitchNotSupportedError
from production_test_framework.switch.mac import normalize_mac
from production_test_framework.switch.models import (
    FecEncoding,
    FlowControl,
    LldpNeighbor,
    MacEntry,
    NetworkSwitchConfig,
    NetworkSwitchStatus,
    Port,
    PortBridge,
    SviAddress,
    Vlan,
)
from production_test_framework.switch.network_switch import NetworkSwitch, parse_svi_address
from production_test_framework.switch.openconfig import openconfig_models as oc
from production_test_framework.switch.openconfig.gnmi_client import (
    GnmiClient,
    PathNotFound,
    dig,
    identity,
    list_entries,
)
from production_test_framework.switch.port_sort import notation_sort_key

_FEC_MODES = {
    "FEC_DISABLED": FecEncoding.OFF,
    "FEC_FC": FecEncoding.FIRE_CODE,
    "FEC_RS528": FecEncoding.REED_SOLOMON,
    "FEC_RS544": FecEncoding.REED_SOLOMON,
    "FEC_RS544_LOW_LATENCY": FecEncoding.REED_SOLOMON,
    "FEC_RS544_2X_INTERLEAVE": FecEncoding.REED_SOLOMON,
    "FEC_RS544_2X_INTERLEAVE_CL172": FecEncoding.REED_SOLOMON,
    "FEC_RS544_2X_INTERLEAVE_ETC": FecEncoding.REED_SOLOMON,
}


class OpenConfigSwitch(NetworkSwitch):
    """gNMI client for switches that implement the OpenConfig models.

    network_instance is the instance holding the VLANs and the MAC table. svi_name
    formats a VLAN ID into its SVI's interface name, which OpenConfig leaves to the
    vendor ("vlan10" on NX-OS, "Vlan10" on EOS).
    """

    def __init__(
        self, config: NetworkSwitchConfig, network_instance: str = "default", svi_name: str = "vlan{}"
    ) -> None:
        super().__init__(config)
        self._logger = logging.getLogger(__name__)
        self._logger.debug(f"Initializing OpenConfigSwitch with host {config.host}:{config.port}")
        self._network_instance = network_instance
        self._svi_name = svi_name
        self._gnmi = GnmiClient(config)

    @property
    def status(self) -> NetworkSwitchStatus:
        system = dig(self._gnmi.get("system/state"), "system", "state")
        try:
            components = list_entries(self._gnmi.get("components/component/state"), "components", "component")
        except SwitchNotSupportedError:
            components = []
        chassis = oc.state_of_type(components, "CHASSIS")
        os_component = oc.state_of_type(components, "OPERATING_SYSTEM")
        boot_time = system.get("boot-time")
        return NetworkSwitchStatus(
            uptime=str(int(time.time() - int(boot_time) / 1e9)) if boot_time else None,
            hostname=system.get("hostname"),
            model=chassis.get("part-no") or chassis.get("description"),
            serial_number=chassis.get("serial-no"),
            firmware_version=chassis.get("firmware-version"),
            asic_model=None,
            software_version=system.get("software-version") or os_component.get("software-version"),
        )

    @property
    def ports(self) -> list[Port]:
        interfaces = list_entries(self._gnmi.get("interfaces/interface/state"), "interfaces", "interface")
        ports = [oc.to_port(entry) for entry in interfaces if oc.is_ethernet(entry)]
        sort_key = notation_sort_key([port.id for port in ports])
        return sorted(ports, key=lambda port: sort_key(port.id))

    @property
    def vlans(self) -> list[Vlan]:
        entries = list_entries(self._instance(self._gnmi.get(self._ni("vlans"))), "vlans", "vlan")
        members = self._vlan_members()
        vlan_ids = sorted({vid for entry in entries if (vid := oc.vlan_id_of(entry)) is not None})
        return [Vlan(id=str(vid), ports=members.get(vid, ())) for vid in vlan_ids]

    @property
    def lldp_neighbors(self) -> list[LldpNeighbor]:
        """LLDP neighbors whose advertised port id is a MAC."""
        tree = self._gnmi.get("lldp/interfaces/interface/neighbors", "interfaces/interface/state")
        port_names = oc.data_port_names(list_entries(tree, "interfaces", "interface"))
        neighbors: list[LldpNeighbor] = []
        for interface in list_entries(tree, "lldp", "interfaces", "interface"):
            name = oc.entry_key(interface, "name")
            switch_port = port_names.port_id(name)
            if switch_port is None:
                continue  # a management or other non-data port
            for neighbor in list_entries(interface, "neighbors", "neighbor"):
                mac = normalize_mac(str(dig(neighbor, "state").get("port-id", "")))
                if mac:
                    # chassis_mac carries the neighbor's port/NIC MAC, as the other drivers do.
                    neighbors.append(LldpNeighbor(interface=name, switch_port=switch_port, chassis_mac=mac))
        return sorted(neighbors, key=lambda neighbor: neighbor.switch_port)

    @property
    def mac_table(self) -> list[MacEntry]:
        path = self._ni("fdb/mac-table/entries")
        table: list[MacEntry] = []
        for entry in list_entries(self._instance(self._gnmi.get(path)), "fdb", "mac-table", "entries", "entry"):
            state = dig(entry, "state")
            mac = normalize_mac(str(oc.entry_key(entry, "mac-address") or ""))
            port = dig(entry, "interface", "interface-ref", "state").get("interface")
            if not mac or not port:
                continue
            vlan = oc.entry_key(entry, "vlan")
            table.append(
                MacEntry(
                    mac=mac,
                    port=port,
                    vlan=int(vlan) if str(vlan).isdigit() else None,
                    static=identity(state.get("entry-type")) == "STATIC",
                )
            )
        return table

    @property
    def flow_control(self) -> FlowControl:
        raise SwitchNotSupportedError("flow control (RoCE lossless, PFC) has no OpenConfig model")

    def port(self, port_id: str) -> Port:
        interfaces = list_entries(
            self._gnmi.get(f"interfaces/interface[name={port_id}]/state"), "interfaces", "interface"
        )
        if not interfaces:
            raise SwitchAPIError(f"port {port_id} not found")
        return oc.to_port(interfaces[0])

    def port_bridge(self, port_id: str) -> PortBridge:
        """A port's switched-VLAN state. OpenConfig sets MAC learning per network instance, not per
        port, so learning is the instance's setting."""
        path = f"interfaces/interface[name={port_id}]/ethernet/switched-vlan/state"
        interfaces = list_entries(self._gnmi.get(path), "interfaces", "interface")
        state = dig(interfaces[0], "ethernet", "switched-vlan", "state") if interfaces else {}
        if not state:  # a routed port does not bridge; port() raises for one that doesn't exist
            self.port(port_id)
            return PortBridge(interface=port_id)
        mode = identity(state.get("interface-mode")).lower() or None
        native_vlan = state.get("access-vlan" if mode == "access" else "native-vlan")
        return PortBridge(
            interface=port_id,
            mode=mode,
            native_vlan=int(native_vlan) if native_vlan is not None else None,
            learning=self._mac_learning(),
        )

    def vlan(self, vlan_id: str) -> Vlan:
        entries = list_entries(
            self._instance(self._gnmi.get(self._ni(f"vlans/vlan[vlan-id={vlan_id}]"))), "vlans", "vlan"
        )
        if not entries:
            raise SwitchAPIError(f"VLAN {vlan_id} not found")
        return Vlan(id=str(vlan_id), ports=self._vlan_members().get(int(vlan_id), ()))

    def set_port_admin_state(self, port_id: str, up: bool) -> None:
        self._gnmi.set(update=[(f"interfaces/interface[name={port_id}]/config/enabled", up)])

    def delete_vlan(self, vlan_id: str) -> None:
        """Remove the VLAN, and remove it from every port that carries it, in one transaction."""
        vid = int(vlan_id)
        deletes = [self._ni(f"vlans/vlan[vlan-id={vid}]")]
        replaces: list[tuple[str, Any]] = []
        tree = self._gnmi.get("interfaces/interface/ethernet/switched-vlan/config")
        for interface in list_entries(tree, "interfaces", "interface"):
            config = dig(interface, "ethernet", "switched-vlan", "config")
            base = f"interfaces/interface[name={oc.entry_key(interface, 'name')}]/ethernet/switched-vlan/config"
            for leaf in ("access-vlan", "native-vlan"):
                if str(config.get(leaf)) == str(vid):
                    deletes.append(f"{base}/{leaf}")
            trunks = config.get("trunk-vlans") or []
            rest = oc.trunks_without(trunks, vid)
            if rest != trunks:
                if rest:
                    replaces.append((f"{base}/trunk-vlans", rest))
                else:
                    deletes.append(f"{base}/trunk-vlans")
        self._gnmi.set(delete=deletes, replace=replaces)

    def port_fec(self, port_id: str) -> FecEncoding | None:
        """The port's configured FEC; None when unset or FEC_AUTO, the switch's choice."""
        path = f"interfaces/interface[name={port_id}]/ethernet/config/fec-mode"
        interfaces = list_entries(self._gnmi.get(path), "interfaces", "interface")
        mode = identity(dig(interfaces[0], "ethernet", "config").get("fec-mode")) if interfaces else ""
        if not mode or mode == "FEC_AUTO":
            return None
        if mode not in _FEC_MODES:
            raise SwitchAPIError(f"port {port_id}: unknown FEC mode {mode!r}")
        return _FEC_MODES[mode]

    def set_port_fec(self, port_id: str, fec: FecEncoding | None) -> None:
        """Set the port's FEC; None removes the setting, leaving the switch's choice. Reed-Solomon is
        RS(544) at 200G and above and RS(528) below, from the port's speed."""
        path = f"interfaces/interface[name={port_id}]/ethernet/config/fec-mode"
        match fec:
            case None:
                self._gnmi.set(delete=[path])
                return
            case FecEncoding.OFF:
                mode = "FEC_DISABLED"
            case FecEncoding.FIRE_CODE:
                mode = "FEC_FC"
            case FecEncoding.REED_SOLOMON:
                mode = "FEC_RS544" if self._port_speed_gbps(port_id) >= 200 else "FEC_RS528"
            case _:
                raise ValueError(f"unsupported FEC {fec!r}")
        self._gnmi.set(update=[(path, self._gnmi.identity_value("openconfig-if-ethernet", mode))])

    def svi_address(self, vlan_id: str) -> SviAddress | None:
        """The SVI's first IPv4 address, else its first non link-local IPv6 one; None without either."""
        path = f"interfaces/interface[name={self._svi_name.format(vlan_id)}]/routed-vlan"
        interfaces = list_entries(self._gnmi.get(path), "interfaces", "interface")
        routed = dig(interfaces[0], "routed-vlan") if interfaces else {}
        for family in ("ipv4", "ipv6"):
            for address in list_entries(routed, family, "addresses", "address"):
                ip = oc.entry_key(address, "ip")
                length = dig(address, "config").get("prefix-length", dig(address, "state").get("prefix-length"))
                if ip and length is not None and not (parsed := ip_interface(f"{ip}/{length}")).is_link_local:
                    return parsed
        return None

    def set_svi_address(self, vlan_id: str, address: SviAddress | str | None) -> None:
        """Make address the SVI's only address, or remove the SVI for None."""
        base = f"interfaces/interface[name={self._svi_name.format(vlan_id)}]"
        if address is None:
            try:
                self._gnmi.set(delete=[base])
            except PathNotFound:
                pass  # no SVI to remove
            return
        address = parse_svi_address(address)
        family = "ipv4" if address.version == 4 else "ipv6"
        ip = str(address.ip)
        self._gnmi.set(
            delete=[f"{base}/routed-vlan/ipv4/addresses", f"{base}/routed-vlan/ipv6/addresses"],
            update=[
                (
                    f"{base}/routed-vlan/{family}/addresses/address[ip={ip}]/config",
                    {"ip": ip, "prefix-length": address.network.prefixlen},
                )
            ],
        )

    # --- helpers over the switch ---------------------------------------------

    def _ni(self, rest: str) -> str:
        return f"network-instances/network-instance[name={self._network_instance}]/{rest}"

    def _instance(self, tree: dict[str, Any]) -> dict[str, Any]:
        """The configured network instance's entry in tree; empty without one."""
        entries = list_entries(tree, "network-instances", "network-instance")
        return next((e for e in entries if str(oc.entry_key(e, "name")) == self._network_instance), {})

    def _vlan_members(self) -> dict[int, tuple[Port, ...]]:
        """{VLAN ID: the ports carrying it}, from each port's switched-VLAN state."""
        tree = self._gnmi.get("interfaces/interface/state", "interfaces/interface/ethernet/switched-vlan/state")
        interfaces = list_entries(tree, "interfaces", "interface")
        sort_key = notation_sort_key([oc.entry_key(e, "name") for e in interfaces])
        members: dict[int, list[Port]] = {}
        for interface in sorted(interfaces, key=lambda e: sort_key(oc.entry_key(e, "name"))):
            state = dig(interface, "ethernet", "switched-vlan", "state")
            for vid in oc.vlans_carried(state):
                members.setdefault(vid, []).append(oc.to_port(interface))
        return {vid: tuple(ports) for vid, ports in members.items()}

    def _mac_learning(self) -> bool | None:
        try:
            tree = self._gnmi.get(self._ni("fdb/state/mac-learning"))
        except SwitchNotSupportedError:
            return None
        learning = dig(self._instance(tree), "fdb", "state").get("mac-learning")
        return learning if isinstance(learning, bool) else None

    def _port_speed_gbps(self, port_id: str) -> int:
        path = f"interfaces/interface[name={port_id}]/ethernet/state/port-speed"
        interfaces = list_entries(self._gnmi.get(path), "interfaces", "interface")
        speed = identity(dig(interfaces[0], "ethernet", "state").get("port-speed")) if interfaces else ""
        match = re.search(r"(\d+)GB", speed)
        if not match:
            raise SwitchAPIError(f"port {port_id}: can't choose RS(528) or RS(544) for port speed {speed or 'unknown'}")
        return int(match.group(1))
