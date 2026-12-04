# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

import pytest

from production_test_framework.switch.models import Port
from production_test_framework.switch.openconfig import openconfig_models as oc


@pytest.mark.parametrize(
    "entry",
    [{"name": "swp1"}, {"config": {"name": "swp1"}}, {"state": {"name": "swp1"}}],
)
def test_entry_key_at_the_entry_or_in_config_or_state(entry: dict) -> None:
    assert oc.entry_key(entry, "name") == "swp1"


def test_to_port() -> None:
    interface = {"name": "swp1", "state": {"admin-status": "UP", "oper-status": "DOWN", "description": ""}}
    assert oc.to_port(interface) == Port(id="swp1", admin_up=True, oper_up=False, description=None)


@pytest.mark.parametrize(
    ("interface", "ethernet"),
    [
        ({"state": {"type": "iana-if-type:ethernetCsmacd"}}, True),
        ({"config": {"type": "ethernetCsmacd"}}, True),
        ({}, True),
        ({"state": {"type": "iana-if-type:l3ipvlan"}}, False),
    ],
)
def test_is_ethernet(interface: dict, ethernet: bool) -> None:
    assert oc.is_ethernet(interface) is ethernet


def test_data_port_names_skips_management_and_non_ethernet() -> None:
    interfaces = [
        {"name": "swp1"},
        {"name": "eth0"},
        {"name": "vlan10", "state": {"type": "l3ipvlan"}},
    ]
    port_names = oc.data_port_names(interfaces)
    assert port_names.port_id("swp1") is not None
    assert port_names.port_id("eth0") is None
    assert port_names.port_id("vlan10") is None


@pytest.mark.parametrize(("entry", "vid"), [({"vlan-id": 10}, 10), ({"config": {"vlan-id": "10"}}, 10), ({}, None)])
def test_vlan_id_of(entry: dict, vid: int | None) -> None:
    assert oc.vlan_id_of(entry) == vid


def test_trunk_ids_expands_ranges() -> None:
    assert oc.trunk_ids([5, "8..10", "x"]) == {5, 8, 9, 10}


@pytest.mark.parametrize(
    ("state", "vlans"),
    [
        ({}, set()),
        ({"interface-mode": "ACCESS", "access-vlan": 10, "native-vlan": 1}, {10}),
        ({"interface-mode": "openconfig-vlan-types:TRUNK", "native-vlan": 1, "trunk-vlans": ["10..11"]}, {1, 10, 11}),
        ({"native-vlan": 1, "access-vlan": 5}, {1, 5}),
    ],
)
def test_vlans_carried(state: dict, vlans: set[int]) -> None:
    assert oc.vlans_carried(state) == vlans


@pytest.mark.parametrize(
    ("trunks", "vid", "rest"),
    [
        ([10, 20], 10, [20]),
        (["10..20"], 10, ["11..20"]),
        (["10..20"], 20, ["10..19"]),
        (["10..20"], 15, ["10..14", "16..20"]),
        (["10..12"], 11, [10, 12]),
        (["10..20"], 30, ["10..20"]),
    ],
)
def test_trunks_without(trunks: list, vid: int, rest: list) -> None:
    assert oc.trunks_without(trunks, vid) == rest


def test_state_of_type() -> None:
    components = [
        {"state": {"type": "openconfig-platform-types:FAN"}},
        {"state": {"type": "CHASSIS", "serial-no": "S1"}},
    ]
    assert oc.state_of_type(components, "CHASSIS") == {"type": "CHASSIS", "serial-no": "S1"}
    assert oc.state_of_type(components, "OPERATING_SYSTEM") == {}
