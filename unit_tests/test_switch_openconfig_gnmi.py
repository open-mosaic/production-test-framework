# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

from unittest.mock import MagicMock, patch

import grpc
import pytest

from production_test_framework.switch.exceptions import SwitchAPIError, SwitchNotSupportedError
from production_test_framework.switch.models import NetworkSwitchConfig
from production_test_framework.switch.openconfig import gnmi_client
from production_test_framework.switch.openconfig.gnmi_client import GnmiClient


class _Rpc(grpc.RpcError):
    def __init__(self, code: grpc.StatusCode, details: str) -> None:
        super().__init__(details)
        self._code, self._details = code, details

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return self._details


@pytest.mark.parametrize(
    ("code", "details", "error"),
    [
        (grpc.StatusCode.UNIMPLEMENTED, "Get", SwitchNotSupportedError),
        (grpc.StatusCode.INVALID_ARGUMENT, "Property is not mapped", SwitchNotSupportedError),
        (grpc.StatusCode.INVALID_ARGUMENT, "bad value", SwitchAPIError),
        (grpc.StatusCode.NOT_FOUND, "missing", gnmi_client.PathNotFound),
    ],
)
def test_switch_error_from_a_wrapped_rpc_error(code: grpc.StatusCode, details: str, error: type) -> None:
    wrapped = gnmi_client.gNMIException("Get failed", _Rpc(code, details))
    got = gnmi_client._switch_error("Get", wrapped)
    assert type(got) is error
    assert details in str(got)


def test_call_picks_json_ietf_once_and_wraps_errors() -> None:
    client = MagicMock()
    client.capabilities.return_value = {"supported_encodings": ["proto", "json", "json_ietf"]}
    client.get.return_value = {}
    session = MagicMock()
    session.__enter__.return_value = client
    with patch.object(gnmi_client, "gNMIclient", return_value=session) as gnmi:
        gnmi_session = GnmiClient(
            NetworkSwitchConfig(host="h", username="u", password="p", port=50051, verify_tls=False)
        )
        assert gnmi_session.get("system/state") == {}
        assert gnmi_session.encoding == "json_ietf"
        gnmi.assert_called_once_with(target=("h", 50051), username="u", password="p", skip_verify=True, gnmi_timeout=60)

        client.get.side_effect = gnmi_client.gNMIException("Get", _Rpc(grpc.StatusCode.UNAVAILABLE, "down"))
        with pytest.raises(SwitchAPIError, match="down"):
            gnmi_session.get("system/state")
    assert client.capabilities.call_count == 1


def test_call_wraps_an_unreachable_switch() -> None:
    session = MagicMock()
    session.__enter__.side_effect = grpc.FutureTimeoutError()
    with patch.object(gnmi_client, "gNMIclient", return_value=session):
        gnmi_session = GnmiClient(NetworkSwitchConfig(host="h", username="u", password="p"))
        with pytest.raises(SwitchAPIError, match="gNMI Get"):
            gnmi_session.get("system/state")


def test_call_rejects_a_switch_without_json() -> None:
    client = MagicMock()
    client.capabilities.return_value = {"supported_encodings": ["proto"]}
    session = MagicMock()
    session.__enter__.return_value = client
    with patch.object(gnmi_client, "gNMIclient", return_value=session):
        gnmi_session = GnmiClient(NetworkSwitchConfig(host="h", username="u", password="p"))
        with pytest.raises(SwitchNotSupportedError, match="neither JSON encoding"):
            gnmi_session.get("system/state")
