# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the PromQL metric name helpers."""

from unittest.mock import MagicMock, patch

import pytest

from production_test_framework.grafana import GrafanaError, alert_rule_exprs, dashboard_exprs, prometheus_metric_names
from production_test_framework.promql import metric_names, misnamed_metrics, translated_names


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("up", {"up"}),
        ('alert_crosspoint_status{crosspoint_name!=""}', {"alert_crosspoint_status"}),
        ("sum(rate(http_requests_total[5m]))", {"http_requests_total"}),
        ("sum by (job, instance) (rate(foo_total[$__rate_interval]))", {"foo_total"}),
        ("count(a) or vector(0)", {"a"}),
        ('a / on(job) group_left(node) b{x="y"} > bool 1', {"a", "b"}),
        ('label_replace(up{job="$job"}, "dst", "$1", "src", "(.*)")', {"up"}),
        ('{__name__="node_load1", instance="x"}', {"node_load1"}),
        ('{__name__=~"node_.*"}', set()),
        ("max_over_time(nats_varz_mem[1h:5m]) offset 5m", {"nats_varz_mem"}),
        ("histogram_quantile(0.99, sum by (le) (rate(lat_seconds_bucket[5m])))", {"lat_seconds_bucket"}),
        ("$metric", set()),
        ("1e3 * job:requests:rate5m", {"job:requests:rate5m"}),
        ("topk(5, foo) unless ignoring(a) bar", {"foo", "bar"}),
    ],
)
def test_metric_names(expr, expected):
    assert metric_names(expr) == expected


def test_translated_names_cover_unit_and_counter_suffixes():
    names = translated_names("alert_crosspoint_status")
    assert "alert_crosspoint_status_ratio" in names
    assert "alert_crosspoint_status_total" in names
    assert "alert_crosspoint_status_seconds_total" in names
    assert "alert_crosspoint_status" not in names


def test_misnamed_metrics_finds_the_stored_translated_name():
    exprs = ['alert_crosspoint_status{crosspoint_name!=""}', "count(alert_crosspoint_status == 1)"]
    stored = {"alert_crosspoint_status_ratio", "up"}
    assert misnamed_metrics(exprs, stored) == {"alert_crosspoint_status": "alert_crosspoint_status_ratio"}


def test_misnamed_metrics_ignores_present_and_wholly_absent_names():
    exprs = ["up", "nvidia_smi_index"]
    assert misnamed_metrics(exprs, {"up", "up_ratio"}) == {}


@patch("production_test_framework.grafana.requests.request")
def test_prometheus_metric_names(mock_request):
    mock_request.return_value = MagicMock(status_code=200, json=lambda: {"status": "success", "data": ["up", "a"]})

    assert prometheus_metric_names(3000, "prometheus", auth=("u", "p")) == {"up", "a"}
    assert mock_request.call_args.args[1] == (
        "http://localhost:3000/api/datasources/proxy/uid/prometheus/api/v1/label/__name__/values"
    )


@patch("production_test_framework.grafana.requests.request")
def test_prometheus_metric_names_raises_on_error(mock_request):
    mock_request.return_value = MagicMock(status_code=502, text="bad gateway")

    with pytest.raises(GrafanaError):
        prometheus_metric_names(3000, "prometheus", auth=("u", "p"))


def test_dashboard_exprs_selects_one_datasource_type():
    spec = {
        "panels": [
            {"type": "stat", "datasource": {"type": "prometheus", "uid": "prom"}, "targets": [{"expr": "up"}]},
            {"type": "logs", "datasource": {"type": "loki", "uid": "loki"}, "targets": [{"expr": '{job="x"}'}]},
            {
                "type": "row",
                "collapsed": True,
                "panels": [
                    {"type": "graph", "datasource": "prom", "targets": [{"expr": "a"}, {"expr": "b", "hide": True}]}
                ],
            },
            {"type": "stat", "targets": [{"expr": "c", "datasource": {"type": "prometheus"}}]},
        ]
    }

    assert dashboard_exprs(spec, "prometheus", uids=("prom",)) == ["up", "a", "c"]


@patch("production_test_framework.grafana.requests.request")
def test_alert_rule_exprs_reads_one_datasource(mock_request):
    rules = [
        {
            "title": "Crosspoint inactive",
            "data": [
                {"datasourceUid": "prometheus", "model": {"expr": "alert_crosspoint_status"}},
                {"datasourceUid": "__expr__", "model": {"expression": "A", "type": "reduce"}},
            ],
        },
        {"title": "Logs", "data": [{"datasourceUid": "loki", "model": {"expr": '{job="x"}'}}]},
    ]
    mock_request.return_value = MagicMock(status_code=200, json=lambda: rules)

    assert alert_rule_exprs(3000, "prometheus", auth=("u", "p")) == {"Crosspoint inactive": ["alert_crosspoint_status"]}
    assert mock_request.call_args.args[1] == "http://localhost:3000/api/v1/provisioning/alert-rules"
