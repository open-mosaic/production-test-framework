# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
Metric names in PromQL expressions, and the names OTLP translation gives them.

A metric sent over OTLP is stored under its Prometheus name, which adds a unit
suffix ("1" becomes _ratio, "s" becomes _seconds) and _total for a monotonic
sum. A query written against the instrument name then matches nothing, and a
panel or alert rule built on it stays empty without reporting an error.
misnamed_metrics finds those queries.
"""

import re
from collections.abc import Iterable

# =============================================================================
# Constants
# =============================================================================

# Suffixes the OTLP to Prometheus translation adds for the common units.
OTLP_UNIT_SUFFIXES = (
    "_ratio",
    "_percent",
    "_seconds",
    "_milliseconds",
    "_microseconds",
    "_nanoseconds",
    "_bytes",
)
OTLP_COUNTER_SUFFIX = "_total"

# Words that read like a metric name but are part of the language.
_KEYWORDS = frozenset(
    {
        "and",
        "or",
        "unless",
        "bool",
        "offset",
        "by",
        "without",
        "on",
        "ignoring",
        "group_left",
        "group_right",
        "inf",
        "nan",
        "atan2",
    }
)

# Grafana template variables: ${name}, ${name:format}, $name and [[name]].
_TEMPLATE_VARIABLE = re.compile(r"\$\{[^}]*\}|\$\w+|\[\[[^\]]*\]\]")
_NAME_MATCHER = re.compile(r"""__name__\s*=\s*(?:"([^"]+)"|'([^']+)'|`([^`]+)`)""")
_STRING = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`[^`]*`')
_LABEL_MATCHERS = re.compile(r"\{[^{}]*\}")
_RANGE = re.compile(r"\[[^\]]*\]")
_LABEL_LIST = re.compile(r"\b(?:by|without|on|ignoring|group_left|group_right)\s*\([^)]*\)")
_IDENTIFIER = re.compile(r"(?<![\w:.])([A-Za-z_:][\w:]*)(?![\w:])(\s*\()?")


# =============================================================================
# Parsing
# =============================================================================


def metric_names(expr: str) -> set[str]:
    """
    The metric names a PromQL expression selects.

    Names written as a regex matcher on __name__, or held in a template variable,
    cannot be known from the text and are left out.
    """
    expr = _TEMPLATE_VARIABLE.sub(" ", expr)
    names = {next(group for group in match.groups() if group) for match in _NAME_MATCHER.finditer(expr)}

    expr = _STRING.sub('""', expr)
    expr = _LABEL_MATCHERS.sub("{}", expr)
    expr = _RANGE.sub(" ", expr)
    expr = _LABEL_LIST.sub(" ", expr)

    for match in _IDENTIFIER.finditer(expr):
        name, call = match.group(1), match.group(2)
        if call or name.lower() in _KEYWORDS:
            continue
        names.add(name)
    return names


# =============================================================================
# OTLP naming
# =============================================================================


def translated_names(name: str) -> tuple[str, ...]:
    """The Prometheus names an OTLP instrument called name may be stored under."""
    with_unit = tuple(f"{name}{suffix}" for suffix in OTLP_UNIT_SUFFIXES)
    counters = tuple(f"{candidate}{OTLP_COUNTER_SUFFIX}" for candidate in (name, *with_unit))
    return with_unit + counters


def misnamed_metrics(exprs: Iterable[str], stored: Iterable[str]) -> dict[str, str]:
    """
    {queried name: stored name} for each name the expressions query that is
    absent from stored while its OTLP-translated form is present.

    A name absent under every form is left out: its source may simply not be
    running, which is not a naming mistake.
    """
    stored_names = set(stored)
    misnamed: dict[str, str] = {}
    for expr in exprs:
        for name in metric_names(expr):
            if name in stored_names:
                continue
            match = next((candidate for candidate in translated_names(name) if candidate in stored_names), None)
            if match:
                misnamed[name] = match
    return misnamed
