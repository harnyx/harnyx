"""Validator-specific Sentry bootstrap and strict allowlist scrubbing helpers."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote, urlsplit

from harnyx_commons.config.observability import ObservabilitySettings
from harnyx_commons.observability.sentry import (
    capture_exception,
    configure_sentry_sdk,
    configure_sentry_sdk_from_env,
)
from harnyx_validator.runtime.settings import Settings

_SAFE_TOP_LEVEL_KEYS = ("event_id", "timestamp", "platform", "environment", "release", "level")
_SAFE_TRANSACTION_KEYS = (*_SAFE_TOP_LEVEL_KEYS, "type", "start_timestamp")
_SAFE_FRAME_KEYS = ("module", "filename", "lineno", "function")
_SAFE_TRACE_KEYS = ("trace_id", "span_id", "parent_span_id", "op", "status")
_SAFE_SPAN_KEYS = ("span_id", "parent_span_id", "trace_id", "op", "start_timestamp", "timestamp", "status")

_DROPPED_VALIDATOR_PATH_RE = re.compile(
    r"(?:^|/)(?:validator/endpoint-assignments|v1/rating-comparisons)(?:/|$)",
    re.IGNORECASE,
)
_UUID_RE = re.compile(
    r"^(?:[0-9a-fA-F]{32}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$"
)
_HTTP_STATUS_RE = re.compile(r"^[1-5][0-9]{2}$")
_EXCEPTION_TYPE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{0,95}$")
_CONTROLLED_TRACE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,96}$")

_ALLOWED_FAILURE_KINDS = frozenset(
    {
        "retryable_network",
        "operational_failure",
        "routine_rejection",
        "unclassified",
        "delivery_rejected",
        "delivery_failed",
        "judging_failed",
        "polling_failed",
    }
)
_ALLOWED_WORKERS = frozenset(
    {
        "validator-weight-worker",
        "rating_competition_worker",
        "platform_work_worker",
        "endpoint_execution",
    }
)
_ALLOWED_OPERATIONS = frozenset(
    {
        "rating_delivery_rejected",
        "rating_delivery_failed",
        "rating_judging",
        "rating_polling",
        "endpoint_execution",
        "weight_submission",
    }
)
_ALLOWED_HTTP_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})
_ALLOWED_FINGERPRINT_VALUES = frozenset(
    {
        "{{ default }}",
        "validator-weight-worker",
        "retryable-network",
        "validator-rating-worker",
        "rating-delivery-rejected",
        "rating-delivery-failed",
        "rating-judging-failed",
        "rating-polling-failed",
        "validator-endpoint-execution",
    }
)
_ALLOWED_TRANSACTION_NAMES = frozenset({"/healthz", "/readyz", "/status", "/metrics"})


def configure_sentry_from_env() -> None:
    configure_sentry_sdk_from_env(
        dsn_env_var="SENTRY_DSN",
        before_send=_scrub_validator_event,
        before_send_transaction=_scrub_validator_transaction,
        include_local_variables=False,
        enable_logs=False,
    )


def configure_sentry_from_observability(*, observability: ObservabilitySettings) -> None:
    configure_sentry_sdk(
        dsn=observability.sentry_dsn_value,
        observability=observability,
        before_send=_scrub_validator_event,
        before_send_transaction=_scrub_validator_transaction,
        include_local_variables=False,
        enable_logs=False,
    )


def configure_sentry(*, settings: Settings) -> None:
    configure_sentry_from_observability(observability=settings.observability)


def _is_dropped_validator_path(path: str) -> bool:
    normalized = re.sub(r"/{2,}", "/", path).rstrip("/")
    return _DROPPED_VALIDATOR_PATH_RE.search(normalized) is not None


def _is_dropped_validator_url(url: object) -> bool:
    if not isinstance(url, str):
        return True
    try:
        parsed = urlsplit(url)
    except ValueError:
        return True
    if not parsed.scheme and not parsed.netloc and not parsed.path.startswith("/"):
        return True
    candidates = (parsed.path, unquote(parsed.path))
    return any(_is_dropped_validator_path(candidate) for candidate in candidates)


def _is_dropped_validator_transaction_name(name: object) -> bool:
    if not isinstance(name, str):
        return False
    lowered = unquote(name).lower()
    return "endpoint-assignments" in lowered or "rating-comparisons" in lowered


def _is_allowed_tag(key: str, value: object) -> bool:
    if not isinstance(value, str):
        return False
    if key == "failure_kind":
        return value in _ALLOWED_FAILURE_KINDS
    if key == "worker":
        return value in _ALLOWED_WORKERS
    if key == "operation":
        return value in _ALLOWED_OPERATIONS
    if key == "error_class":
        return _EXCEPTION_TYPE_RE.fullmatch(value) is not None
    if key in {"comparison_id", "assignment_id"}:
        return _UUID_RE.fullmatch(value) is not None
    if key == "http.method":
        return value in _ALLOWED_HTTP_METHODS
    if key == "http.status_code":
        return _HTTP_STATUS_RE.fullmatch(value) is not None
    return False


def _filter_tags(raw_tags: object) -> dict[str, str]:
    if not isinstance(raw_tags, dict):
        return {}
    return {
        key: value
        for key, value in raw_tags.items()
        if isinstance(key, str) and isinstance(value, str) and _is_allowed_tag(key, value)
    }


def _filter_fingerprint(raw_fingerprint: object) -> list[str]:
    if not isinstance(raw_fingerprint, list):
        return []
    return [
        item
        for item in raw_fingerprint
        if isinstance(item, str) and item in _ALLOWED_FINGERPRINT_VALUES
    ]


def _scrub_exception_values(raw_exception: Any) -> dict[str, Any] | None:
    if not isinstance(raw_exception, dict):
        return None
    raw_values = raw_exception.get("values")
    if not isinstance(raw_values, list):
        return None
    scrubbed_values: list[dict[str, Any]] = []
    for item in raw_values:
        if not isinstance(item, dict):
            continue
        raw_type = item.get("type")
        safe_type = (
            raw_type
            if isinstance(raw_type, str) and _EXCEPTION_TYPE_RE.fullmatch(raw_type) is not None
            else "Exception"
        )
        scrubbed_item: dict[str, Any] = {
            "type": safe_type,
            "value": "<redacted>",
        }
        raw_mechanism = item.get("mechanism")
        if isinstance(raw_mechanism, dict):
            safe_mechanism: dict[str, Any] = {}
            raw_mech_type = raw_mechanism.get("type")
            if isinstance(raw_mech_type, str) and _EXCEPTION_TYPE_RE.fullmatch(raw_mech_type) is not None:
                safe_mechanism["type"] = raw_mech_type
            if isinstance(raw_mechanism.get("handled"), bool):
                safe_mechanism["handled"] = raw_mechanism["handled"]
            if safe_mechanism:
                scrubbed_item["mechanism"] = safe_mechanism
        raw_stacktrace = item.get("stacktrace")
        if isinstance(raw_stacktrace, dict) and isinstance(raw_stacktrace.get("frames"), list):
            frames = [
                {
                    key: frame[key]
                    for key in _SAFE_FRAME_KEYS
                    if key in frame and isinstance(frame[key], (str, int))
                }
                for frame in raw_stacktrace["frames"]
                if isinstance(frame, dict)
            ]
            if frames:
                scrubbed_item["stacktrace"] = {"frames": frames}
        scrubbed_values.append(scrubbed_item)
    return {"values": scrubbed_values} if scrubbed_values else None


def _scrub_validator_event(event: dict[str, Any], _hint: object) -> dict[str, Any] | None:
    request = event.get("request")
    if isinstance(request, dict) and "url" in request and _is_dropped_validator_url(request.get("url")):
        return None
    if _is_dropped_validator_transaction_name(event.get("transaction")):
        return None

    scrubbed: dict[str, Any] = {
        key: event[key]
        for key in _SAFE_TOP_LEVEL_KEYS
        if key in event and isinstance(event[key], (str, int, float))
    }
    fingerprint = _filter_fingerprint(event.get("fingerprint"))
    if fingerprint:
        scrubbed["fingerprint"] = fingerprint
    tags = _filter_tags(event.get("tags"))
    if tags:
        scrubbed["tags"] = tags
    scrubbed_exception = _scrub_exception_values(event.get("exception"))
    if scrubbed_exception is not None:
        scrubbed["exception"] = scrubbed_exception
    return scrubbed


def _scrub_validator_transaction(event: dict[str, Any], _hint: object) -> dict[str, Any] | None:
    request = event.get("request")
    if isinstance(request, dict) and "url" in request and _is_dropped_validator_url(request.get("url")):
        return None
    if _is_dropped_validator_transaction_name(event.get("transaction")):
        return None

    scrubbed: dict[str, Any] = {
        key: event[key]
        for key in _SAFE_TRANSACTION_KEYS
        if key in event and isinstance(event[key], (str, int, float))
    }
    raw_transaction = event.get("transaction")
    if isinstance(raw_transaction, str):
        scrubbed["transaction"] = (
            raw_transaction if raw_transaction in _ALLOWED_TRANSACTION_NAMES else "<redacted>"
        )
    tags = _filter_tags(event.get("tags"))
    if tags:
        scrubbed["tags"] = tags
    raw_contexts = event.get("contexts")
    if isinstance(raw_contexts, dict) and isinstance(raw_contexts.get("trace"), dict):
        trace = {
            key: raw_contexts["trace"][key]
            for key in _SAFE_TRACE_KEYS
            if key in raw_contexts["trace"]
            and isinstance(raw_contexts["trace"][key], str)
            and _CONTROLLED_TRACE_TOKEN_RE.fullmatch(raw_contexts["trace"][key]) is not None
        }
        if trace:
            scrubbed["contexts"] = {"trace": trace}
    raw_spans = event.get("spans")
    if isinstance(raw_spans, list):
        scrubbed["spans"] = [
            {
                key: span[key]
                for key in _SAFE_SPAN_KEYS
                if key in span
                and (
                    isinstance(span[key], (int, float))
                    or (
                        isinstance(span[key], str)
                        and _CONTROLLED_TRACE_TOKEN_RE.fullmatch(span[key]) is not None
                    )
                )
            }
            for span in raw_spans
            if isinstance(span, dict)
        ]
    return scrubbed


__all__ = [
    "capture_exception",
    "configure_sentry",
    "configure_sentry_from_env",
    "configure_sentry_from_observability",
]
