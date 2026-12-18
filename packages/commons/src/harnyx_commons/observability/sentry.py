"""Shared Sentry SDK bootstrap and capture helpers."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic_settings.sources import DotEnvSettingsSource
from sentry_sdk import capture_exception as _capture_exception
from sentry_sdk import init as sentry_init
from sentry_sdk import push_scope as _push_scope
from sentry_sdk.integrations.logging import LoggingIntegration

from harnyx_commons.config.observability import ObservabilitySettings

SentryEventFilter = Callable[[dict[str, Any], object], dict[str, Any] | None]


def configure_sentry_sdk(
    *,
    dsn: str,
    observability: ObservabilitySettings,
    before_send: SentryEventFilter | None = None,
    before_send_transaction: SentryEventFilter | None = None,
    include_local_variables: bool | None = None,
    enable_logs: bool | None = None,
) -> None:
    _configure_sentry_sdk(
        dsn=dsn,
        environment=_clean_optional(observability.sentry_environment),
        release=_clean_optional(observability.sentry_release),
        traces_sample_rate=observability.sentry_traces_sample_rate,
        send_default_pii=observability.sentry_send_default_pii,
        enable_logs=observability.sentry_enable_logs if enable_logs is None else enable_logs,
        debug=observability.sentry_debug,
        before_send=before_send,
        before_send_transaction=before_send_transaction,
        include_local_variables=include_local_variables,
    )


def configure_sentry_sdk_from_env(
    *,
    dsn_env_var: str,
    before_send: SentryEventFilter | None = None,
    before_send_transaction: SentryEventFilter | None = None,
    include_local_variables: bool | None = None,
    enable_logs: bool | None = None,
) -> None:
    dotenv_env = _dotenv_bootstrap_env()
    _configure_sentry_sdk(
        dsn=_clean_optional(_bootstrap_env_value(dsn_env_var, dotenv_env)) or "",
        environment=_clean_optional(_bootstrap_env_value("SENTRY_ENVIRONMENT", dotenv_env)),
        release=_clean_optional(_bootstrap_env_value("SENTRY_RELEASE", dotenv_env)),
        traces_sample_rate=_clean_sample_rate(_bootstrap_env_value("SENTRY_TRACES_SAMPLE_RATE", dotenv_env)),
        send_default_pii=_clean_bool(_bootstrap_env_value("SENTRY_SEND_DEFAULT_PII", dotenv_env)),
        enable_logs=(
            _clean_bool(_bootstrap_env_value("SENTRY_ENABLE_LOGS", dotenv_env))
            if enable_logs is None
            else enable_logs
        ),
        debug=_clean_bool(_bootstrap_env_value("SENTRY_DEBUG", dotenv_env)),
        before_send=before_send,
        before_send_transaction=before_send_transaction,
        include_local_variables=include_local_variables,
    )


def _configure_sentry_sdk(
    *,
    dsn: str,
    environment: str | None,
    release: str | None,
    traces_sample_rate: float | None,
    send_default_pii: bool,
    enable_logs: bool,
    debug: bool,
    before_send: SentryEventFilter | None,
    before_send_transaction: SentryEventFilter | None,
    include_local_variables: bool | None = None,
) -> None:
    if dsn == "":
        return

    extra_options: dict[str, Any] = {}
    if include_local_variables is not None:
        extra_options["include_local_variables"] = include_local_variables

    sentry_init(
        dsn=dsn,
        environment=environment,
        release=release,
        traces_sample_rate=traces_sample_rate,
        send_default_pii=send_default_pii,
        enable_logs=enable_logs,
        debug=debug,
        disabled_integrations=[LoggingIntegration],
        before_send=before_send,
        before_send_transaction=before_send_transaction,
        **extra_options,
    )


def capture_exception(
    exc: BaseException,
    *,
    tags: Mapping[str, object] | None = None,
    context_name: str = "context",
    context: Mapping[str, Any] | None = None,
    extras: Mapping[str, Any] | None = None,
    fingerprint: Sequence[object] | None = None,
) -> None:
    cleaned_tags = _clean_tags(tags)
    cleaned_context = _clean_scope_payload(context)
    cleaned_extras = _clean_scope_payload(extras)
    cleaned_fingerprint = _clean_fingerprint(fingerprint)

    if not cleaned_tags and not cleaned_context and not cleaned_extras and cleaned_fingerprint is None:
        _capture_exception(exc)
        return

    with _push_scope() as scope:
        for key, value in cleaned_tags.items():
            scope.set_tag(key, value)
        if cleaned_context:
            scope.set_context(context_name, cleaned_context)
        for key, value in cleaned_extras.items():
            scope.set_extra(key, value)
        if cleaned_fingerprint is not None:
            scope.fingerprint = cleaned_fingerprint
        _capture_exception(exc)


def capture_exception_for_status(exc: Exception, *, status_code: int) -> None:
    if status_code < 500:
        return
    _capture_exception(exc)


def _clean_tags(values: Mapping[str, object] | None) -> dict[str, str]:
    cleaned: dict[str, str] = {}
    if values is None:
        return cleaned
    for key, value in values.items():
        if value is None:
            continue
        cleaned[key] = str(value)
    return cleaned


def _clean_scope_payload(values: Mapping[str, Any] | None) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    if values is None:
        return cleaned
    for key, value in values.items():
        if value is None:
            continue
        cleaned[key] = value
    return cleaned


def _clean_fingerprint(values: Sequence[object] | None) -> list[str] | None:
    if values is None:
        return None
    cleaned = [str(value) for value in values if value is not None and str(value) != ""]
    return cleaned or None


def _clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _clean_sample_rate(value: str | None) -> float | None:
    cleaned = _clean_optional(value)
    if cleaned is None:
        return None
    try:
        sample_rate = float(cleaned)
    except ValueError:
        return None
    if 0.0 <= sample_rate <= 1.0:
        return sample_rate
    return None


def _clean_bool(value: str | None) -> bool:
    cleaned = _clean_optional(value)
    if cleaned is None:
        return False
    normalized = cleaned.lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    return False


def _dotenv_bootstrap_env() -> Mapping[str, str | None]:
    return DotEnvSettingsSource(ObservabilitySettings).env_vars


def _bootstrap_env_value(name: str, dotenv_env: Mapping[str, str | None]) -> str | None:
    process_value = _case_insensitive_process_env_value(name)
    if process_value is not None:
        return process_value
    return dotenv_env.get(name.lower())


def _case_insensitive_process_env_value(name: str) -> str | None:
    lowered_name = name.lower()
    matched_value: str | None = None
    for env_name, env_value in os.environ.items():
        if env_name.lower() == lowered_name:
            matched_value = env_value
    return matched_value


__all__ = [
    "capture_exception",
    "capture_exception_for_status",
    "configure_sentry_sdk",
    "configure_sentry_sdk_from_env",
]
