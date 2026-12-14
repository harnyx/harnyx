"""Allowlisted, private-text-free structured error log fields."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Literal, Protocol, get_args, runtime_checkable

from pydantic import ValidationError
from pydantic_core.core_schema import ErrorType

RpcDiagnosticCode = Literal[
    "parse_error",
    "invalid_request",
    "method_not_found",
    "invalid_params",
    "server_overloaded",
    "timeout",
    "disk_full_enospc",
    "permission_denied",
    "not_a_directory",
    "is_a_directory",
    "too_many_open_files",
    "read_only_filesystem",
    "directory_not_empty",
    "not_found",
    "thread_not_loaded",
    "rate_limited",
    "service_unavailable",
    "connection_closed",
    "unrecognized_rpc_error",
]

KNOWN_RPC_METHODS: frozenset[str] = frozenset(
    {
        "initialize",
        "fs/createDirectory",
        "fs/getMetadata",
        "fs/readDirectory",
        "fs/readFile",
        "fs/writeFile",
        "fs/remove",
        "thread/start",
        "thread/resume",
        "thread/list",
        "thread/loaded/list",
        "thread/read",
        "thread/delete",
        "thread/inject_items",
        "thread/turns/list",
        "thread/unsubscribe",
        "thread/archive",
        "thread/unarchive",
        "thread/rollback",
        "turn/start",
        "turn/interrupt",
        "turn/steer",
        "model/list",
        "account/read",
        "config/read",
    }
)

_ALLOWED_RPC_DIAGNOSTICS: frozenset[str] = frozenset(get_args(RpcDiagnosticCode))
_BUILTIN_VALIDATION_ERROR_TYPES: frozenset[str] = frozenset(get_args(ErrorType))
_MAX_CAUSE_DEPTH = 4
_MAX_VALIDATION_ERROR_TYPES = 8

_JSON_RPC_PROTOCOL_DIAGNOSTICS: Mapping[int, RpcDiagnosticCode] = {
    -32700: "parse_error",
    -32600: "invalid_request",
    -32601: "method_not_found",
    -32602: "invalid_params",
    -32001: "server_overloaded",
}

_ERRNO_PATTERNS: tuple[tuple[re.Pattern[str], RpcDiagnosticCode], ...] = (
    (re.compile(r"\bos error 28\b"), "disk_full_enospc"),
    (re.compile(r"\bos error 13\b"), "permission_denied"),
    (re.compile(r"\bos error 20\b"), "not_a_directory"),
    (re.compile(r"\bos error 21\b"), "is_a_directory"),
    (re.compile(r"\bos error 24\b"), "too_many_open_files"),
    (re.compile(r"\bos error 30\b"), "read_only_filesystem"),
    (re.compile(r"\bos error 39\b"), "directory_not_empty"),
    (re.compile(r"\bos error 2\b"), "not_found"),
)

_MESSAGE_PHRASES: tuple[tuple[str, RpcDiagnosticCode], ...] = (
    ("no space left on device", "disk_full_enospc"),
    ("not a directory", "not_a_directory"),
    ("is a directory", "is_a_directory"),
    ("thread not loaded", "thread_not_loaded"),
    ("permission denied", "permission_denied"),
    ("server overloaded", "server_overloaded"),
    ("overloaded", "server_overloaded"),
    ("rate limit", "rate_limited"),
    ("service unavailable", "service_unavailable"),
    ("timed out", "timeout"),
    ("connection closed", "connection_closed"),
    ("not found", "not_found"),
    ("no such file", "not_found"),
)


@runtime_checkable
class SafeLogFieldsProvider(Protocol):
    def safe_log_fields(self) -> Mapping[str, object]: ...


def validate_rpc_method(method: str | None) -> str | None:
    if isinstance(method, str) and method in KNOWN_RPC_METHODS:
        return method
    return None


def classify_rpc_error_diagnostic(code: int | None, message: str | None) -> RpcDiagnosticCode:
    if code is not None and not isinstance(code, bool):
        protocol_diagnostic = _JSON_RPC_PROTOCOL_DIAGNOSTICS.get(code)
        if protocol_diagnostic is not None:
            return protocol_diagnostic
    if not isinstance(message, str) or not message:
        return "unrecognized_rpc_error"
    lowered = message.lower()
    for pattern, diagnostic in _ERRNO_PATTERNS:
        if pattern.search(lowered) is not None:
            return diagnostic
    for phrase, diagnostic in _MESSAGE_PHRASES:
        if phrase in lowered:
            return diagnostic
    return "unrecognized_rpc_error"


def _filter_safe_log_fields(raw_fields: Mapping[str, object]) -> dict[str, object]:
    filtered: dict[str, object] = {}
    rpc_code = raw_fields.get("rpc_code")
    if isinstance(rpc_code, int) and not isinstance(rpc_code, bool):
        filtered["rpc_code"] = rpc_code
    rpc_method = raw_fields.get("rpc_method")
    if isinstance(rpc_method, str):
        validated_method = validate_rpc_method(rpc_method)
        if validated_method is not None:
            filtered["rpc_method"] = validated_method
    rpc_diagnostic = raw_fields.get("rpc_diagnostic")
    if isinstance(rpc_diagnostic, str) and rpc_diagnostic in _ALLOWED_RPC_DIAGNOSTICS:
        filtered["rpc_diagnostic"] = rpc_diagnostic
    return filtered


def _validation_error_summary(exc: ValidationError) -> dict[str, object]:
    errors = exc.errors(include_url=False, include_context=False, include_input=False)
    error_types: list[str] = []
    seen: set[str] = set()
    for item in errors:
        raw_type = item.get("type")
        error_type = (
            raw_type
            if isinstance(raw_type, str) and raw_type in _BUILTIN_VALIDATION_ERROR_TYPES
            else "custom_validation_error"
        )
        if error_type not in seen:
            seen.add(error_type)
            error_types.append(error_type)
            if len(error_types) >= _MAX_VALIDATION_ERROR_TYPES:
                break
    return {
        "validation_error_count": len(errors),
        "validation_error_types": error_types,
    }


def extract_safe_error_log_fields(
    exc: BaseException,
    *,
    include_validation_summary: bool = False,
) -> dict[str, object]:
    visited: set[int] = set()
    current: BaseException | None = exc
    depth = 0
    validation_error: ValidationError | None = None

    while current is not None and depth <= _MAX_CAUSE_DEPTH:
        obj_id = id(current)
        if obj_id in visited:
            break
        visited.add(obj_id)

        if isinstance(current, SafeLogFieldsProvider):
            return _filter_safe_log_fields(current.safe_log_fields())
        if include_validation_summary and validation_error is None and isinstance(current, ValidationError):
            validation_error = current

        current = current.__cause__
        depth += 1

    if validation_error is not None:
        return _validation_error_summary(validation_error)
    return {}


__all__ = [
    "KNOWN_RPC_METHODS",
    "RpcDiagnosticCode",
    "SafeLogFieldsProvider",
    "classify_rpc_error_diagnostic",
    "extract_safe_error_log_fields",
    "validate_rpc_method",
]
