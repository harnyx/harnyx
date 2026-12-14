"""Protect allowlisted RPC diagnostic classification and safe error-field extraction."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from harnyx_commons.observability.error_fields import (
    classify_rpc_error_diagnostic,
    extract_safe_error_log_fields,
    validate_rpc_method,
)


class _StrictPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: str
    count: int


class _ProviderError(RuntimeError):
    def __init__(self, message: str, fields: Mapping[str, object]) -> None:
        super().__init__(message)
        self._fields = fields

    def safe_log_fields(self) -> Mapping[str, object]:
        return self._fields


@pytest.mark.parametrize(
    ("code", "message", "expected"),
    [
        (-32700, "No space left on device (os error 28)", "parse_error"),
        (-32600, "thread not loaded: private-thread-id", "invalid_request"),
        (-32601, "No such file or directory (os error 2)", "method_not_found"),
        (-32602, "Permission denied (os error 13)", "invalid_params"),
        (-32001, "Server overloaded; retry later.", "server_overloaded"),
    ],
)
def test_json_rpc_protocol_codes_take_precedence_over_message_text(
    code: int,
    message: str,
    expected: str,
) -> None:
    assert classify_rpc_error_diagnostic(code, message) == expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Failed to create dir: No space left on device (os error 28)", "disk_full_enospc"),
        ("Permission denied (os error 13)", "permission_denied"),
        ("Not a directory (os error 20)", "not_a_directory"),
        ("Is a directory (os error 21)", "is_a_directory"),
        ("Too many open files (os error 24)", "too_many_open_files"),
        ("Read-only file system (os error 30)", "read_only_filesystem"),
        ("Directory not empty (os error 39)", "directory_not_empty"),
        ("No such file or directory (os error 2)", "not_found"),
        ("not found while reading path (os error 20)", "not_a_directory"),
    ],
)
def test_whole_word_errno_patterns_classify_without_prefix_collisions(
    message: str,
    expected: str,
) -> None:
    assert classify_rpc_error_diagnostic(-32603, message) == expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("No space left on device while writing checkpoint", "disk_full_enospc"),
        ("Path is not a directory and not found", "not_a_directory"),
        ("Target is a directory; no such file", "is_a_directory"),
        ("Thread not loaded and not found", "thread_not_loaded"),
        ("Permission denied for private resource", "permission_denied"),
        ("Server overloaded; retry later.", "server_overloaded"),
        ("Backend overloaded under load", "server_overloaded"),
        ("Upstream rate limit exceeded", "rate_limited"),
        ("Backend service unavailable", "service_unavailable"),
        ("Request timed out waiting for worker", "timeout"),
        ("Upstream connection closed unexpectedly", "connection_closed"),
        ("Rollout not found", "not_found"),
        ("No such file at candidate path", "not_found"),
    ],
)
def test_specific_phrases_take_precedence_over_generic_not_found(
    message: str,
    expected: str,
) -> None:
    assert classify_rpc_error_diagnostic(-32603, message) == expected


@pytest.mark.parametrize(
    "message",
    [
        None,
        "",
        "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig",
        "Set-Cookie: session=super-secret-cookie; HttpOnly",
        "Contact operator@example.com with private-answer-fragment-42",
        "unexpected backend failure with os error 200",
    ],
)
def test_unrecognized_rpc_messages_emit_only_generic_diagnostic(message: str | None) -> None:
    diagnostic = classify_rpc_error_diagnostic(-32603, message)
    assert diagnostic == "unrecognized_rpc_error"


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("fs/createDirectory", "fs/createDirectory"),
        ("fs/readFile", "fs/readFile"),
        ("fs/writeFile", "fs/writeFile"),
        ("thread/start", "thread/start"),
        ("thread/loaded/list", "thread/loaded/list"),
        ("thread/inject_items", "thread/inject_items"),
        ("thread/turns/list", "thread/turns/list"),
        ("turn/start", "turn/start"),
        ("model/list", "model/list"),
        (None, None),
        ("", None),
        ("sample-private-answer", None),
        ("custom/unknownMethod", None),
        ("a.b_c-1/2", None),
        ("a" * 64, None),
        ("a" * 65, None),
        ("fs/readFile\n", None),
        ("fs/read File", None),
        ("fs/read?secret=1", None),
    ],
)
def test_validate_rpc_method_enforces_strict_allowlist(method: str | None, expected: str | None) -> None:
    assert validate_rpc_method(method) == expected


def test_extract_safe_error_log_fields_walks_bounded_cause_chain_and_survives_cycles() -> None:
    root = _ProviderError(
        "private message",
        {"rpc_code": -32603, "rpc_method": "fs/writeFile", "rpc_diagnostic": "disk_full_enospc"},
    )
    depth4: BaseException = root
    for index in range(4):
        wrapper = RuntimeError(f"wrap-{index}")
        wrapper.__cause__ = depth4
        depth4 = wrapper

    assert extract_safe_error_log_fields(depth4) == {
        "rpc_code": -32603,
        "rpc_method": "fs/writeFile",
        "rpc_diagnostic": "disk_full_enospc",
    }

    too_deep = RuntimeError("wrap-4")
    too_deep.__cause__ = depth4
    assert extract_safe_error_log_fields(too_deep) == {}

    first = RuntimeError("cycle-a")
    second = RuntimeError("cycle-b")
    first.__cause__ = second
    second.__cause__ = first
    assert extract_safe_error_log_fields(first) == {}

    self_cycle = RuntimeError("self-cycle")
    self_cycle.__cause__ = self_cycle
    assert extract_safe_error_log_fields(self_cycle) == {}


def test_extract_validation_summary_omits_raw_input_context_and_urls() -> None:
    private_answer = "SYNTHETIC_PRIVATE_ANSWER_CANARY_98765"
    with pytest.raises(ValidationError) as exc_info:
        _StrictPayload.model_validate({"answer": 123, "count": private_answer, "extra_field": private_answer})

    assert extract_safe_error_log_fields(exc_info.value) == {}

    summary = extract_safe_error_log_fields(exc_info.value, include_validation_summary=True)
    assert summary == {
        "validation_error_count": 3,
        "validation_error_types": ["string_type", "int_type", "extra_forbidden"],
    }
    assert private_answer not in repr(summary)
    assert "pydantic.dev" not in repr(summary)


def test_extract_safe_error_log_fields_filters_unknown_keys_and_unlisted_diagnostics() -> None:
    provider = _ProviderError(
        "synthetic secret",
        {
            "cookie": "secret=1",
            "rpc_code": -32000,
            "rpc_diagnostic": "arbitrary_unlisted",
            "rpc_method": "fs/writeFile",
        },
    )

    assert extract_safe_error_log_fields(provider) == {
        "rpc_code": -32000,
        "rpc_method": "fs/writeFile",
    }

    bad_types = _ProviderError(
        "bad value types",
        {
            "rpc_code": True,
            "rpc_method": "invalid method\n",
            "rpc_diagnostic": 123,
            "extra": "nope",
        },
    )
    assert extract_safe_error_log_fields(bad_types) == {}

    unknown_method = _ProviderError(
        "unknown method leak attempt",
        {
            "cookie": "secret=1",
            "rpc_diagnostic": "unlisted",
            "rpc_method": "sample-private-answer",
        },
    )
    assert extract_safe_error_log_fields(unknown_method) == {}

    custom_unknown_method = _ProviderError(
        "valid-looking unknown method",
        {
            "rpc_code": -32601,
            "rpc_method": "custom/unknownMethod",
            "rpc_diagnostic": "method_not_found",
        },
    )
    assert extract_safe_error_log_fields(custom_unknown_method) == {
        "rpc_code": -32601,
        "rpc_diagnostic": "method_not_found",
    }


def test_extract_validation_summary_replaces_custom_error_types_with_fixed_fallback() -> None:
    class _CustomValidatedPayload(BaseModel):
        value: str

        @field_validator("value")
        @classmethod
        def _reject(cls, value: str) -> str:
            raise PydanticCustomError("sample-private-answer", "rejected {value}", {"value": value})

    with pytest.raises(ValidationError) as exc_info:
        _CustomValidatedPayload.model_validate({"value": "hidden-value"})

    summary = extract_safe_error_log_fields(exc_info.value, include_validation_summary=True)
    assert summary == {
        "validation_error_count": 1,
        "validation_error_types": ["custom_validation_error"],
    }
    assert "sample-private-answer" not in repr(summary)
    assert "hidden-value" not in repr(summary)
