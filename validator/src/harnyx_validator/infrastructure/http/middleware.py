from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

from fastapi import Request

logger = logging.getLogger("harnyx_validator.http")
_LOW_NOISE_PROBE_PATHS = frozenset({"/healthz", "/readyz"})
_OMIT_BODY_PATHS = frozenset({"/v1/tools/execute"})
_REDACTED_BODY_EXACT_PATHS = frozenset({"/v1/tools/images"})
_REQUEST_ID_SCOPE_KEY = "harnyx_request_id"


def _omit_body_for_path(path: str) -> bool:
    return path.rstrip("/") in _OMIT_BODY_PATHS


def _redact_body_for_path(path: str) -> bool:
    return "/validator/endpoint-assignments" in path or path.rstrip("/") in _REDACTED_BODY_EXACT_PATHS


async def request_logging_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Any]],
) -> Any:
    request_id = request.headers.get("x-request-id", uuid4().hex)
    request.state.request_id = request_id
    request.scope[_REQUEST_ID_SCOPE_KEY] = request_id
    path = request.url.path
    is_low_noise_probe = path in _LOW_NOISE_PROBE_PATHS
    request_line = _format_request_line(request)
    query_params = list(request.query_params.multi_items())
    omit_body = _omit_body_for_path(path)
    redact_body = _redact_body_for_path(path)
    body_bytes = b"" if (omit_body or redact_body) else await request.body()

    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "request_failed",
            extra={
                "data": {
                    "request_id": request_id,
                    "request_line": request_line,
                    "method": request.method,
                    "path": path,
                    "query_params": query_params,
                },
            },
        )
        raise

    duration = time.perf_counter() - start
    status_code = response.status_code
    completion_log_level = logging.DEBUG if (is_low_noise_probe and status_code < 400) else logging.INFO
    completion_data: dict[str, Any] = {
        "request_id": request_id,
        "request_line": request_line,
        "method": request.method,
        "path": path,
        "query_params": query_params,
        "status_code": status_code,
        "duration_ms": round(duration * 1000, 2),
    }
    if status_code >= 400 and not omit_body:
        completion_data["body"] = "<redacted>" if redact_body else _truncate_body(body_bytes)

    logger.log(
        completion_log_level,
        "request_completed",
        extra={"data": completion_data},
    )
    return response


def _format_request_line(request: Request) -> str:
    query = request.url.query
    if query:
        return f"{request.method} {request.url.path}?{query}"
    return f"{request.method} {request.url.path}"


def _truncate_body(body: bytes, limit: int = 1024) -> str:
    try:
        text = body.decode("utf-8")
        if len(text) <= limit:
            return text
        return text[:limit] + "... (truncated)"
    except UnicodeDecodeError:
        return f"<binary data: {len(body)} bytes>"


__all__ = ["request_logging_middleware"]
