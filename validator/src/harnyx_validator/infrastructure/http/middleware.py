from __future__ import annotations

import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import unquote
from uuid import uuid4

from fastapi import Request
from fastapi.responses import JSONResponse

from harnyx_validator.infrastructure.observability.sentry import capture_exception

logger = logging.getLogger("harnyx_validator.http")
_LOW_NOISE_PROBE_PATHS = frozenset({"/healthz", "/readyz"})
_OMIT_BODY_PATHS = frozenset({"/v1/tools/execute"})
_REDACTED_BODY_EXACT_PATHS = frozenset({"/v1/tools/images"})
_REQUEST_ID_SCOPE_KEY = "harnyx_request_id"
_UNMATCHED_ROUTE = "<unmatched>"
_REQUEST_ID_RE = re.compile(
    r"^(?:[0-9a-fA-F]{32}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$"
)
_ENDPOINT_ASSIGNMENTS_PATH_RE = re.compile(r"(?:^|/)validator/endpoint-assignments(?:/|$)", re.IGNORECASE)


def _resolve_request_id(header_value: str | None) -> str:
    if header_value is not None and _REQUEST_ID_RE.fullmatch(header_value):
        return header_value
    return uuid4().hex


def _resolve_route_path(request: Request) -> tuple[str, bool]:
    route = request.scope.get("route")
    raw_route_path = getattr(route, "path", None)
    if route is not None and isinstance(raw_route_path, str) and raw_route_path.startswith("/"):
        return raw_route_path, False
    return _UNMATCHED_ROUTE, True


def _omit_body_for_path(path: str) -> bool:
    return path.rstrip("/") in _OMIT_BODY_PATHS


def _is_endpoint_assignments_path(path: str) -> bool:
    candidates = (re.sub(r"/{2,}", "/", path).rstrip("/"), re.sub(r"/{2,}", "/", unquote(path)).rstrip("/"))
    return any(_ENDPOINT_ASSIGNMENTS_PATH_RE.search(candidate) is not None for candidate in candidates)


def _redact_body_for_path(path: str) -> bool:
    if _is_endpoint_assignments_path(path):
        return True
    candidates = (re.sub(r"/{2,}", "/", path).rstrip("/"), re.sub(r"/{2,}", "/", unquote(path)).rstrip("/"))
    return any(candidate in _REDACTED_BODY_EXACT_PATHS for candidate in candidates)


async def request_logging_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Any]],
) -> Any:
    request_id = _resolve_request_id(request.headers.get("x-request-id"))
    request.state.request_id = request_id
    request.scope[_REQUEST_ID_SCOPE_KEY] = request_id
    raw_path = request.url.path
    is_low_noise_probe = raw_path in _LOW_NOISE_PROBE_PATHS
    omit_body = _omit_body_for_path(raw_path)
    redact_body = _redact_body_for_path(raw_path)
    body_bytes = b"" if (omit_body or redact_body) else await request.body()

    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        route_path, is_unmatched = _resolve_route_path(request)
        is_sensitive = redact_body or omit_body or is_unmatched or _redact_body_for_path(route_path)
        if is_sensitive:
            capture_exception(exc)
            logger.error(
                "request_failed",
                extra={
                    "data": {
                        "request_id": request_id,
                        "request_line": f"{request.method} {route_path}",
                        "method": request.method,
                        "path": route_path,
                        "status_code": 500,
                        "error_class": type(exc).__name__,
                    },
                },
            )
            # Return a sanitized 500 at the HTTP boundary so Uvicorn does not log
            # raw tracebacks that could contain customer prompts or answers.
            response = JSONResponse(
                status_code=500,
                content={"detail": "Internal Server Error"},
                headers={"Cache-Control": "no-store", "x-request-id": request_id},
            )
        else:
            logger.exception(
                "request_failed",
                extra={
                    "data": {
                        "request_id": request_id,
                        "request_line": _format_request_line(request),
                        "method": request.method,
                        "path": route_path,
                        "query_params": list(request.query_params.multi_items()),
                    },
                },
            )
            raise

    duration = time.perf_counter() - start
    status_code = response.status_code
    route_path, is_unmatched = _resolve_route_path(request)
    is_sensitive = redact_body or omit_body or is_unmatched or _redact_body_for_path(route_path)
    completion_log_level = logging.DEBUG if (is_low_noise_probe and status_code < 400) else logging.INFO
    if is_sensitive:
        completion_data: dict[str, Any] = {
            "request_id": request_id,
            "request_line": f"{request.method} {route_path}",
            "method": request.method,
            "path": route_path,
            "status_code": status_code,
            "duration_ms": round(duration * 1000, 2),
        }
    else:
        completion_data = {
            "request_id": request_id,
            "request_line": _format_request_line(request),
            "method": request.method,
            "path": raw_path,
            "query_params": list(request.query_params.multi_items()),
            "status_code": status_code,
            "duration_ms": round(duration * 1000, 2),
        }
    if status_code >= 400 and not omit_body:
        completion_data["body"] = "<redacted>" if is_sensitive else _truncate_body(body_bytes)

    logger.log(
        completion_log_level,
        "request_completed",
        extra={"data": completion_data},
    )
    if _is_endpoint_assignments_path(raw_path) or _is_endpoint_assignments_path(route_path):
        response.headers["Cache-Control"] = "no-store"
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
