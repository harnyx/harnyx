from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from harnyx_validator.infrastructure.http.middleware import request_logging_middleware


def _capture_http_logs(caplog, level: int):
    target_logger = logging.getLogger("harnyx_validator.http")
    original_propagate = target_logger.propagate
    target_logger.propagate = False
    target_logger.addHandler(caplog.handler)
    target_logger.setLevel(level)
    caplog.set_level(level)

    def cleanup() -> None:
        target_logger.removeHandler(caplog.handler)
        target_logger.propagate = original_propagate

    return cleanup


def test_request_logging_middleware_emits_single_completion_without_body_on_success(caplog) -> None:
    app = FastAPI()
    app.middleware("http")(request_logging_middleware)

    @app.post("/miner-task-batches/batch-123")
    async def batch_endpoint() -> dict[str, bool]:
        return {"ok": True}

    cleanup = _capture_http_logs(caplog, logging.INFO)
    try:
        client = TestClient(app)
        response = client.post(
            "/miner-task-batches/batch-123",
            params=[("q", "1"), ("q", "2")],
            content="y" * 2000,
        )
    finally:
        cleanup()

    assert response.status_code == 200

    records = [record for record in caplog.records if record.name == "harnyx_validator.http"]
    assert [record.msg for record in records] == ["request_completed"]
    completed = records[0]
    assert completed.levelno == logging.INFO
    assert completed.data["request_id"]
    assert completed.data["method"] == "POST"
    assert completed.data["path"] == "/miner-task-batches/batch-123"
    assert completed.data["query_params"] == [("q", "1"), ("q", "2")]
    assert completed.data["request_line"] == "POST /miner-task-batches/batch-123?q=1&q=2"
    assert completed.data["status_code"] == 200
    assert isinstance(completed.data["duration_ms"], float)
    assert "body" not in completed.data


def test_request_logging_middleware_includes_truncated_body_on_error_except_tools_execute(caplog) -> None:
    app = FastAPI()
    app.middleware("http")(request_logging_middleware)

    @app.post("/rpc")
    async def failing_rpc() -> dict[str, bool]:
        raise HTTPException(status_code=400, detail="bad request")

    @app.post("/v1/tools/execute")
    async def failing_tool_execute() -> dict[str, bool]:
        raise HTTPException(status_code=400, detail="tool execution failed")

    cleanup = _capture_http_logs(caplog, logging.INFO)
    try:
        client = TestClient(app)
        rpc_response = client.post("/rpc", content="y" * 2000)
        tool_response = client.post("/v1/tools/execute", content='{"messages":[{"content":"secret"}]}')
    finally:
        cleanup()

    assert rpc_response.status_code == 400
    assert tool_response.status_code == 400

    records = [record for record in caplog.records if record.name == "harnyx_validator.http"]
    assert [record.msg for record in records] == ["request_completed", "request_completed"]

    rpc_log, tool_log = records
    assert rpc_log.data["status_code"] == 400
    assert rpc_log.data["body"].startswith("y" * 1024)
    assert rpc_log.data["body"].endswith("... (truncated)")

    assert tool_log.data["path"] == "/v1/tools/execute"
    assert tool_log.data["status_code"] == 400
    assert "body" not in tool_log.data


def test_request_logging_middleware_downgrades_healthy_probe_paths_to_debug(caplog) -> None:
    app = FastAPI()
    app.middleware("http")(request_logging_middleware)

    @app.get("/healthz")
    async def healthz() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/readyz")
    async def readyz() -> dict[str, bool]:
        raise HTTPException(status_code=503, detail="not ready")

    cleanup = _capture_http_logs(caplog, logging.DEBUG)
    try:
        client = TestClient(app)
        health_response = client.get("/healthz")
        ready_response = client.get("/readyz")
    finally:
        cleanup()

    assert health_response.status_code == 200
    assert ready_response.status_code == 503

    records = [record for record in caplog.records if record.name == "harnyx_validator.http"]
    assert [record.msg for record in records] == ["request_completed", "request_completed"]

    health_log, ready_log = records
    assert health_log.levelno == logging.DEBUG
    assert health_log.data["path"] == "/healthz"
    assert health_log.data["status_code"] == 200
    assert "body" not in health_log.data

    assert ready_log.levelno == logging.INFO
    assert ready_log.data["path"] == "/readyz"
    assert ready_log.data["status_code"] == 503
