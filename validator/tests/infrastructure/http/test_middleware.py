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


def test_validator_middleware_redacts_endpoint_assignments_and_rejects_untrusted_request_ids(
    caplog,
    monkeypatch,
) -> None:
    import json

    from harnyx_commons.observability.logging import ExtrasFormatter

    app = FastAPI()
    app.middleware("http")(request_logging_middleware)

    sentinels = (
        "VAL-HTTP-BODY-1",
        "VAL-HTTP-QKEY-2",
        "VAL-HTTP-QVAL-3",
        "VAL-HTTP-PATHSEG-4",
        "VAL-HTTP-EXC-5",
        "VAL-HTTP-REQID-6",
    )

    @app.post("/validator/endpoint-assignments/{assignment_id}/callback")
    async def explode(assignment_id: str) -> dict[str, bool]:
        _ = assignment_id
        raise RuntimeError(f"leaked {sentinels[4]}")

    cleanup = _capture_http_logs(caplog, logging.INFO)
    try:
        # raise_server_exceptions=True verifies sensitive 500s do not rethrow to Uvicorn.
        client = TestClient(app, raise_server_exceptions=True)
        response = client.post(
            f"/validator/endpoint-assignments/{sentinels[3]}/callback",
            params={sentinels[1]: sentinels[2]},
            headers={"x-request-id": sentinels[5]},
            json={"answer": sentinels[0]},
        )
    finally:
        cleanup()

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal Server Error"}
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["x-request-id"] != sentinels[5]
    assert len(response.headers["x-request-id"]) == 32

    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    formatter = ExtrasFormatter("%(message)s")
    records = [record for record in caplog.records if record.name == "harnyx_validator.http"]
    assert [record.msg for record in records] == ["request_failed", "request_completed"]
    serialized = "\n".join(formatter.format(record) for record in records)
    for sentinel in sentinels:
        assert sentinel not in serialized

    failed_json, completed_json = [json.loads(formatter.format(record)) for record in records]
    assert "exception" not in failed_json
    assert failed_json["data"]["path"] == "/validator/endpoint-assignments/{assignment_id}/callback"
    assert failed_json["data"]["request_line"] == "POST /validator/endpoint-assignments/{assignment_id}/callback"
    assert failed_json["data"]["error_class"] == "RuntimeError"
    assert "query_params" not in failed_json["data"]
    assert completed_json["data"]["path"] == "/validator/endpoint-assignments/{assignment_id}/callback"
    assert completed_json["data"]["request_line"] == "POST /validator/endpoint-assignments/{assignment_id}/callback"
    assert completed_json["data"]["body"] == "<redacted>"
    assert "query_params" not in completed_json["data"]


def test_validator_middleware_unmatched_routes_404_and_500_log_unmatched_without_query_or_rethrow(
    caplog,
    monkeypatch,
) -> None:
    import json

    from harnyx_commons.observability.logging import ExtrasFormatter

    sentinels = (
        "VAL-UNMATCHED-PATH-1",
        "VAL-UNMATCHED-QKEY-2",
        "VAL-UNMATCHED-QVAL-3",
        "VAL-UNMATCHED-BODY-4",
        "VAL-UNMATCHED-EXC-5",
    )

    # 1. Unmatched 404
    app_404 = FastAPI()
    app_404.middleware("http")(request_logging_middleware)

    # 2. Unmatched pre-route 500
    app_500 = FastAPI()

    @app_500.middleware("http")
    async def explode_before_match(request, call_next):
        _ = (request, call_next)
        raise RuntimeError(f"pre-route boom {sentinels[4]}")

    app_500.middleware("http")(request_logging_middleware)

    cleanup = _capture_http_logs(caplog, logging.INFO)
    try:
        resp_404 = TestClient(app_404, raise_server_exceptions=True).post(
            f"/unknown/{sentinels[0]}",
            params={sentinels[1]: sentinels[2]},
            json={"prompt": sentinels[3]},
        )
        resp_500 = TestClient(app_500, raise_server_exceptions=True).post(
            f"/unknown/{sentinels[0]}",
            params={sentinels[1]: sentinels[2]},
            json={"prompt": sentinels[3]},
        )
    finally:
        cleanup()

    assert resp_404.status_code == 404
    assert resp_500.status_code == 500
    assert resp_500.json() == {"detail": "Internal Server Error"}

    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    formatter = ExtrasFormatter("%(message)s")
    records = [record for record in caplog.records if record.name == "harnyx_validator.http"]
    assert len(records) == 3  # 404 completed + 500 failed + 500 completed
    serialized = "\n".join(formatter.format(record) for record in records)
    for sentinel in sentinels:
        assert sentinel not in serialized
    for record in records:
        parsed = json.loads(formatter.format(record))
        assert parsed["data"]["path"] == "<unmatched>"
        assert parsed["data"]["request_line"] == "POST <unmatched>"
        assert "query_params" not in parsed["data"]
        assert "exception" not in parsed
