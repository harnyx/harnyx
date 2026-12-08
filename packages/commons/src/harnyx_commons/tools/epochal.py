"""Direct and US-Lambda-proxied Epochal Live Search and Live Fetch adapter."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import time
from collections.abc import Mapping
from contextlib import closing
from typing import Any, Literal

import httpx
from botocore.config import Config
from botocore.credentials import ContainerProvider
from botocore.exceptions import BotoCoreError, ClientError
from botocore.session import get_session
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from harnyx_commons.config.external_client import ExternalClientRetrySettings
from harnyx_commons.errors import ToolProviderError, ToolProviderFailureCode, ToolResponseTooLargeError
from harnyx_commons.json_types import JsonObject
from harnyx_commons.llm.pricing import price_epochal_fetch, price_epochal_search
from harnyx_commons.llm.retry_utils import RetryPolicy, backoff_ms
from harnyx_commons.platform_tool_proxy import platform_tool_proxy_effective_provider_timeout_seconds
from harnyx_commons.tools.provider_billing import (
    ProviderBillingMetadata,
    ProviderBillingSource,
    SearchProviderResult,
)
from harnyx_commons.tools.search_http import HttpErrorDecision, JsonSearchProviderClient, _retry_delay_seconds
from harnyx_commons.tools.search_models import (
    FetchPageRequest,
    FetchPageResponse,
    FetchPageResult,
    SearchWebResult,
    SearchWebSearchRequest,
    SearchWebSearchResponse,
)
from harnyx_miner_sdk.tools.search_provider_extra import EpochalFetchExtra, EpochalSearchExtra

_RETRYABLE_EPOCHAL_STATUSES = frozenset({429, 500, 503, 504})
_LAMBDA_ARN_RE = re.compile(r"^arn:aws[a-z-]*:lambda:([a-z0-9-]+):\d{12}:function:[^\s:]+(?::[^\s:]+)?$")


class _RedactedPayloadStream(io.BytesIO):
    """BytesIO wrapper whose repr/str never expose the embedded miner API key in botocore DEBUG logs."""

    def __repr__(self) -> str:
        return "<redacted epochal proxy payload>"

    def __str__(self) -> str:
        return "<redacted epochal proxy payload>"


class _LambdaHttpResponseEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    # Fail closed on non-standard HTTP status codes (e.g. 600-999) without retrying.
    status_code: int = Field(ge=100, le=599)
    body: str
    headers: dict[str, str]


class _LambdaTransportErrorEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    transport_error: str = Field(min_length=1)
    uncertain: bool


class _LambdaResponseTooLargeEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    response_too_large: bool
    limit: int = Field(ge=1)

    @field_validator("response_too_large")
    @classmethod
    def _require_literal_true(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError("response_too_large must be literal JSON true")
        return value


_LambdaProxyEnvelope = (
    _LambdaHttpResponseEnvelope | _LambdaTransportErrorEnvelope | _LambdaResponseTooLargeEnvelope
)
_LAMBDA_PROXY_ENVELOPE_ADAPTER: TypeAdapter[_LambdaProxyEnvelope] = TypeAdapter(_LambdaProxyEnvelope)


class _EpochalSearchResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    url: str = Field(min_length=1)
    title: str | None = None
    snippet: str | None = None
    text: str | None = None


class _EpochalSearchResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    request_id: str | None = None
    results: list[_EpochalSearchResult]


class _EpochalPageError(BaseModel):
    model_config = ConfigDict(extra="ignore")
    http_status_code: int | None = None
    message: str | None = None


class _EpochalFetchResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    request_id: str | None = None
    status: Literal["success", "error"]
    page_error: _EpochalPageError | None = None
    url: str = Field(min_length=1)
    final_url: str | None = None
    title: str | None = None
    content: str | None = None
    truncated: bool | None = None


def _epochal_error_type(body: bytes) -> str | None:
    try:
        raw = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    error = raw.get("error")
    if not isinstance(error, dict):
        return None
    error_type = error.get("type")
    return error_type if isinstance(error_type, str) and error_type.strip() else None


def _classify_epochal_error(response: httpx.Response, body: bytes) -> HttpErrorDecision:
    status = response.status_code
    error_type = _epochal_error_type(body)
    if status == 401 or (status == 403 and error_type != "url_not_allowed"):
        failure_code = ToolProviderFailureCode.AUTHENTICATION_FAILED
    else:
        failure_code = ToolProviderFailureCode.PROVIDER_FAILED
    return HttpErrorDecision(
        retryable=status in _RETRYABLE_EPOCHAL_STATUSES,
        error=ToolProviderError(
            "tool provider failed",
            failure_code=failure_code,
            provider="epochal",
            http_status=status,
        ),
    )


def _lambda_region_from_arn(arn: str) -> str:
    match = _LAMBDA_ARN_RE.match(arn.strip())
    if match is None:
        raise ValueError("proxy_lambda_arn must be a valid AWS Lambda function ARN")
    return match.group(1)


def _create_lambda_client(*, region_name: str, read_timeout: int) -> Any:
    """Create a botocore Lambda client preferring EKS Pod Identity over static Bedrock env keys."""
    config = Config(connect_timeout=5, read_timeout=read_timeout, retries={"total_max_attempts": 1})
    session = get_session()
    # Platform pods also carry static AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY for Bedrock.
    # On EKS, explicitly resolve Pod Identity via ContainerProvider so static Bedrock keys
    # never hijack Lambda invocation credentials.
    credentials = ContainerProvider().load()
    if credentials is not None:
        frozen = credentials.get_frozen_credentials()
        return session.create_client(
            "lambda",
            region_name=region_name,
            aws_access_key_id=frozen.access_key,
            aws_secret_access_key=frozen.secret_key,
            aws_session_token=frozen.token,
            config=config,
        )
    return session.create_client("lambda", region_name=region_name, config=config)


class _LambdaEpochalTransport:
    """Invoke the US-region IAM-authenticated Epochal proxy Lambda synchronously."""

    def __init__(
        self,
        *,
        lambda_arn: str,
        api_key: str,
        timeout: float,
        retry_policy: RetryPolicy | None,
        max_concurrent: int | None,
        max_response_bytes: int | None,
        include_payloads_in_logs: bool,
        lambda_client: Any | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Epochal API key must be provided")
        self._lambda_arn = lambda_arn.strip()
        self._region = _lambda_region_from_arn(self._lambda_arn)
        self._api_key = api_key
        self._timeout = timeout
        self._retry_policy = retry_policy or ExternalClientRetrySettings().retry_policy
        self._max_response_bytes = max_response_bytes
        self._include_payloads_in_logs = include_payloads_in_logs
        self._semaphore = asyncio.Semaphore(max_concurrent) if max_concurrent and max_concurrent > 0 else None
        self._injected_client = lambda_client
        self._logger = logging.getLogger("harnyx_commons.tools.epochal.calls")

    def _invoke_with_client(self, client: Any, event_bytes: bytes) -> _LambdaProxyEnvelope:
        payload_stream = _RedactedPayloadStream(event_bytes)
        response = client.invoke(
            FunctionName=self._lambda_arn,
            InvocationType="RequestResponse",
            Payload=payload_stream,
        )
        with closing(response["Payload"]) as response_payload:
            raw_bytes = response_payload.read()
        if response.get("StatusCode") != 200 or response.get("FunctionError"):
            raise ToolProviderError("tool provider failed", provider="epochal")
        try:
            return _LAMBDA_PROXY_ENVELOPE_ADAPTER.validate_json(raw_bytes)
        except ValidationError as exc:
            raise ToolProviderError("tool provider response invalid", provider="epochal") from exc

    def _invoke_once(self, event_bytes: bytes) -> _LambdaProxyEnvelope:
        if self._injected_client is not None:
            return self._invoke_with_client(self._injected_client, event_bytes)
        read_timeout = max(int(self._timeout) + 10, 70)
        # Create and close a fresh per-call client inside the worker thread so EKS Pod Identity
        # tokens stay fresh, concurrent invocations never share mutable client state, and async
        # cancellation cannot corrupt or leak a shared client.
        with closing(_create_lambda_client(region_name=self._region, read_timeout=read_timeout)) as client:
            return self._invoke_with_client(client, event_bytes)

    async def post_json(
        self,
        path: str,
        payload: Mapping[str, object],
        *,
        requested_timeout: float | None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        effective_timeout = platform_tool_proxy_effective_provider_timeout_seconds(self._timeout, requested_timeout)
        if self._semaphore is not None:
            t0 = time.perf_counter()
            async with self._semaphore:
                return await self._invoke_with_retries(
                    path,
                    payload,
                    timeout=effective_timeout,
                    wait_ms=(time.perf_counter() - t0) * 1000,
                    extra_headers=extra_headers,
                )
        return await self._invoke_with_retries(
            path, payload, timeout=effective_timeout, wait_ms=0.0, extra_headers=extra_headers
        )

    async def _invoke_with_retries(
        self,
        path: str,
        payload: Mapping[str, object],
        *,
        timeout: float,
        wait_ms: float,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        event: dict[str, object] = {
            "method": "POST",
            "path": path,
            "api_key": self._api_key,
            "body": dict(payload),
            "timeout": timeout,
        }
        if extra_headers:
            event["headers"] = dict(extra_headers)
        if self._max_response_bytes is not None:
            event["max_response_bytes"] = self._max_response_bytes
        event_bytes = json.dumps(event).encode("utf-8")

        reasons: list[str] = []
        started = time.perf_counter()
        for attempt in range(self._retry_policy.attempts):
            try:
                envelope = await asyncio.to_thread(self._invoke_once, event_bytes)
            except (ClientError, BotoCoreError) as exc:
                # Lambda invoke failed at the AWS transport/IAM layer; do not retry uncertain billed POSTs.
                raise ToolProviderError("tool provider failed", provider="epochal") from exc

            if isinstance(envelope, _LambdaResponseTooLargeEnvelope):
                raise ToolResponseTooLargeError(limit=envelope.limit, provider="epochal")

            if isinstance(envelope, _LambdaTransportErrorEnvelope):
                reasons.append(envelope.transport_error)
                if envelope.uncertain or attempt + 1 >= self._retry_policy.attempts:
                    raise ToolProviderError("tool provider failed", provider="epochal")
                await asyncio.sleep(backoff_ms(attempt, self._retry_policy) / 1000)
                continue

            body_bytes = envelope.body.encode("utf-8")
            if self._max_response_bytes is not None and len(body_bytes) > self._max_response_bytes:
                raise ToolResponseTooLargeError(limit=self._max_response_bytes, provider="epochal")

            if 200 <= envelope.status_code < 300:
                try:
                    raw = json.loads(body_bytes)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ToolProviderError("tool provider response invalid", provider="epochal") from exc
                if not isinstance(raw, dict):
                    raise ToolProviderError("tool provider response invalid", provider="epochal")
                log_data: dict[str, object] = {
                    "path": path,
                    "status_code": envelope.status_code,
                    "attempts": attempt + 1,
                    "retry_reasons": tuple(reasons),
                    "latency_ms_total": round((time.perf_counter() - started) * 1000, 2),
                    "wait_ms": round(wait_ms, 2),
                    "via_lambda_proxy": True,
                }
                extra: dict[str, object] = {"data": log_data}
                if self._include_payloads_in_logs:
                    extra["json_fields"] = {"request": {"path": path, "json": dict(payload)}}
                self._logger.info("epochal.request.complete", extra=extra)
                return raw

            reasons.append(f"http_{envelope.status_code}")
            synthetic_response = httpx.Response(status_code=envelope.status_code, headers=envelope.headers)
            decision = _classify_epochal_error(synthetic_response, body_bytes)
            if not decision.retryable or attempt + 1 >= self._retry_policy.attempts:
                raise decision.error
            await asyncio.sleep(
                _retry_delay_seconds(
                    synthetic_response,
                    attempt,
                    self._retry_policy,
                    retry_after_seconds=decision.retry_after_seconds,
                )
            )
        raise ToolProviderError("tool provider failed", provider="epochal")

    async def aclose(self) -> None:
        return None


class EpochalClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
        retry_policy: RetryPolicy | None = None,
        max_concurrent: int | None = None,
        max_response_bytes: int | None = None,
        include_payloads_in_logs: bool = True,
        proxy_lambda_arn: str | None = None,
        lambda_client: Any | None = None,
    ) -> None:
        self._transport: JsonSearchProviderClient | _LambdaEpochalTransport
        if proxy_lambda_arn:
            self._transport = _LambdaEpochalTransport(
                lambda_arn=proxy_lambda_arn,
                api_key=api_key,
                timeout=timeout,
                retry_policy=retry_policy,
                max_concurrent=max_concurrent,
                max_response_bytes=max_response_bytes,
                include_payloads_in_logs=include_payloads_in_logs,
                lambda_client=lambda_client,
            )
        else:
            self._transport = JsonSearchProviderClient(
                provider="epochal",
                base_url=base_url,
                api_key=api_key,
                timeout=timeout,
                auth_header="x-api-key",
                auth_value_prefix="",
                client=client,
                retry_policy=retry_policy,
                max_concurrent=max_concurrent,
                max_response_bytes=max_response_bytes,
                include_payloads_in_logs=include_payloads_in_logs,
                error_classifier=_classify_epochal_error,
                retry_uncertain_transport_errors=False,
            )

    async def search_web(
        self, request: SearchWebSearchRequest
    ) -> SearchProviderResult[SearchWebSearchResponse]:
        extra = request.provider_extra or EpochalSearchExtra()
        if not isinstance(extra, EpochalSearchExtra):
            raise ValueError("Epochal search requires EpochalSearchExtra")
        if request.num == 0:
            return SearchProviderResult(
                response=SearchWebSearchResponse(data=[]),
                billing=_search_billing(
                    cost_usd=0.0,
                    result_count=0,
                    source="request_body",
                ),
            )
        payload: dict[str, object] = {
            "query": _combined_query(request.search_queries),
            **extra.to_provider_payload(),
        }
        if request.num is not None:
            payload["num_results"] = request.num
        raw = await self._transport.post_json("/v1/search", payload, requested_timeout=request.timeout)
        try:
            parsed = _EpochalSearchResponse.model_validate(raw)
        except ValidationError as exc:
            raise ToolProviderError("tool provider response invalid", provider="epochal") from exc
        result_count = len(parsed.results)
        cost_usd = price_epochal_search(billable_results=result_count)
        source: ProviderBillingSource = "response_body" if parsed.request_id is not None else "response_results"
        return SearchProviderResult(
            response=SearchWebSearchResponse(
                data=[
                    SearchWebResult(
                        link=item.url,
                        title=item.title or None,
                        snippet=_search_snippet(item),
                    )
                    for item in parsed.results
                ]
            ),
            billing=_search_billing(
                cost_usd=cost_usd,
                result_count=result_count,
                request_id=parsed.request_id,
                source=source,
            ),
        )

    async def fetch_page(
        self, request: FetchPageRequest
    ) -> SearchProviderResult[FetchPageResponse]:
        extra = request.provider_extra or EpochalFetchExtra()
        if not isinstance(extra, EpochalFetchExtra):
            raise ValueError("Epochal fetch requires EpochalFetchExtra")
        payload: dict[str, object] = {
            "url": request.url,
            **extra.to_provider_payload(),
        }
        extra_headers = {"Cache-Control": f"max-age={extra.max_age}"} if extra.max_age is not None else None
        raw = await self._transport.post_json(
            "/v1/fetch",
            payload,
            requested_timeout=request.timeout,
            extra_headers=extra_headers,
        )
        try:
            parsed = _EpochalFetchResponse.model_validate(raw)
        except ValidationError as exc:
            raise ToolProviderError("tool provider response invalid", provider="epochal") from exc
        billing = _fetch_billing(parsed=parsed)
        if parsed.status == "error":
            raise ToolProviderError(
                "tool provider failed",
                provider="epochal",
                http_status=parsed.page_error.http_status_code if parsed.page_error is not None else None,
                billing=billing,
            )
        content = parsed.content.strip() if parsed.content is not None else ""
        if not content:
            raise ToolProviderError("tool provider response invalid", provider="epochal", billing=billing)
        url = parsed.final_url.strip() if parsed.final_url and parsed.final_url.strip() else parsed.url
        return SearchProviderResult(
            response=FetchPageResponse(
                data=[FetchPageResult(url=url, title=parsed.title or None, content=content)]
            ),
            billing=billing,
        )

    async def aclose(self) -> None:
        await self._transport.aclose()


def _combined_query(queries: tuple[str, ...]) -> str:
    if len(queries) == 1:
        return queries[0]
    return " OR ".join(f"({query})" for query in queries)


def _search_snippet(item: _EpochalSearchResult) -> str | None:
    if item.text is not None and item.text.strip():
        return item.text
    if item.snippet is not None and item.snippet.strip():
        return item.snippet
    return None


def _search_billing(
    *,
    cost_usd: float,
    result_count: int,
    source: ProviderBillingSource,
    request_id: str | None = None,
) -> ProviderBillingMetadata:
    provider_usage: JsonObject = {"results": result_count}
    return ProviderBillingMetadata(
        actual_cost_provider="epochal",
        actual_cost_usd=cost_usd,
        source=source,
        provider_request_id=request_id,
        usage_count=result_count,
        service="search",
        currency="USD",
        provider_usage=provider_usage,
    )


def _fetch_billing(*, parsed: _EpochalFetchResponse) -> ProviderBillingMetadata:
    provider_usage: JsonObject = {"urls": 1, "status": parsed.status}
    if parsed.truncated is not None:
        provider_usage["truncated"] = parsed.truncated
    return ProviderBillingMetadata(
        actual_cost_provider="epochal",
        actual_cost_usd=price_epochal_fetch(url_count=1),
        source="response_body" if parsed.request_id is not None else "response_results",
        provider_request_id=parsed.request_id,
        usage_count=1,
        service="fetch",
        currency="USD",
        provider_usage=provider_usage,
    )


__all__ = ["EpochalClient"]
