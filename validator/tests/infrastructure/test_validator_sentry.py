"""Validator Sentry bootstrap and strict allowlist scrubbing sentinel tests."""

from __future__ import annotations

import sentry_sdk
from sentry_sdk.envelope import Envelope
from sentry_sdk.transport import Transport

from harnyx_commons.config.observability import ObservabilitySettings
from harnyx_validator.infrastructure.observability import sentry as validator_sentry

_SENTINELS = (
    "VAL-PROMPT-SENTINEL-1",
    "VAL-SCHEMA-SENTINEL-2",
    "VAL-ANSWER-SENTINEL-3",
    "VAL-CITATION-SENTINEL-4",
    "VAL-RATIONALE-SENTINEL-5",
)


def test_validator_sentry_initializers_disable_local_variables_and_logs_and_attach_scrubbers(monkeypatch) -> None:
    env_calls: list[dict[str, object]] = []
    obs_calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        validator_sentry,
        "configure_sentry_sdk_from_env",
        lambda **kwargs: env_calls.append(kwargs),
    )
    monkeypatch.setattr(
        validator_sentry,
        "configure_sentry_sdk",
        lambda **kwargs: obs_calls.append(kwargs),
    )

    validator_sentry.configure_sentry_from_env()
    validator_sentry.configure_sentry_from_observability(
        observability=ObservabilitySettings(SENTRY_ENABLE_LOGS=True),
    )

    assert len(env_calls) == 1
    assert env_calls[0]["include_local_variables"] is False
    assert env_calls[0]["enable_logs"] is False
    assert env_calls[0]["before_send"] is validator_sentry._scrub_validator_event
    assert env_calls[0]["before_send_transaction"] is validator_sentry._scrub_validator_transaction

    assert len(obs_calls) == 1
    assert obs_calls[0]["include_local_variables"] is False
    assert obs_calls[0]["enable_logs"] is False
    assert obs_calls[0]["before_send"] is validator_sentry._scrub_validator_event
    assert obs_calls[0]["before_send_transaction"] is validator_sentry._scrub_validator_transaction


def test_validator_sentry_drops_sensitive_routes_and_malformed_urls_and_scrubs_background_events() -> None:
    envelopes: list[Envelope] = []

    class CaptureTransport(Transport):
        def capture_envelope(self, envelope: Envelope) -> None:
            envelopes.append(envelope)

    client = sentry_sdk.Client(
        dsn="http://public@localhost/1",
        transport=CaptureTransport,
        traces_sample_rate=1.0,
        include_local_variables=False,
        before_send=validator_sentry._scrub_validator_event,
        before_send_transaction=validator_sentry._scrub_validator_transaction,
    )
    try:
        # 1. Dropped routes and malformed URLs produce zero envelopes.
        for bad_url in (
            "https://validator.example/validator/endpoint-assignments/abc/callback",
            "https://validator.example/validator/%65ndpoint-assignments/abc/callback",
            "https://platform.example/v1/rating-comparisons",
            "https://platform.example/v1/rating-comparisons/abc/judgment",
            "http://[::1",
            None,
        ):
            assert validator_sentry._scrub_validator_event({"request": {"url": bad_url}}, object()) is None
            assert validator_sentry._scrub_validator_transaction({"request": {"url": bad_url}}, object()) is None

        # 2. Background exception + transaction with sentinels in locals, values, tags, fingerprint, spans, breadcrumbs.
        with sentry_sdk.isolation_scope() as scope:
            scope.set_client(client)
            scope.set_extra("prompt", _SENTINELS[0])
            scope.set_extra("rationale", _SENTINELS[4])
            scope.set_tag("worker", "rating_competition_worker")
            scope.set_tag("untrusted_tag", _SENTINELS[1])
            scope.set_tag("comparison_id", "00000000-0000-4000-8000-000000000333")
            scope.set_tag("assignment_id", f"not-a-uuid-{_SENTINELS[2]}")
            scope.fingerprint = ["validator-rating-worker", f"leaked-{_SENTINELS[3]}"]
            sentry_sdk.add_breadcrumb(message=f"poll {_SENTINELS[0]}", data={"answer": _SENTINELS[2]})
            with sentry_sdk.start_transaction(name=f"POST /secret/{_SENTINELS[0]}", op="http.server"):
                with sentry_sdk.start_span(op="http.client", name=f"POST {_SENTINELS[3]}") as span:
                    span.set_data("body", _SENTINELS[4])
                local_prompt = _SENTINELS[0]
                local_answer = _SENTINELS[2]
                _ = (local_prompt, local_answer)
                try:
                    raise RuntimeError(f"provider failed with {' '.join(_SENTINELS)}")
                except RuntimeError as exc:
                    sentry_sdk.capture_exception(exc)
        client.flush()
    finally:
        client.close()

    assert len(envelopes) == 2  # 1 scrubbed event + 1 scrubbed transaction
    serialized = b"".join(envelope.serialize() for envelope in envelopes)
    for sentinel in _SENTINELS:
        assert sentinel.encode() not in serialized
    assert b"rating_competition_worker" in serialized
    assert b"00000000-0000-4000-8000-000000000333" in serialized
    assert b"validator-rating-worker" in serialized
    assert b"RuntimeError" in serialized
    assert b"<redacted>" in serialized
