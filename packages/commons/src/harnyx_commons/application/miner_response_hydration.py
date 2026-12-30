"""Shared miner response payload validation and citation hydration."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol, Self
from uuid import UUID

from jsonschema import ValidationError as JsonSchemaValidationError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from harnyx_commons.application.ports.receipt_log import ReceiptLogPort
from harnyx_commons.domain.miner_task import AnswerCitation, CitationExcerpt, Query, Response
from harnyx_commons.domain.shared_config import COMMONS_STRICT_CONFIG
from harnyx_commons.domain.tool_call import SearchToolResult, ToolCall, ToolResultPolicy
from harnyx_commons.tools.types import is_citation_source
from harnyx_miner_sdk.json_types import JsonValue
from harnyx_miner_sdk.structured_output import (
    schema_failure_message,
    validate_output_against_schema,
    validate_output_size,
)

_MAX_RESPONSE_CHARS = 80_000
MAX_CITATION_REFS = 200
MAX_EVIDENCE_SEGMENTS_PER_RESPONSE = 400
MIN_CITATION_SLICE_CHARS = 100
MAX_TOTAL_CITATION_EVIDENCE_CHARS = 120_000
_CITATION_MARKER = re.compile(r"\[\[([0-9]+)\]\]")


logger = logging.getLogger(__name__)


class MinerResponseObserver(Protocol):
    def basic(self, *, invalid: bool) -> None: ...
    def schema(self, *, invalid: bool) -> None: ...
    def answer(self, values: Sequence[JsonValue]) -> None: ...
    def citations(self, values: Sequence[JsonValue], citations: Sequence[AnswerCitation | None]) -> None: ...


def _observe(observer: MinerResponseObserver | None, action: Callable[[MinerResponseObserver], None]) -> None:
    if observer is None:
        return
    try:
        action(observer)
    except Exception as exc:
        logger.warning("response observation failed", extra={"error_kind": type(exc).__name__})


class MinerResponsePayloadError(ValueError):
    pass


class MinerResponseSchemaError(MinerResponsePayloadError):
    """A valid response envelope whose answer violates the requested schema."""

    def __init__(self, output: JsonValue, feedback: str, *, diagnostic: str | None = None) -> None:
        super().__init__(feedback)
        self.output = output
        self.feedback = feedback
        self.diagnostic = diagnostic


@dataclass(frozen=True, slots=True)
class CitationSlice:
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0:
            raise MinerResponsePayloadError("citation slice start must be non-negative")
        if self.end <= self.start:
            raise MinerResponsePayloadError("citation slice end must be greater than start")


@dataclass(frozen=True, slots=True)
class MaterializedCitationSelection:
    excerpts: tuple[CitationExcerpt, ...]
    char_count: int


@dataclass(frozen=True, slots=True)
class _HydratedCitation:
    answer_citation: AnswerCitation
    source_text_chars: int


@dataclass(frozen=True, slots=True)
class _HydratedCitations:
    citations: tuple[AnswerCitation | None, ...]
    source_text_chars: int


class _CitationSlicePayload(BaseModel):
    model_config = COMMONS_STRICT_CONFIG

    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_offsets(self) -> Self:
        if self.end <= self.start:
            raise ValueError("citation slice end must be greater than start")
        return self


class _CitationRefPayload(BaseModel):
    model_config = COMMONS_STRICT_CONFIG

    receipt_id: str = Field(min_length=1)
    result_id: str = Field(min_length=1)
    slices: list[_CitationSlicePayload] = Field(default_factory=list)


class _RawMinerResponsePayload(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        str_strip_whitespace=False,
    )

    text: str | None = Field(default=None, max_length=_MAX_RESPONSE_CHARS)
    output: JsonValue | None = None
    note: str | None = Field(default=None, max_length=_MAX_RESPONSE_CHARS)
    citations: list[_CitationRefPayload] | None = Field(default=None, max_length=MAX_CITATION_REFS)

    @field_validator("note")
    @classmethod
    def validate_note(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("response note must not be blank")
        return value

    @model_validator(mode="after")
    def validate_total_evidence_segments(self) -> Self:
        answer_fields = self.model_fields_set & {"text", "output"}
        if len(answer_fields) != 1:
            raise ValueError("response must include exactly one answer field")
        if "text" in answer_fields and self.text is None:
            raise ValueError("response text must not be null")
        if "output" in answer_fields:
            validate_output_size(self.output)
        total_segments = sum(len(citation.slices) if citation.slices else 1 for citation in self.citations or ())
        if total_segments > MAX_EVIDENCE_SEGMENTS_PER_RESPONSE:
            raise ValueError("response citations exceed 400 materialized evidence segments")
        return self


def hydrate_miner_response_payload(
    payload: object,
    *,
    query: Query,
    session_id: UUID,
    receipt_log: ReceiptLogPort,
    observer: MinerResponseObserver | None = None,
    remove_invalid_citation_refs: bool = False,
) -> Response:
    try:
        raw_response = _RawMinerResponsePayload.model_validate(payload, strict=True)
    except ValidationError:
        _observe(observer, lambda target: target.basic(invalid=True))
        raise
    try:
        _validate_answer_for_query(raw_response, query, observer=observer)
    except MinerResponseSchemaError:
        raise
    except ValueError as exc:
        raise MinerResponsePayloadError(str(exc)) from exc
    hydrated_citations = _hydrate_citations(
        tuple(raw_response.citations or ()),
        session_id=session_id,
        receipt_log=receipt_log,
    )
    if hydrated_citations.source_text_chars > MAX_TOTAL_CITATION_EVIDENCE_CHARS:
        raise MinerResponsePayloadError("response citations exceed 120000 materialized source-text characters")
    citations = hydrated_citations.citations or None
    _observe(
        observer,
        lambda target: target.citations(
            (raw_response.text, raw_response.output, raw_response.note), hydrated_citations.citations
        ),
    )
    if remove_invalid_citation_refs:
        raw_response = _clean_answer_citation_refs(raw_response, query, hydrated_citations.citations)
    validate_citation_references(
        (raw_response.text, raw_response.output, raw_response.note), hydrated_citations.citations
    )
    if "text" in raw_response.model_fields_set:
        return Response(text=raw_response.text, note=raw_response.note, citations=citations)
    return Response(output=raw_response.output, note=raw_response.note, citations=citations)


def hydrate_client_endpoint_response_payload(
    payload: object,
    *,
    query: Query,
    session_id: UUID,
    receipt_log: ReceiptLogPort,
    observer: MinerResponseObserver | None = None,
    remove_invalid_citation_refs: bool = True,
) -> Response:
    """Hydrate a customer black-box response: reject forged/unresolved citations before schema check."""
    try:
        raw_response = _RawMinerResponsePayload.model_validate(payload, strict=True)
    except ValidationError:
        _observe(observer, lambda target: target.basic(invalid=True))
        raise
    try:
        _validate_answer_mode(raw_response, query, observer=observer)
    except ValueError as exc:
        raise MinerResponsePayloadError(str(exc)) from exc
    hydrated_citations = _hydrate_citations(
        tuple(raw_response.citations or ()),
        session_id=session_id,
        receipt_log=receipt_log,
    )
    if hydrated_citations.source_text_chars > MAX_TOTAL_CITATION_EVIDENCE_CHARS:
        raise MinerResponsePayloadError("response citations exceed 120000 materialized source-text characters")
    if any(citation is None for citation in hydrated_citations.citations):
        raise MinerResponsePayloadError("callback citation does not resolve through this assignment")
    _validate_answer_schema(raw_response, query, observer=observer)
    citations = hydrated_citations.citations or None
    _observe(
        observer,
        lambda target: target.citations(
            (raw_response.text, raw_response.output, raw_response.note), hydrated_citations.citations
        ),
    )
    if remove_invalid_citation_refs:
        raw_response = _clean_answer_citation_refs(raw_response, query, hydrated_citations.citations)
    validate_citation_references(
        (raw_response.text, raw_response.output, raw_response.note), hydrated_citations.citations
    )
    if "text" in raw_response.model_fields_set:
        return Response(text=raw_response.text, note=raw_response.note, citations=citations)
    return Response(output=raw_response.output, note=raw_response.note, citations=citations)


def validate_citation_references(values: Sequence[JsonValue], citations: Sequence[AnswerCitation | None]) -> None:
    for error in citation_reference_errors(values, citations):
        raise MinerResponsePayloadError(error)


def citation_reference_errors(values: Sequence[JsonValue], citations: Sequence[AnswerCitation | None]) -> Iterator[str]:
    """Inspect every occurrence; validation still raises at the first yielded error."""
    pending = list(values)
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, str):
            for marker in _CITATION_MARKER.finditer(value):
                error = _citation_reference_error(marker.group(1), citations)
                if error is not None:
                    yield error


def _citation_reference_error(digits: str, citations: Sequence[AnswerCitation | None]) -> str | None:
    digits = digits.lstrip("0") or "0"
    # Bound conversion even when a response contains thousands of digits.
    if len(digits) > len(str(len(citations))):
        return "inline citation position is out of range"
    position = int(digits)
    if not 1 <= position <= len(citations):
        return "inline citation position is out of range"
    if citations[position - 1] is None:
        return f"inline citation [[{position}]] points to an unresolved citation"
    return None


def _clean_answer_citation_refs(
    response: _RawMinerResponsePayload, query: Query, citations: Sequence[AnswerCitation | None]
) -> _RawMinerResponsePayload:
    removed = 0

    def replace_marker(marker: re.Match[str]) -> str:
        nonlocal removed
        if _citation_reference_error(marker.group(1), citations) is None:
            return marker.group(0)
        removed += 1
        return ""

    def clean(value: JsonValue) -> JsonValue:
        if isinstance(value, str):
            return _CITATION_MARKER.sub(replace_marker, value)
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        return value

    payload = response.model_dump(mode="json", exclude_unset=True)
    for field in ("text", "output", "note"):
        if field in payload:
            payload[field] = clean(payload[field])
    if not removed:
        return response
    logger.info("removed invalid citation refs", extra={"data": {"removed_count": removed}})
    try:
        cleaned = _RawMinerResponsePayload.model_validate(payload, strict=True)
        _validate_answer_for_query(cleaned, query)
    except ValueError as exc:
        # Cleanup must not turn a new schema failure into an LLM recovery request.
        raise MinerResponsePayloadError("citation cleanup produced an invalid answer") from exc
    return cleaned


def _validate_answer_mode(
    response: _RawMinerResponsePayload, query: Query, *, observer: MinerResponseObserver | None = None
) -> None:
    try:
        if query.output_schema is None:
            if "text" not in response.model_fields_set:
                raise ValueError("legacy query response must use text")
            assert response.text is not None
            if not response.text.strip():
                raise ValueError("response text must not be blank")
        elif "output" not in response.model_fields_set:
            raise ValueError("structured query response must use output")
    except ValueError:
        _observe(observer, lambda target: target.basic(invalid=True))
        raise
    _observe(observer, lambda target: target.basic(invalid=False))
    _observe(observer, lambda target: target.answer((response.text, response.output, response.note)))


def _validate_answer_schema(
    response: _RawMinerResponsePayload, query: Query, *, observer: MinerResponseObserver | None = None
) -> None:
    if query.output_schema is None:
        return
    try:
        validate_output_against_schema(response.output, query.output_schema)
    except ValueError as exc:
        if isinstance(exc.__cause__, JsonSchemaValidationError):
            _observe(observer, lambda target: target.schema(invalid=True))
            raise MinerResponseSchemaError(
                response.output, str(exc), diagnostic=schema_failure_message(exc.__cause__, query.output_schema)
            ) from exc
        raise
    _observe(observer, lambda target: target.schema(invalid=False))


def _validate_answer_for_query(
    response: _RawMinerResponsePayload, query: Query, *, observer: MinerResponseObserver | None = None
) -> None:
    _validate_answer_mode(response, query, observer=observer)
    _validate_answer_schema(response, query, observer=observer)


def _hydrate_citations(
    citation_refs: tuple[_CitationRefPayload, ...],
    *,
    session_id: UUID,
    receipt_log: ReceiptLogPort,
) -> _HydratedCitations:
    hydrated: list[AnswerCitation | None] = []
    source_text_chars = 0
    for citation_ref in citation_refs:
        hydrated_citation = _hydrate_citation(
            citation_ref,
            session_id=session_id,
            receipt_log=receipt_log,
        )
        if hydrated_citation is None:
            hydrated.append(None)
            continue
        hydrated.append(hydrated_citation.answer_citation)
        source_text_chars += hydrated_citation.source_text_chars
    return _HydratedCitations(citations=tuple(hydrated), source_text_chars=source_text_chars)


def _hydrate_citation(
    citation_ref: _CitationRefPayload,
    *,
    session_id: UUID,
    receipt_log: ReceiptLogPort,
) -> _HydratedCitation | None:
    receipt = receipt_log.lookup(citation_ref.receipt_id)
    if receipt is None or receipt.session_id != session_id:
        return None
    result = _lookup_referenceable_result(receipt, citation_ref.result_id)
    if result is None:
        return None
    source_text = _require_source_text(result.note)
    materialized = materialize_citation_slices(
        source_text,
        tuple(CitationSlice(start=item.start, end=item.end) for item in citation_ref.slices),
    )
    return _HydratedCitation(
        answer_citation=AnswerCitation(
            url=result.url,
            excerpts=materialized.excerpts,
            title=result.title,
        ),
        source_text_chars=materialized.char_count,
    )


def _lookup_referenceable_result(
    receipt: ToolCall,
    result_id: str,
) -> SearchToolResult | None:
    if not receipt.is_successful():
        return None
    if not is_citation_source(receipt.tool):
        return None
    if receipt.details.result_policy is not ToolResultPolicy.REFERENCEABLE:
        return None
    for result in receipt.details.results:
        if result.result_id != result_id:
            continue
        if isinstance(result, SearchToolResult):
            return result
        return None
    return None


def _require_source_text(note: str | None) -> str:
    if note is None or not note.strip():
        raise MinerResponsePayloadError("cited result has no source text")
    return note


def materialize_citation_slices(
    source_text: str,
    slices: Sequence[CitationSlice],
) -> MaterializedCitationSelection:
    selected_slices = tuple(slices) or (CitationSlice(start=0, end=len(source_text)),)
    excerpts: list[CitationExcerpt] = []
    source_text_chars = 0
    for selected_slice in selected_slices:
        _validate_slice_against_source(source_text, selected_slice)
        excerpt = source_text[selected_slice.start : selected_slice.end]
        excerpts.append(CitationExcerpt(start=selected_slice.start, end=selected_slice.end, text=excerpt))
        source_text_chars += len(excerpt)
    return MaterializedCitationSelection(excerpts=tuple(excerpts), char_count=source_text_chars)


def _validate_slice_against_source(source_text: str, selected_slice: CitationSlice) -> None:
    if selected_slice.end > len(source_text):
        raise MinerResponsePayloadError("citation slice exceeds source text length")
    slice_length = selected_slice.end - selected_slice.start
    if slice_length >= MIN_CITATION_SLICE_CHARS:
        return
    if (
        len(source_text) < MIN_CITATION_SLICE_CHARS
        and selected_slice.start == 0
        and selected_slice.end == len(source_text)
    ):
        return
    raise MinerResponsePayloadError("citation slice must contain at least 100 characters")


__all__ = [
    "CitationSlice",
    "MAX_CITATION_REFS",
    "MAX_EVIDENCE_SEGMENTS_PER_RESPONSE",
    "MAX_TOTAL_CITATION_EVIDENCE_CHARS",
    "MIN_CITATION_SLICE_CHARS",
    "MaterializedCitationSelection",
    "MinerResponsePayloadError",
    "MinerResponseSchemaError",
    "hydrate_client_endpoint_response_payload",
    "hydrate_miner_response_payload",
    "materialize_citation_slices",
]
