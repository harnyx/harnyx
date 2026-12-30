from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from harnyx_commons.application.miner_response_hydration import (
    CitationSlice,
    MinerResponsePayloadError,
    MinerResponseSchemaError,
    materialize_citation_slices,
)
from harnyx_commons.application.miner_response_hydration import (
    hydrate_miner_response_payload as _hydrate_miner_response_payload,
)
from harnyx_commons.domain.miner_task import AnswerCitation, Query, ReferenceAnswer, Response
from harnyx_commons.domain.tool_call import (
    SearchToolResult,
    ToolCall,
    ToolCallDetails,
    ToolCallOutcome,
    ToolResult,
    ToolResultPolicy,
)
from harnyx_commons.infrastructure.state.receipt_log import InMemoryReceiptLog
from harnyx_commons.tools.types import ToolName
from harnyx_miner_sdk.json_types import JsonValue

_LEGACY_QUERY = Query(text="question")


@pytest.mark.parametrize("surface", ["text", "output", "nested", "note"])
@pytest.mark.parametrize("number", ["0", "2", pytest.param("9" * 5_000, id="huge")])
def test_citation_reference_must_be_in_range(surface: str, number: str) -> None:
    """Future failure: dangling markers must not escape schema-equivalent validation on any answer surface."""
    session_id = uuid4()
    marker = f"[[{number}]]"
    payload: dict[str, JsonValue] = {"citations": [{"receipt_id": "receipt-1", "result_id": "result-1"}]}
    if surface == "nested":
        payload["output"] = {"items": [None, 3, True, {"claim": marker}]}
    elif surface == "note":
        payload.update(text="Answer", note=marker)
    else:
        payload[surface] = marker
    query = Query(text="question", output_schema={}) if "output" in payload else _LEGACY_QUERY
    with pytest.raises(MinerResponsePayloadError, match="citation"):
        hydrate_miner_response_payload(
            payload,
            query=query,
            session_id=session_id,
            receipt_log=_receipt_log_with_result(session_id=session_id, note=_source_text()),
        )


@pytest.mark.parametrize("citations", [None, [], [{"receipt_id": "missing", "result_id": "missing"}]])
@pytest.mark.parametrize("surface", ["text", "output", "note"])
def test_citation_reference_requires_resolved_evidence(citations: JsonValue, surface: str) -> None:
    """Future failure: absent evidence and hydrated null positions must reject a referenced citation."""
    payload: dict[str, JsonValue] = {"citations": citations}
    query = _LEGACY_QUERY
    if surface == "output":
        payload["output"] = {"items": [{"claim": "[[1]]"}]}
        query = Query(text="question", output_schema={})
    elif surface == "note":
        payload.update(text="Answer", note="[[1]]")
    else:
        payload["text"] = "Answer [[1]]"
    with pytest.raises(MinerResponsePayloadError, match="citation"):
        hydrate_miner_response_payload(
            payload,
            query=query,
            session_id=uuid4(),
            receipt_log=InMemoryReceiptLog(),
        )


def test_citation_check_preserves_valid_content_and_ignores_non_answer_markers() -> None:
    """Future failure: checking references must not renumber nulls or parse keys and source text as claims."""
    session_id = uuid4()
    output: JsonValue = {"[[999]]": [None, True, 3, {"claim": "[[1]][[3]][[0001]]"}]}
    response = hydrate_miner_response_payload(
        {
            "output": output,
            "note": "[[3]]",
            "citations": [
                {"receipt_id": "receipt-1", "result_id": "result-1"},
                {"receipt_id": "missing", "result_id": "missing"},
                {"receipt_id": "receipt-1", "result_id": "result-1"},
            ],
        },
        query=Query(text="question", output_schema={}),
        session_id=session_id,
        receipt_log=_receipt_log_with_result(session_id=session_id, note="Source [[999]]"),
    )
    assert response.output == output
    assert response.note == "[[3]]"
    assert response.citations is not None
    assert len(response.citations) == 3
    assert response.citations[1] is None
    assert response.citations[0] == response.citations[2]


@pytest.mark.parametrize("text", ["Answer", "[1] [[1,2]] [[x]] [[ 1 ]] [[-1]]"])
def test_unrecognized_markers_and_unused_nulls_do_not_fail(text: str) -> None:
    """Future failure: reference checking must not become citation-necessity or malformed-marker enforcement."""
    response = hydrate_miner_response_payload(
        {"text": text, "citations": [{"receipt_id": "missing", "result_id": "missing"}]},
        session_id=uuid4(),
        receipt_log=InMemoryReceiptLog(),
    )
    assert response.text == text
    assert response.citations == (None,)


@pytest.mark.parametrize("structured", [False, True])
def test_cleanup_removes_only_invalid_answer_refs_and_preserves_positions(structured: bool) -> None:
    """Cleanup must preserve valid spelling, evidence, keys, input data, and positional nulls."""
    session_id = uuid4()
    original_text = "claim [[0]][[1]][[2]][[3]][[4]][[0001]][[" + "9" * 5_000 + "]] [1] [[x]]"
    cleaned_text = "claim [[1]][[3]][[0001]] [1] [[x]]"
    output: JsonValue = {"[[999]]": [None, True, 3, {"claim": original_text}]}
    payload: dict[str, JsonValue] = {
        "note": original_text,
        "citations": [
            {"receipt_id": "receipt-1", "result_id": "result-1"},
            {"receipt_id": "missing", "result_id": "missing"},
            {"receipt_id": "receipt-1", "result_id": "result-1"},
        ],
    }
    payload["output" if structured else "text"] = output if structured else original_text
    original = deepcopy(payload)
    response = hydrate_miner_response_payload(
        payload,
        query=Query(text="q", output_schema={}) if structured else _LEGACY_QUERY,
        session_id=session_id,
        receipt_log=_receipt_log_with_result(session_id=session_id, note="Source [[999]]"),
        remove_invalid_citation_refs=True,
    )
    assert payload == original
    assert response.note == cleaned_text
    if structured:
        assert response.output == {"[[999]]": [None, True, 3, {"claim": cleaned_text}]}
    else:
        assert response.text == cleaned_text
    assert response.citations is not None
    assert len(response.citations) == 3
    assert response.citations[1] is None
    assert response.citations[0] == response.citations[2]
    assert response.citations[0].excerpts[0].text == "Source [[999]]"


@pytest.mark.parametrize("citations", [None, [], [{"receipt_id": "missing", "result_id": "missing"}]])
def test_cleanup_removes_all_repeated_refs_without_resolved_citations(citations: JsonValue) -> None:
    """A missing evidence array or unresolved slot must not leave dangling numeric markers."""
    response = hydrate_miner_response_payload(
        {"text": "answer[[1]][[1]]", "citations": citations},
        session_id=uuid4(),
        receipt_log=InMemoryReceiptLog(),
        remove_invalid_citation_refs=True,
    )
    assert response.text == "answer"
    assert response.citations == ((None,) if citations else None)


@pytest.mark.parametrize(
    "payload,schema",
    [
        ({"text": "[[9]]"}, None),
        ({"text": "answer", "note": "[[9]]"}, None),
        ({"output": "[[9]]"}, {"type": "string", "minLength": 1}),
        ({"output": "answer[[9]]"}, {"enum": ["answer[[9]]"]}),
        ({"text": "claim [[[[9]]1]]"}, None),
    ],
)
def test_cleanup_rejects_invalid_result_without_requesting_schema_recovery(payload, schema) -> None:
    """Deletion must not admit blank/schema-invalid answers, rescan deletions, or request LLM repair."""
    with pytest.raises(MinerResponsePayloadError) as failure:
        hydrate_miner_response_payload(
            payload,
            query=Query(text="q", output_schema=schema),
            session_id=uuid4(),
            receipt_log=InMemoryReceiptLog(),
            remove_invalid_citation_refs=True,
        )
    assert not isinstance(failure.value, MinerResponseSchemaError)


def test_citation_preserves_structured_evidence_and_decodes_history() -> None:
    """Stored history and new output must represent identical exact evidence."""
    text = " α\n[slice 1:2]\n "
    legacy = AnswerCitation.model_validate(
        {"url": "https://example.com", "note": f"[slice 10:{10 + len(text)}]\n{text}"}
    )
    canonical = {"url": "https://example.com", "excerpts": [{"start": 10, "end": 10 + len(text), "text": text}]}
    current = AnswerCitation.model_validate(canonical)
    assert current == legacy
    assert current.model_dump(mode="json")["excerpts"] == canonical["excerpts"]
    assert "note" not in current.model_dump(mode="json")


@pytest.mark.parametrize(
    "excerpt",
    [
        {"start": 1, "end": None, "text": "a"},
        {"start": -1, "end": 0, "text": "a"},
        {"start": 1, "end": 1, "text": ""},
        {"start": 0, "end": 2, "text": "a"},
    ],
)
def test_citation_rejects_invalid_source_positions(excerpt: dict[str, object]) -> None:
    """Invalid ranges must not silently become replayable source evidence."""
    with pytest.raises(ValidationError):
        AnswerCitation.model_validate({"url": "https://example.com", "excerpts": [excerpt]})


def test_citation_rejects_ambiguous_old_and_new_evidence() -> None:
    with pytest.raises(ValidationError):
        AnswerCitation.model_validate({"url": "https://example.com", "note": "old", "excerpts": []})


def test_legacy_citation_decoder_recovers_each_exact_slice() -> None:
    note = "[slice 10:14]\na\n[b\n\n[slice 20:23]\nxyz"
    citation = AnswerCitation.model_validate({"url": "https://example.com", "note": note})
    assert [(e.start, e.end, e.text) for e in citation.excerpts] == [(10, 14, "a\n[b"), (20, 23, "xyz")]


@pytest.mark.parametrize("note", [None, "", "legacy evidence", "[slice 0:10]\nshort", "[slice 0:1]\na\n\n"])
def test_legacy_citation_decoder_preserves_unrecoverable_notes(note: str | None) -> None:
    citation = AnswerCitation.model_validate({"url": "https://example.com", "note": note})
    assert [e.text for e in citation.excerpts] == ([] if note is None else [note])
    assert all(e.start is None and e.end is None for e in citation.excerpts)


def test_reference_answer_loads_legacy_persisted_citation_count_above_judge_cap() -> None:
    """Future failure: nullable slots must not tighten persisted ReferenceAnswer cardinality."""
    citation = {"url": "https://example.com/source", "note": "evidence"}

    reference = ReferenceAnswer.model_validate({"text": "Legacy reference", "citations": [citation] * 201})

    assert reference.citations is not None
    assert len(reference.citations) == 201


def hydrate_miner_response_payload(
    payload: object,
    *,
    session_id: UUID,
    receipt_log: InMemoryReceiptLog,
    query: Query = _LEGACY_QUERY,
    remove_invalid_citation_refs: bool = False,
) -> Response:
    return _hydrate_miner_response_payload(
        payload,
        query=query,
        session_id=session_id,
        receipt_log=receipt_log,
        remove_invalid_citation_refs=remove_invalid_citation_refs,
    )


def _source_text(length: int = 160) -> str:
    return "".join(str(index % 10) for index in range(length))


def _receipt_log_with_result(
    *,
    session_id: UUID,
    note: str | None,
) -> InMemoryReceiptLog:
    receipt_log = InMemoryReceiptLog()
    receipt_log.record(
        ToolCall(
            receipt_id="receipt-1",
            session_id=session_id,
            uid=42,
            tool="search_web",
            issued_at=datetime(2025, 10, 17, 12, tzinfo=UTC),
            outcome=ToolCallOutcome.OK,
            details=ToolCallDetails(
                request_hash="req",
                response_hash="res",
                result_policy=ToolResultPolicy.REFERENCEABLE,
                results=(
                    SearchToolResult(
                        index=0,
                        result_id="result-1",
                        url="https://example.com/source",
                        note=note,
                        title="Example source",
                    ),
                ),
            ),
        )
    )
    return receipt_log


def _record_receipt(
    receipt_log: InMemoryReceiptLog,
    *,
    receipt_id: str,
    session_id: UUID,
    tool: ToolName = "search_web",
    outcome: ToolCallOutcome = ToolCallOutcome.OK,
    result_policy: ToolResultPolicy = ToolResultPolicy.REFERENCEABLE,
    results: tuple[ToolResult, ...] = (),
) -> None:
    receipt_log.record(
        ToolCall(
            receipt_id=receipt_id,
            session_id=session_id,
            uid=42,
            tool=tool,
            issued_at=datetime(2025, 10, 17, 12, tzinfo=UTC),
            outcome=outcome,
            details=ToolCallDetails(
                request_hash=f"request-{receipt_id}",
                response_hash=f"response-{receipt_id}",
                result_policy=result_policy,
                results=results,
            ),
        )
    )


def test_hydrate_miner_response_payload_materializes_full_result_when_slices_are_omitted() -> None:
    session_id = uuid4()
    source_text = "Primary source"

    response = hydrate_miner_response_payload(
        {
            "text": "Answer",
            "citations": [{"receipt_id": "receipt-1", "result_id": "result-1"}],
        },
        session_id=session_id,
        receipt_log=_receipt_log_with_result(session_id=session_id, note=source_text),
    )

    assert response == Response(
        text="Answer",
        citations=(
            AnswerCitation.model_validate(
                {
                    "url": "https://example.com/source",
                    "note": f"[slice 0:{len(source_text)}]\n{source_text}",
                    "title": "Example source",
                }
            ),
        ),
    )


def test_hydrate_miner_response_payload_materializes_targeted_slice() -> None:
    session_id = uuid4()
    source_text = _source_text()

    response = hydrate_miner_response_payload(
        {
            "text": "Answer",
            "citations": [
                {
                    "receipt_id": "receipt-1",
                    "result_id": "result-1",
                    "slices": [{"start": 0, "end": 120}],
                }
            ],
        },
        session_id=session_id,
        receipt_log=_receipt_log_with_result(session_id=session_id, note=source_text),
    )

    assert response == Response(
        text="Answer",
        citations=(
            AnswerCitation.model_validate(
                {
                    "url": "https://example.com/source",
                    "note": f"[slice 0:120]\n{source_text[:120]}",
                    "title": "Example source",
                }
            ),
        ),
    )


def test_hydrate_miner_response_payload_materializes_multiple_slices() -> None:
    session_id = uuid4()
    source_text = _source_text(320)

    response = hydrate_miner_response_payload(
        {
            "text": "Answer",
            "citations": [
                {
                    "receipt_id": "receipt-1",
                    "result_id": "result-1",
                    "slices": [{"start": 0, "end": 120}, {"start": 180, "end": 300}],
                }
            ],
        },
        session_id=session_id,
        receipt_log=_receipt_log_with_result(session_id=session_id, note=source_text),
    )

    assert response.citations is not None
    assert [(e.start, e.end, e.text) for e in response.citations[0].excerpts] == [
        (0, 120, source_text[:120]),
        (180, 300, source_text[180:300]),
    ]


def test_public_slice_materializer_matches_official_hydration_for_raw_unicode_crlf_slices() -> None:
    """Future failure: reference authoring and miner hydration must share one raw projection rule."""
    session_id = uuid4()
    source_text = "prefix\r\nCafé 雪 " + _source_text(130) + "\r\nsuffix " + _source_text(130)
    slices = (CitationSlice(0, 120), CitationSlice(140, 260))

    materialized = materialize_citation_slices(source_text, slices)
    hydrated = hydrate_miner_response_payload(
        {
            "text": "Answer",
            "citations": [
                {
                    "receipt_id": "receipt-1",
                    "result_id": "result-1",
                    "slices": [{"start": item.start, "end": item.end} for item in slices],
                }
            ],
        },
        session_id=session_id,
        receipt_log=_receipt_log_with_result(session_id=session_id, note=source_text),
    )

    assert hydrated.citations is not None
    assert hydrated.citations[0].excerpts == materialized.excerpts
    assert materialized.char_count == 240


def test_hydrate_miner_response_payload_uses_unstripped_source_text_offsets() -> None:
    """Future failure: citation offsets must address the original source text."""
    session_id = uuid4()
    source_text = f"  {_source_text(140)}"

    response = hydrate_miner_response_payload(
        {
            "text": "Answer",
            "citations": [
                {
                    "receipt_id": "receipt-1",
                    "result_id": "result-1",
                    "slices": [{"start": 0, "end": 120}],
                }
            ],
        },
        session_id=session_id,
        receipt_log=_receipt_log_with_result(session_id=session_id, note=source_text),
    )

    assert response.citations is not None
    assert [(e.start, e.end, e.text) for e in response.citations[0].excerpts] == [(0, 120, source_text[:120])]


def test_hydrate_miner_response_payload_allows_full_short_source_slice() -> None:
    session_id = uuid4()
    source_text = "short source"

    response = hydrate_miner_response_payload(
        {
            "text": "Answer",
            "citations": [
                {
                    "receipt_id": "receipt-1",
                    "result_id": "result-1",
                    "slices": [{"start": 0, "end": len(source_text)}],
                }
            ],
        },
        session_id=session_id,
        receipt_log=_receipt_log_with_result(session_id=session_id, note=source_text),
    )

    assert response.citations is not None
    assert [(e.start, e.end, e.text) for e in response.citations[0].excerpts] == [(0, len(source_text), source_text)]


def test_hydrate_miner_response_payload_rejects_short_slice_from_long_source() -> None:
    session_id = uuid4()

    with pytest.raises(MinerResponsePayloadError):
        hydrate_miner_response_payload(
            {
                "text": "Answer",
                "citations": [
                    {
                        "receipt_id": "receipt-1",
                        "result_id": "result-1",
                        "slices": [{"start": 0, "end": 99}],
                    }
                ],
            },
            session_id=session_id,
            receipt_log=_receipt_log_with_result(session_id=session_id, note=_source_text()),
        )


@pytest.mark.parametrize("cleanup", [False, True])
def test_hydrate_miner_response_payload_rejects_out_of_bounds_slice(cleanup: bool) -> None:
    session_id = uuid4()

    with pytest.raises(MinerResponsePayloadError):
        hydrate_miner_response_payload(
            {
                "text": "Answer",
                "citations": [
                    {
                        "receipt_id": "receipt-1",
                        "result_id": "result-1",
                        "slices": [{"start": 0, "end": 500}],
                    }
                ],
            },
            session_id=session_id,
            receipt_log=_receipt_log_with_result(session_id=session_id, note=_source_text()),
            remove_invalid_citation_refs=cleanup,
        )


@pytest.mark.parametrize("cleanup", [False, True])
def test_hydrate_miner_response_payload_rejects_citation_when_source_text_is_absent(cleanup: bool) -> None:
    session_id = uuid4()

    with pytest.raises(MinerResponsePayloadError):
        hydrate_miner_response_payload(
            {
                "text": "Answer",
                "citations": [{"receipt_id": "receipt-1", "result_id": "result-1"}],
            },
            session_id=session_id,
            receipt_log=_receipt_log_with_result(session_id=session_id, note="   "),
            remove_invalid_citation_refs=cleanup,
        )


def test_hydrate_miner_response_payload_rejects_total_materialized_evidence_over_budget() -> None:
    session_id = uuid4()

    with pytest.raises(MinerResponsePayloadError):
        hydrate_miner_response_payload(
            {
                "text": "Answer",
                "citations": [{"receipt_id": "receipt-1", "result_id": "result-1"}],
            },
            session_id=session_id,
            receipt_log=_receipt_log_with_result(session_id=session_id, note=_source_text(120_001)),
        )


def test_hydrate_miner_response_payload_preserves_duplicate_and_unresolved_positions() -> None:
    """Future failure: hydration must not renumber positional citation pointers."""
    session_id = uuid4()
    source_text = _source_text()
    receipt_log = _receipt_log_with_result(session_id=session_id, note=source_text)

    response = hydrate_miner_response_payload(
        {
            "text": "Answer",
            "citations": [
                {"receipt_id": "receipt-1", "result_id": "result-1"},
                {"receipt_id": "missing", "result_id": "result-1"},
                {"receipt_id": "receipt-1", "result_id": "result-1"},
            ],
        },
        session_id=session_id,
        receipt_log=receipt_log,
    )

    resolved = AnswerCitation.model_validate(
        {
            "url": "https://example.com/source",
            "note": f"[slice 0:{len(source_text)}]\n{source_text}",
            "title": "Example source",
        }
    )
    assert response == Response(text="Answer", citations=(resolved, None, resolved))


def test_hydrate_miner_response_payload_preserves_every_soft_unresolved_class_as_null() -> None:
    """Future failure: soft unresolved refs must not disappear or weaken later citations."""
    session_id = uuid4()
    source_text = _source_text()
    valid_result = SearchToolResult(
        index=0,
        result_id="result-1",
        url="https://example.com/source",
        note=source_text,
        title="Example source",
    )
    receipt_log = InMemoryReceiptLog()
    _record_receipt(
        receipt_log,
        receipt_id="wrong-session",
        session_id=uuid4(),
        results=(valid_result,),
    )
    _record_receipt(
        receipt_log,
        receipt_id="unsuccessful",
        session_id=session_id,
        outcome=ToolCallOutcome.PROVIDER_ERROR,
        results=(valid_result,),
    )
    _record_receipt(
        receipt_log,
        receipt_id="non-citation-tool",
        session_id=session_id,
        tool="llm_chat",
        results=(valid_result,),
    )
    _record_receipt(
        receipt_log,
        receipt_id="not-referenceable",
        session_id=session_id,
        result_policy=ToolResultPolicy.LOG_ONLY,
        results=(valid_result,),
    )
    _record_receipt(
        receipt_log,
        receipt_id="missing-result",
        session_id=session_id,
        results=(valid_result,),
    )
    _record_receipt(
        receipt_log,
        receipt_id="wrong-result-type",
        session_id=session_id,
        results=(ToolResult(index=0, result_id="result-1"),),
    )
    _record_receipt(
        receipt_log,
        receipt_id="valid",
        session_id=session_id,
        results=(valid_result,),
    )

    response = hydrate_miner_response_payload(
        {
            "text": "Answer [[8]]",
            "citations": [
                {"receipt_id": "missing-receipt", "result_id": "result-1"},
                {"receipt_id": "wrong-session", "result_id": "result-1"},
                {"receipt_id": "unsuccessful", "result_id": "result-1"},
                {"receipt_id": "non-citation-tool", "result_id": "result-1"},
                {"receipt_id": "not-referenceable", "result_id": "result-1"},
                {"receipt_id": "missing-result", "result_id": "absent"},
                {"receipt_id": "wrong-result-type", "result_id": "result-1"},
                {"receipt_id": "valid", "result_id": "result-1"},
            ],
        },
        session_id=session_id,
        receipt_log=receipt_log,
    )

    resolved = AnswerCitation.model_validate(
        {
            "url": "https://example.com/source",
            "note": f"[slice 0:{len(source_text)}]\n{source_text}",
            "title": "Example source",
        }
    )
    assert response == Response(
        text="Answer [[8]]",
        citations=(None, None, None, None, None, None, None, resolved),
    )
    for receipt_id, result_id in (
        ("missing-receipt", "result-1"),
        ("wrong-session", "result-1"),
        ("unsuccessful", "result-1"),
        ("non-citation-tool", "result-1"),
        ("not-referenceable", "result-1"),
        ("missing-result", "absent"),
        ("wrong-result-type", "result-1"),
    ):
        with pytest.raises(MinerResponsePayloadError, match="unresolved citation"):
            hydrate_miner_response_payload(
                {"text": "[[1]]", "citations": [{"receipt_id": receipt_id, "result_id": result_id}]},
                session_id=session_id,
                receipt_log=receipt_log,
            )


def test_hydrate_miner_response_payload_preserves_existing_list_ingress_shape() -> None:
    response = hydrate_miner_response_payload(
        {"text": "Answer", "citations": []},
        session_id=uuid4(),
        receipt_log=InMemoryReceiptLog(),
    )

    assert response == Response(text="Answer")


def test_hydrate_miner_response_payload_rejects_whitespace_only_text() -> None:
    with pytest.raises(MinerResponsePayloadError):
        hydrate_miner_response_payload(
            {"text": "   "},
            session_id=uuid4(),
            receipt_log=InMemoryReceiptLog(),
        )


def test_hydrate_miner_response_payload_rejects_more_than_two_hundred_citations() -> None:
    with pytest.raises(ValidationError):
        hydrate_miner_response_payload(
            {
                "text": "Answer",
                "citations": [
                    {"receipt_id": f"receipt-{index}", "result_id": f"result-{index}"} for index in range(201)
                ],
            },
            session_id=uuid4(),
            receipt_log=InMemoryReceiptLog(),
        )


def test_hydrate_miner_response_payload_rejects_more_than_four_hundred_segments() -> None:
    with pytest.raises(ValidationError):
        hydrate_miner_response_payload(
            {
                "text": "Answer",
                "citations": [
                    {
                        "receipt_id": "receipt-1",
                        "result_id": "result-1",
                        "slices": [{"start": index * 100, "end": (index + 1) * 100} for index in range(401)],
                    }
                ],
            },
            session_id=uuid4(),
            receipt_log=InMemoryReceiptLog(),
        )


def test_hydrate_miner_response_payload_rejects_text_over_eighty_thousand_chars() -> None:
    with pytest.raises(ValidationError):
        hydrate_miner_response_payload(
            {"text": "x" * 80_001},
            session_id=uuid4(),
            receipt_log=InMemoryReceiptLog(),
        )


def test_hydrate_structured_output_and_citations() -> None:
    session_id = uuid4()
    source_text = "Primary source"
    response = hydrate_miner_response_payload(
        {
            "output": {"answer": [1, None, "  exact  "]},
            "citations": [{"receipt_id": "receipt-1", "result_id": "result-1"}],
        },
        query=Query(
            text="question",
            output_schema={
                "type": "object",
                "properties": {"answer": {"type": "array"}},
                "required": ["answer"],
            },
        ),
        session_id=session_id,
        receipt_log=_receipt_log_with_result(session_id=session_id, note=source_text),
    )

    assert response.output == {"answer": [1, None, "  exact  "]}
    assert response.text is None
    assert response.citations == (
        AnswerCitation.model_validate(
            {
                "url": "https://example.com/source",
                "note": f"[slice 0:{len(source_text)}]\n{source_text}",
                "title": "Example source",
            }
        ),
    )


@pytest.mark.parametrize("output_schema", ({"type": "null"}, {"const": None}))
def test_hydrate_structured_null_output(output_schema: dict[str, object]) -> None:
    response = hydrate_miner_response_payload(
        {"output": None},
        query=Query(text="question", output_schema=output_schema),
        session_id=uuid4(),
        receipt_log=InMemoryReceiptLog(),
    )

    assert response.output is None
    assert response.answer_text == "null"
    assert response.model_dump(mode="json", exclude_none=True) == {"output": None}


def test_hydration_preserves_optional_note_for_plain_and_structured_answers() -> None:
    prose = hydrate_miner_response_payload(
        {"text": "Answer", "note": "  Scope qualification.  "},
        query=Query(text="question"),
        session_id=uuid4(),
        receipt_log=InMemoryReceiptLog(),
    )
    structured = hydrate_miner_response_payload(
        {"output": {"answer": 1}, "note": "Structured correction."},
        query=Query(
            text="question",
            output_schema={
                "type": "object",
                "properties": {"answer": {"type": "integer"}},
                "required": ["answer"],
            },
        ),
        session_id=uuid4(),
        receipt_log=InMemoryReceiptLog(),
    )

    assert prose.note == "  Scope qualification.  "
    assert structured.note == "Structured correction."


def test_hydration_preserves_indented_note_for_pairwise_tie() -> None:
    from harnyx_commons.domain.miner_task import ReferenceAnswer
    from harnyx_commons.miner_task_scoring import _render_answer_for_judge
    from harnyx_miner_sdk.query import Response as SdkResponse

    indented_note = "    code()  "
    sdk_payload = SdkResponse(text="Answer", note=indented_note).model_dump(mode="json")
    hydrated = hydrate_miner_response_payload(
        sdk_payload,
        query=Query(text="question"),
        session_id=uuid4(),
        receipt_log=InMemoryReceiptLog(),
    )
    assert hydrated.note == indented_note
    rendered_cand = _render_answer_for_judge(position="first", answer=hydrated)
    rendered_ref = _render_answer_for_judge(
        position="first",
        answer=ReferenceAnswer(text="Answer", note=indented_note),
    )
    assert rendered_cand == rendered_ref
    assert rendered_cand["note"] == indented_note


@pytest.mark.parametrize("note", ["", "   ", "x" * 80_001])
def test_hydration_rejects_invalid_note(note: str) -> None:
    with pytest.raises(ValidationError):
        hydrate_miner_response_payload(
            {"text": "Answer", "note": note},
            query=Query(text="question"),
            session_id=uuid4(),
            receipt_log=InMemoryReceiptLog(),
        )


def test_hydration_note_cannot_repair_missing_or_invalid_required_answer() -> None:
    with pytest.raises(ValidationError, match="exactly one answer field"):
        hydrate_miner_response_payload(
            {"note": "The missing answer is 1."},
            query=Query(text="question"),
            session_id=uuid4(),
            receipt_log=InMemoryReceiptLog(),
        )
    with pytest.raises(MinerResponsePayloadError, match="does not match output schema"):
        hydrate_miner_response_payload(
            {"output": {"answer": "wrong"}, "note": "The valid answer is 1."},
            query=Query(
                text="question",
                output_schema={
                    "type": "object",
                    "properties": {"answer": {"type": "integer"}},
                    "required": ["answer"],
                },
            ),
            session_id=uuid4(),
            receipt_log=InMemoryReceiptLog(),
        )


@pytest.mark.parametrize(
    ("query", "payload"),
    [
        (Query(text="question"), {"output": {"answer": 1}}),
        (Query(text="question"), {"output": None}),
        (Query(text="question", output_schema={}), {"text": "answer"}),
        (Query(text="question", output_schema={"type": "array"}), {"output": {"answer": 1}}),
    ],
)
def test_hydration_rejects_wrong_mode_and_schema_mismatch(query: Query, payload: object) -> None:
    with pytest.raises(MinerResponsePayloadError):
        hydrate_miner_response_payload(
            payload,
            query=query,
            session_id=uuid4(),
            receipt_log=InMemoryReceiptLog(),
        )


def test_unparseable_huge_legacy_offset_keeps_whole_evidence() -> None:
    note = "[slice " + "9" * 5000 + ":10]\nsource"
    citation = AnswerCitation.model_validate({"url": "https://example.com", "note": note})
    assert citation.excerpts[0].text == note
    assert citation.excerpts[0].start is None


@pytest.mark.parametrize(
    ("schema", "output", "expected"),
    [
        ({"type": "integer"}, "private", 'output at "": expected integer, found string'),
        (
            {"properties": {"a~/b": {"items": {"type": "boolean"}}}},
            {"a~/b": [None]},
            '"/a~0~1b/0": expected boolean, found null',
        ),
        ({"required": ["title"]}, {}, 'missing required property "title"'),
        (
            {"additionalProperties": {"type": "integer"}},
            {"private": False},
            'under "": expected integer, found boolean',
        ),
        ({"propertyNames": {"pattern": "^x"}}, {"private": 1}, 'under "": a property name violates the schema'),
        ({"properties": {"answer": False}}, {"answer": "private"}, 'under "": a value is forbidden by the schema'),
        (
            {"properties": {"propertyNames": {"type": "integer"}}},
            {"propertyNames": "private"},
            'at "/propertyNames": expected integer, found string',
        ),
        (
            {"$ref": "#/examples/0", "examples": [{"type": ["string"] * 500}]},
            {},
            'at "": expected string, found object',
        ),
        ({"enum": ["private"]}, 3, "violates enum"),
        ({"oneOf": [{"type": "string"}, {"type": "null"}]}, {}, "violates oneOf"),
        ({"properties": {"private\n": {"type": "string"}}}, {"private\n": 1}, 'under ""'),
    ],
)
def test_schema_diagnostic_uses_only_bounded_schema_locations(schema, output, expected) -> None:
    with pytest.raises(MinerResponseSchemaError) as failure:
        hydrate_miner_response_payload(
            {"output": output},
            query=Query(text="q", output_schema=schema),
            session_id=uuid4(),
            receipt_log=InMemoryReceiptLog(),
        )
    message = failure.value.diagnostic
    assert message and expected in message
    assert "private" not in message
    assert len((message + "\n  Charged: $0.00").encode()) <= 1024


def test_only_schema_mismatch_is_recoverable_and_keeps_validation_feedback() -> None:
    query = Query(text="q", output_schema={"type": "array", "items": {"type": "string"}})
    with pytest.raises(MinerResponseSchemaError) as failure:
        hydrate_miner_response_payload(
            {"output": [1]}, query=query, session_id=uuid4(), receipt_log=InMemoryReceiptLog()
        )
    assert failure.value.output == [1]
    assert "1" in failure.value.feedback and "string" in failure.value.feedback
    for payload in ({"text": "wrong answer field"}, {"output": ["[[1]]"]}):
        with pytest.raises(MinerResponsePayloadError) as ordinary:
            hydrate_miner_response_payload(payload, query=query, session_id=uuid4(), receipt_log=InMemoryReceiptLog())
        assert not isinstance(ordinary.value, MinerResponseSchemaError)


@pytest.mark.parametrize("broken", [False, True])
@pytest.mark.parametrize(
    "payload,query,events,error",
    [
        ({"text": "answer", "extra": True}, Query(text="q"), [("basic", True)], ValidationError),
        ({"text": "answer"}, Query(text="q", output_schema={}), [("basic", True)], MinerResponsePayloadError),
        (
            {"output": 1, "note": "[[2]]"},
            Query(text="q", output_schema={"type": "string"}),
            [("basic", False), ("answer", None), ("schema", True)],
            MinerResponseSchemaError,
        ),
        (
            {"text": "answer [[2]]"},
            Query(text="q"),
            [("basic", False), ("answer", None), ("citations", None)],
            MinerResponsePayloadError,
        ),
        ({"text": "answer"}, Query(text="q"), [("basic", False), ("answer", None), ("citations", None)], None),
    ],
)
def test_observations_preserve_validation_order_and_cannot_change_acceptance(broken, payload, query, events, error):
    """Instrumentation errors cannot turn rejected output into success or valid output into failure."""
    recorded = []

    class Observer:
        def basic(self, *, invalid):
            self.record("basic", invalid)

        def schema(self, *, invalid):
            self.record("schema", invalid)

        def answer(self, values):
            self.record("answer", None)

        def citations(self, values, citations):
            self.record("citations", None)

        def record(self, name, value):
            recorded.append((name, value))
            if broken:
                raise RuntimeError("measurement only")

    kwargs = dict(query=query, session_id=uuid4(), receipt_log=InMemoryReceiptLog())
    if error is None:
        assert _hydrate_miner_response_payload(
            payload, observer=Observer(), **kwargs
        ) == _hydrate_miner_response_payload(payload, **kwargs)
    else:
        with pytest.raises(error) as observed:
            _hydrate_miner_response_payload(payload, observer=Observer(), **kwargs)
        with pytest.raises(error) as original:
            _hydrate_miner_response_payload(payload, **kwargs)
        assert str(observed.value) == str(original.value)
    assert recorded == events


def test_client_endpoint_hydration_rejects_forged_and_unused_citations_before_schema() -> None:
    from harnyx_commons.application.miner_response_hydration import hydrate_client_endpoint_response_payload

    query = Query(
        text="q",
        output_schema={"type": "object", "properties": {"v": {"type": "integer"}}, "required": ["v"]},
    )
    session_id = uuid4()
    receipt_log = InMemoryReceiptLog()
    # Both referenced and unused forged citations must fail as MinerResponsePayloadError, NOT MinerResponseSchemaError,
    # even when the structured output violates the schema.
    for payload in (
        {
            "output": {"v": "not-an-int"},
            "citations": [{"receipt_id": "forged", "result_id": "missing"}],
        },
        {
            "output": {"v": "not-an-int [[1]]"},
            "citations": [{"receipt_id": "forged", "result_id": "missing"}],
        },
    ):
        with pytest.raises(MinerResponsePayloadError, match="does not resolve") as exc_info:
            hydrate_client_endpoint_response_payload(
                payload,
                query=query,
                session_id=session_id,
                receipt_log=receipt_log,
            )
        assert not isinstance(exc_info.value, MinerResponseSchemaError)


def test_client_endpoint_hydration_classifies_schema_before_cleanup_and_cleanup_never_triggers_repair() -> None:
    from harnyx_commons.application.miner_response_hydration import hydrate_client_endpoint_response_payload

    query = Query(
        text="q",
        output_schema={
            "type": "object",
            "properties": {"summary": {"type": "string", "minLength": 5}},
            "required": ["summary"],
        },
    )
    session_id = uuid4()
    receipt_log = InMemoryReceiptLog()
    receipt_log.record(
        ToolCall(
            receipt_id="rcpt-1",
            session_id=session_id,
            uid=0,
            tool="search_web",
            issued_at=datetime.now(UTC),
            outcome=ToolCallOutcome.OK,
            details=ToolCallDetails(
                request_hash="hash-1",
                results=(
                    SearchToolResult(
                        index=0,
                        result_id="res-1",
                        url="https://example.com/a",
                        note="A" * 120,
                        title="Example",
                    ),
                ),
                result_policy=ToolResultPolicy.REFERENCEABLE,
            ),
        )
    )
    # Valid citation + schema failure raises MinerResponseSchemaError.
    with pytest.raises(MinerResponseSchemaError):
        hydrate_client_endpoint_response_payload(
            {
                "output": {"summary": "hi"},
                "citations": [{"receipt_id": "rcpt-1", "result_id": "res-1"}],
            },
            query=query,
            session_id=session_id,
            receipt_log=receipt_log,
        )
    # Schema passes before cleanup, cleanup strips invalid inline [[9]], and valid answer succeeds.
    cleaned = hydrate_client_endpoint_response_payload(
        {
            "output": {"summary": "valid text [[1]] [[9]]"},
            "citations": [{"receipt_id": "rcpt-1", "result_id": "res-1"}],
        },
        query=query,
        session_id=session_id,
        receipt_log=receipt_log,
    )
    assert cleaned.output == {"summary": "valid text [[1]] "}
    assert len(cleaned.citations) == 1
    # Plain-text answer containing ONLY an invalid inline marker becomes empty after cleanup ->
    # MinerResponsePayloadError, NOT MinerResponseSchemaError.
    with pytest.raises(MinerResponsePayloadError) as cleanup_err:
        hydrate_client_endpoint_response_payload(
            {"text": "[[9]]"},
            query=Query(text="q"),
            session_id=session_id,
            receipt_log=receipt_log,
        )
    assert not isinstance(cleanup_err.value, MinerResponseSchemaError)
