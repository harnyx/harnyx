"""Self-contained unit and fixture tests for pure-Python RFC 9535 structured-output projection."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from harnyx_commons.domain.miner_task import Query, ReferenceAnswer, ReferenceAnswerRubric, Response
from harnyx_commons.miner_task_fast_scoring import (
    FastJudgeAssessment,
    build_fast_judge_messages,
    build_fast_score_evidence,
)
from harnyx_commons.structured_output_projection import (
    FkIntegrityViolation,
    LocalIdJoinSpec,
    ProjectionExpansionLimitError,
    ProjectionSpecError,
    StructuredOutputProjectionSpec,
    _prune_subsumed_paths,
    parse_jsonpath,
    project_document_for_f1,
    typed_key,
)
from harnyx_miner_sdk.structured_output import (
    compact_json,
    validate_output_against_schema,
    validate_output_schema,
)


def _make_clean_fixtures() -> list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]]:
    """Reproduce Fixtures 01-07 (clean projection with zero FK integrity violations)."""
    return [
        (
            "01_flat_array_wildcard",
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "vessels": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "tonnage_evidence": {"type": "string"},
                            },
                        },
                    },
                    "archive_note": {"type": "string"},
                },
            },
            {
                "version": "v1",
                "target_paths": ["$.vessels[*].name"],
                "context_paths": [],
                "local_id_joins": [],
                "rationale": "Direct flat array extraction.",
            },
            {
                "vessels": [
                    {"name": "SS Vyner Brooke", "tonnage_evidence": "Built 1928."},
                    {"name": "SS Rajah Brooke", "tonnage_evidence": "Built 1889."},
                ],
                "archive_note": "Excluded narrative.",
            },
            {
                "vessels": [
                    {"name": "SS Vyner Brooke"},
                    {"name": "SS Rajah Brooke"},
                ]
            },
        ),
        (
            "02_nested_array_wildcard",
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "groups": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "group_note": {"type": "string"},
                                "entries": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "label": {"type": "string"},
                                            "source": {"type": "string"},
                                        },
                                    },
                                },
                            },
                        },
                    }
                },
            },
            {
                "version": "v1",
                "target_paths": ["$.groups[*].entries[*].label"],
                "context_paths": [],
                "local_id_joins": [],
                "rationale": "Nested wildcard extraction.",
            },
            {
                "groups": [
                    {
                        "group_note": "drop",
                        "entries": [
                            {"label": "A1", "source": "s1"},
                            {"label": "A2", "source": "s2"},
                        ],
                    },
                    {
                        "group_note": "drop",
                        "entries": [{"label": "B1", "source": "s3"}],
                    },
                ]
            },
            {
                "groups": [
                    {"entries": [{"label": "A1"}, {"label": "A2"}]},
                    {"entries": [{"label": "B1"}]},
                ]
            },
        ),
        (
            "03_pattern_properties_wildcard",
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "songs": {
                        "type": "object",
                        "patternProperties": {
                            "^s[0-9]+$": {
                                "type": "object",
                                "properties": {
                                    "song_title": {"type": "string"},
                                    "catalog_notes": {"type": "string"},
                                },
                            }
                        },
                    }
                },
            },
            {
                "version": "v1",
                "target_paths": ["$.songs.*.song_title"],
                "context_paths": [],
                "local_id_joins": [],
                "rationale": "PatternProperties map wildcard extraction.",
            },
            {
                "songs": {
                    "s1": {"song_title": "Song One", "catalog_notes": "drop"},
                    "s2": {"song_title": "Song Two", "catalog_notes": "drop"},
                }
            },
            {
                "songs": {
                    "s1": {"song_title": "Song One"},
                    "s2": {"song_title": "Song Two"},
                }
            },
        ),
        (
            "04_list_join_one_to_one",
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "selected_ids": {"type": "array", "items": {"type": "string"}},
                    "people": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "person_id": {"type": "string"},
                                "display_name": {"type": "string"},
                                "notes": {"type": "string"},
                            },
                        },
                    },
                },
            },
            {
                "version": "v1",
                "target_paths": [],
                "context_paths": [],
                "local_id_joins": [
                    {
                        "source_id_path": "$.selected_ids[*]",
                        "lookup_collection_path": "$.people[*]",
                        "lookup_id_field": "person_id",
                        "lookup_extract_fields": ["display_name"],
                        "context_fields": [],
                        "label": "selected_people",
                    }
                ],
                "rationale": "1:1 list join excluding unlinked distractors.",
            },
            {
                "selected_ids": ["p1", "p3"],
                "people": [
                    {"person_id": "p1", "display_name": "Alice", "notes": "drop"},
                    {"person_id": "p2", "display_name": "Unlinked Distractor", "notes": "drop"},
                    {"person_id": "p3", "display_name": "Bob", "notes": "drop"},
                ],
            },
            {
                "_resolved_selected_people": [
                    {"_source_id": "p1", "display_name": "Alice"},
                    {"_source_id": "p3", "display_name": "Bob"},
                ]
            },
        ),
        (
            "05_list_join_many_to_one",
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "objects": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "credits": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {"personKey": {"type": "string"}},
                                    },
                                }
                            },
                        },
                    },
                    "creditedPeople": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "personKey": {"type": "string"},
                                "creditedName": {"type": "string"},
                            },
                        },
                    },
                },
            },
            {
                "version": "v1",
                "target_paths": [],
                "context_paths": [],
                "local_id_joins": [
                    {
                        "source_id_path": "$.objects[*].credits[*].personKey",
                        "lookup_collection_path": "$.creditedPeople[*]",
                        "lookup_id_field": "personKey",
                        "lookup_extract_fields": ["creditedName"],
                        "context_fields": [],
                        "label": "fieldworkers",
                    }
                ],
                "rationale": "Many-to-one nested join with non-_id key name.",
            },
            {
                "objects": [
                    {"credits": [{"personKey": "k1"}, {"personKey": "k2"}]},
                    {"credits": [{"personKey": "k1"}]},
                ],
                "creditedPeople": [
                    {"personKey": "k1", "creditedName": "Formozov"},
                    {"personKey": "k2", "creditedName": "Autlev"},
                    {"personKey": "k3", "creditedName": "Unlinked"},
                ],
            },
            {
                "_resolved_fieldworkers": [
                    {"_source_id": "k1", "creditedName": "Formozov"},
                    {"_source_id": "k2", "creditedName": "Autlev"},
                    {"_source_id": "k1", "creditedName": "Formozov"},
                ]
            },
        ),
        (
            "06_dict_dollar_key_join",
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "appearances": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"song_id": {"type": "string"}},
                        },
                    },
                    "songs": {
                        "type": "object",
                        "patternProperties": {
                            "^s[0-9]+$": {
                                "type": "object",
                                "properties": {"song_title": {"type": "string"}},
                            }
                        },
                    },
                },
            },
            {
                "version": "v1",
                "target_paths": [],
                "context_paths": [],
                "local_id_joins": [
                    {
                        "source_id_path": "$.appearances[*].song_id",
                        "lookup_collection_path": "$.songs.*",
                        "lookup_id_field": "$key",
                        "lookup_extract_fields": ["song_title"],
                        "context_fields": [],
                        "label": "songs",
                    }
                ],
                "rationale": "Map $key join excluding unlinked map entries.",
            },
            {
                "appearances": [{"song_id": "s1"}, {"song_id": "s2"}],
                "songs": {
                    "s1": {"song_title": "Track A"},
                    "s2": {"song_title": "Track B"},
                    "s99": {"song_title": "Unlinked Track"},
                },
            },
            {
                "_resolved_songs": [
                    {"_source_id": "s1", "song_title": "Track A"},
                    {"_source_id": "s2", "song_title": "Track B"},
                ]
            },
        ),
        (
            "07_repeated_local_ids_across_parents",
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "matches": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"app_ids": {"type": "array", "items": {"type": "string"}}},
                        },
                    },
                    "apps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "app_id": {"type": "string"},
                                "mark": {"type": "string"},
                            },
                        },
                    },
                },
            },
            {
                "version": "v1",
                "target_paths": [],
                "context_paths": [],
                "local_id_joins": [
                    {
                        "source_id_path": "$.matches[*].app_ids[*]",
                        "lookup_collection_path": "$.apps[*]",
                        "lookup_id_field": "app_id",
                        "lookup_extract_fields": ["mark"],
                        "context_fields": [],
                        "label": "marks",
                    }
                ],
                "rationale": "Nested scalar-ID array across multiple parents.",
            },
            {
                "matches": [
                    {"app_ids": ["A1", "A2"]},
                    {"app_ids": ["A2", "A3"]},
                ],
                "apps": [
                    {"app_id": "A1", "mark": "Betaxin"},
                    {"app_id": "A2", "mark": "Fuadin"},
                    {"app_id": "A3", "mark": "Gardan"},
                ],
            },
            {
                "_resolved_marks": [
                    {"_source_id": "A1", "mark": "Betaxin"},
                    {"_source_id": "A2", "mark": "Fuadin"},
                    {"_source_id": "A2", "mark": "Fuadin"},
                    {"_source_id": "A3", "mark": "Gardan"},
                ]
            },
        ),
    ]


@pytest.mark.parametrize(
    ("fixture_id", "schema", "raw_spec", "input_doc", "expected_output"),
    _make_clean_fixtures(),
    ids=[row[0] for row in _make_clean_fixtures()],
)
def test_fixtures_01_to_07_clean_projection(
    fixture_id: str,
    schema: dict[str, Any],
    raw_spec: dict[str, Any],
    input_doc: dict[str, Any],
    expected_output: dict[str, Any],
) -> None:
    validate_output_schema(schema)
    validate_output_against_schema(input_doc, schema)
    spec = StructuredOutputProjectionSpec.model_validate(raw_spec)

    result = project_document_for_f1(input_doc, spec, require_reference_integrity=True)
    assert result.projected_for_judge == expected_output, fixture_id
    assert result.fk_violations == (), fixture_id


def test_fixture_08_duplicate_lookup_id_conflict_strips_marker_and_emits_typed_violation() -> None:
    spec = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.selected_ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="person_id",
                lookup_extract_fields=("display_name",),
                label="selected_people",
            ),
        ),
        rationale="Duplicate lookup ID conflict visibility.",
    )
    doc = {
        "selected_ids": ["p1", "p2"],
        "people": [
            {"person_id": "p1", "display_name": "True Name"},
            {"person_id": "p1", "display_name": "Conflicting Wrong Name"},
            {"person_id": "p2", "display_name": "Unique Person"},
        ],
    }

    result = project_document_for_f1(doc, spec)
    assert result.projected_for_judge == {
        "_resolved_selected_people": [{"_source_id": "p2", "display_name": "Unique Person"}]
    }
    assert "_duplicate_lookup_id" not in json.dumps(result.projected_for_judge)
    assert "conflicting_entries" not in json.dumps(result.projected_for_judge)
    assert result.fk_violations == (
        FkIntegrityViolation(kind="fk_duplicate", join_index=0, type_tag="str", raw_id="p1"),
    )


def test_fixture_09_mixed_type_key_mismatch_distinguishes_int_str_and_bool() -> None:
    spec = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.selected_ids[*]",
                lookup_collection_path="$.items[*]",
                lookup_id_field="id",
                lookup_extract_fields=("name",),
                label="items",
            ),
        ),
        rationale="Strict typed key matching.",
    )
    doc = {
        "selected_ids": [1, "1", True],
        "items": [{"id": 1, "name": "Numeric One"}],
    }

    result = project_document_for_f1(doc, spec)
    assert result.projected_for_judge == {"_resolved_items": [{"_source_id": 1, "name": "Numeric One"}]}
    assert "_unresolved_id" not in json.dumps(result.projected_for_judge)
    assert result.fk_violations == (
        FkIntegrityViolation(kind="fk_unresolved", join_index=0, type_tag="bool", raw_id=True),
        FkIntegrityViolation(kind="fk_unresolved", join_index=0, type_tag="str", raw_id="1"),
    )


def test_fixture_10_dangling_unresolved_id_strips_marker_and_emits_typed_violation() -> None:
    spec = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.selected_ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="person_id",
                lookup_extract_fields=("display_name",),
                label="selected_people",
            ),
        ),
        rationale="Dangling unresolved ID marker.",
    )
    doc = {
        "selected_ids": ["p1", "p999"],
        "people": [{"person_id": "p1", "display_name": "Alice"}],
    }

    result = project_document_for_f1(doc, spec)
    assert result.projected_for_judge == {"_resolved_selected_people": [{"_source_id": "p1", "display_name": "Alice"}]}
    assert "_unresolved_id" not in json.dumps(result.projected_for_judge)
    assert result.fk_violations == (
        FkIntegrityViolation(kind="fk_unresolved", join_index=0, type_tag="str", raw_id="p999"),
    )


def test_fixture_11_legacy_null_projection_spec_bypasses_projection_completely() -> None:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "evidence": {"type": "string"},
        },
    }
    doc = {"answer": "42", "evidence": "Legacy full payload preserved."}
    query = Query(text="What is the answer?", output_schema=schema, fast=True)
    ref = ReferenceAnswer(
        text=compact_json(doc),
        note="Legacy note preserved.",
        rubric=ReferenceAnswerRubric(answer_components=("42",), scope="Exact number.", projection_spec=None),
    )
    miner = Response(output=doc)

    messages = build_fast_judge_messages(query=query, reference_answer=ref, miner_response=miner)
    payload = json.loads(messages.user_prompt.removeprefix("Payload:\n"))

    assert json.loads(payload["reference_answer"]) == doc
    assert json.loads(payload["miner_answer"]) == doc
    assert payload["output_contract"] == schema
    assert payload["reference_note"] == "Legacy note preserved."
    assert messages.fk_violations == ()


def test_fixture_12_mixed_fk_errors_and_unrelated_excess_are_order_independent() -> None:
    spec = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.selected_ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="person_id",
                lookup_extract_fields=("display_name",),
                label="join0",
            ),
        ),
        rationale="Mixed duplicate + dangling FK integrity attribution fixture.",
    )
    doc = {
        "selected_ids": ["p1", "p2", "p999"],
        "people": [
            {"person_id": "p1", "display_name": "Alice"},
            {"person_id": "p1", "display_name": "Fake Alice"},
            {"person_id": "p2", "display_name": "Bob"},
        ],
    }

    result = project_document_for_f1(doc, spec)
    assert result.projected_for_judge == {"_resolved_join0": [{"_source_id": "p2", "display_name": "Bob"}]}
    assert result.fk_violations == (
        FkIntegrityViolation(kind="fk_duplicate", join_index=0, type_tag="str", raw_id="p1"),
        FkIntegrityViolation(kind="fk_unresolved", join_index=0, type_tag="str", raw_id="p999"),
    )

    assessment_unrelated = FastJudgeAssessment.model_validate(
        {
            "expected_components": [
                {"component_id": "c1", "status": "correct"},
                {"component_id": "c2", "status": "correct"},
            ],
            "excessive_components": [{"component_id": "extra_fake_person"}],
        }
    )
    ev_fwd = build_fast_score_evidence(
        assessment_unrelated,
        expected_component_ids=("c1", "c2"),
        fk_violations=result.fk_violations,
    )
    ev_rev = build_fast_score_evidence(
        assessment_unrelated,
        expected_component_ids=("c1", "c2"),
        fk_violations=tuple(reversed(result.fk_violations)),
    )
    assert ev_fwd == ev_rev
    assert [item.component_id for item in ev_fwd.excessive_components] == [
        "extra_fake_person",
        "fk_duplicate:j0:str:p1",
        "fk_unresolved:j0:str:p999",
    ]
    assert ev_fwd.computed_f1 == pytest.approx(round(2 * (2 / 5) * 1.0 / (2 / 5 + 1.0), 6))


def test_parse_jsonpath_supports_minimal_rfc9535_subset_and_rejects_disallowed_forms() -> None:
    assert len(parse_jsonpath("$.vessels[*].name")) == 3
    assert len(parse_jsonpath("$.songs.*.song_title")) == 3
    assert len(parse_jsonpath("$.root")) == 1
    assert len(parse_jsonpath("$[*].name")) == 2

    invalid_paths = (
        "",
        "vessels[*].name",
        "$",
        "$..name",
        "$.a..b",
        "$.a.",
        "$.a[",
        "$.a[0]",
        "$.a[01]",
        f"$.a[{'9' * 4400}]",
        "$.a[-1]",
        "$.a[0:2]",
        "$.a[0,1]",
        "$.a['key']",
        '$.a["key"]',
        "$.a['special]key']",
        '$.items[?@.status == "active"].label',
        "$.items[?@.flag != false].label",
        "$.a[?@.x == 1]",
        "$.a[?@.x > 1]",
        "$.a[?@.x == 1 && @.y == 2]",
        "$.a[?@.x.y == 1]",
        "$.a[?length(@.x) > 0]",
        "$.a['unclosed]",
        "$.a['ok'extra]",
    )
    for bad in invalid_paths:
        with pytest.raises(ProjectionSpecError):
            parse_jsonpath(bad)


def test_multi_join_and_context_paths_projection() -> None:
    spec = StructuredOutputProjectionSpec(
        target_paths=("$.entries[*].title",),
        context_paths=("$.entries[*].active",),
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.entries[*].author_id",
                lookup_collection_path="$.people[*]",
                lookup_id_field="person_id",
                lookup_extract_fields=("display_name", "tags"),
                label="authors",
            ),
            LocalIdJoinSpec(
                source_id_path="$.entries[*].reviewer_id",
                lookup_collection_path="$.reviewers.*",
                lookup_id_field=None,
                lookup_extract_fields=("display_name",),
                label="reviewers",
            ),
        ),
    )

    doc = {
        "entries": [
            {"active": True, "title": "Kept", "author_id": "p1", "reviewer_id": "r1"},
        ],
        "people": [
            {"person_id": "p1", "display_name": "Ada", "tags": ["lead"]},
            {"person_id": "p2", "display_name": "Ignored", "tags": ["other"]},
        ],
        "reviewers": {
            "r1": {"person_id": "r1", "display_name": "Grace", "tags": ["rev"]},
            "r2": {"person_id": "r2", "display_name": "Other", "tags": ["rev"]},
        },
    }
    result = project_document_for_f1(doc, spec, require_reference_integrity=True)
    assert result.fk_violations == ()
    assert result.projected_for_judge == {
        "entries": [{"title": "Kept", "active": True}],
        "_resolved_local_id_joins": {
            "authors": [{"_source_id": "p1", "display_name": "Ada", "tags": ["lead"]}],
            "reviewers": [{"_source_id": "r1", "display_name": "Grace"}],
        },
    }


def test_fail_closed_validation_rejects_empty_nonresolving_duplicate_label_and_bad_dollar_key() -> None:
    ref_doc = {"ids": ["1"], "items": [{"id": "1", "name": "A"}]}
    bad_specs = [
        StructuredOutputProjectionSpec(),
        StructuredOutputProjectionSpec(target_paths=("$.missing[*].name",)),
        StructuredOutputProjectionSpec(
            local_id_joins=(
                LocalIdJoinSpec(
                    source_id_path="$.ids[*]",
                    lookup_collection_path="$.items[*]",
                    lookup_id_field="missing_id",
                    lookup_extract_fields=("name",),
                ),
            )
        ),
        StructuredOutputProjectionSpec(
            local_id_joins=(
                LocalIdJoinSpec(
                    source_id_path="$.ids[*]",
                    lookup_collection_path="$.items[*]",
                    lookup_id_field="$key",
                    lookup_extract_fields=("name",),
                ),
            )
        ),
        StructuredOutputProjectionSpec(
            local_id_joins=(
                LocalIdJoinSpec(
                    source_id_path="$.ids[*]",
                    lookup_collection_path="$.items[*]",
                    lookup_id_field="id",
                    lookup_extract_fields=("name",),
                    label="dup",
                ),
                LocalIdJoinSpec(
                    source_id_path="$.ids[*]",
                    lookup_collection_path="$.items[*]",
                    lookup_id_field="id",
                    lookup_extract_fields=("name",),
                    label="dup",
                ),
            )
        ),
    ]
    for bad in bad_specs:
        with pytest.raises(ProjectionSpecError):
            project_document_for_f1(ref_doc, bad, require_reference_integrity=True)


def test_typed_key_and_fk_violation_strict_validation() -> None:
    assert typed_key(True) == ("bool", True)
    assert typed_key(1) == ("int", 1)
    assert typed_key(1.0) == ("float", 1.0)
    assert typed_key("1") == ("str", "1")
    assert typed_key(True) != typed_key(1)
    assert typed_key(1) != typed_key("1")
    assert typed_key(None) is None
    assert typed_key(float("nan")) is None

    with pytest.raises(ValidationError):
        FkIntegrityViolation(kind="fk_unresolved", join_index=0, type_tag="int", raw_id=True)
    with pytest.raises(ValidationError):
        FkIntegrityViolation(kind="fk_unresolved", join_index=0, type_tag="str", raw_id=1)
    with pytest.raises(ValidationError):
        FkIntegrityViolation(kind="fk_unresolved", join_index=0, type_tag="float", raw_id=float("inf"))
    with pytest.raises(ValidationError):
        FkIntegrityViolation(
            kind="fk_unresolved",
            join_index=0,
            type_tag="str",
            raw_id="p1",
            linked_component_id="   ",
        )


def test_join_expansion_amplification_bomb_raises_limit_error_before_exceeding_cap() -> None:
    spec = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.selected_ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="person_id",
                lookup_extract_fields=("display_name",),
                label="people",
            ),
        )
    )
    # ~3KB valid input that would amplify to >1MB when expanded naively (500 x ~2KB).
    bomb_doc = {
        "selected_ids": ["p1"] * 500,
        "people": [{"person_id": "p1", "display_name": "A" * 2_000}],
    }
    assert len(compact_json(bomb_doc)) < 5_000

    with pytest.raises(ProjectionExpansionLimitError, match="80000"):
        project_document_for_f1(bomb_doc, spec)


def test_sentinel_key_in_untrusted_json_and_recursive_reserved_fk_marker_stripping() -> None:
    # (a) Untrusted JSON containing internal sentinel key name at $.a must not crash or misinterpret as list.
    sentinel_spec = StructuredOutputProjectionSpec(target_paths=("$.a",))
    sentinel_doc = {"a": {"__harnyx_sparse_list__": 1}}
    sentinel_result = project_document_for_f1(sentinel_doc, sentinel_spec)
    assert sentinel_result.projected_for_judge == {"a": {"__harnyx_sparse_list__": 1}}

    # (b) Untrusted JSON smuggling _duplicate_lookup_id / _unresolved_id in projected subtrees is stripped recursively.
    smuggle_spec = StructuredOutputProjectionSpec(
        target_paths=("$.a",),
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.selected_ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="person_id",
                lookup_extract_fields=("meta",),
                label="people",
            ),
        ),
    )
    smuggle_doc = {
        "a": {
            "keep": "value",
            "_duplicate_lookup_id": "fake_dup",
            "nested": [{"_unresolved_id": "fake_missing", "ok": True}],
        },
        "selected_ids": ["p1"],
        "people": [
            {
                "person_id": "p1",
                "meta": {"name": "Alice", "_unresolved_id": "smuggled", "_duplicate_lookup_id": "smuggled"},
            }
        ],
    }
    smuggle_result = project_document_for_f1(smuggle_doc, smuggle_spec)
    assert smuggle_result.fk_violations == ()
    assert smuggle_result.projected_for_judge == {
        "a": {"keep": "value", "nested": [{"ok": True}]},
        "_resolved_people": [{"_source_id": "p1", "meta": {"name": "Alice"}}],
    }
    serialized = json.dumps(smuggle_result.projected_for_judge)
    assert "_duplicate_lookup_id" not in serialized
    assert "_unresolved_id" not in serialized


def test_ancestor_and_descendant_target_paths_preserve_whole_ancestor_in_both_orders() -> None:
    doc = {"a": [{"x": "x1", "y": "y1"}, {"x": "x2", "y": "y2"}]}
    spec_parent_first = StructuredOutputProjectionSpec(target_paths=("$.a", "$.a[*].x"))
    spec_child_first = StructuredOutputProjectionSpec(target_paths=("$.a[*].x", "$.a"))

    assert project_document_for_f1(doc, spec_parent_first, require_reference_integrity=True).projected_for_judge == doc
    assert project_document_for_f1(doc, spec_child_first, require_reference_integrity=True).projected_for_judge == doc


def test_missing_field_is_not_conflated_with_explicit_null() -> None:
    spec = StructuredOutputProjectionSpec(target_paths=("$.opt",))
    assert project_document_for_f1({}, spec).projected_for_judge == {}
    assert project_document_for_f1({"opt": None}, spec).projected_for_judge == {"opt": None}


def test_aggregate_fk_violation_amplification_bomb_raises_limit_error_and_dedups_repeated_ids() -> None:
    joins = tuple(
        LocalIdJoinSpec(
            source_id_path="$.ids[*]",
            lookup_collection_path="$.people[*]",
            lookup_id_field="id",
            lookup_extract_fields=("name",),
            label=f"j{idx}",
        )
        for idx in range(20)
    )
    spec = StructuredOutputProjectionSpec(local_id_joins=joins)

    compact_ids = [f"{idx:x}" for idx in range(1_000)]
    bomb_doc = {"ids": compact_ids, "people": []}
    assert len(compact_json(bomb_doc)) <= 6_000

    with pytest.raises(ProjectionExpansionLimitError, match="80000"):
        project_document_for_f1(bomb_doc, spec)

    repeated_doc = {"ids": ["p999"] * 1_000, "people": []}
    repeated_res = project_document_for_f1(repeated_doc, spec)
    assert len(repeated_res.fk_violations) == 20


def test_direct_join_extraction_of_reserved_fk_marker_keys_is_rejected() -> None:
    for bad_join in (
        LocalIdJoinSpec(
            source_id_path="$.ids[*]",
            lookup_collection_path="$.people[*]",
            lookup_id_field="id",
            lookup_extract_fields=("_unresolved_id",),
            label="bad_extract_unresolved",
        ),
        LocalIdJoinSpec(
            source_id_path="$.ids[*]",
            lookup_collection_path="$.people[*]",
            lookup_id_field="id",
            lookup_extract_fields=("_duplicate_lookup_id",),
            label="bad_extract_dup",
        ),
        LocalIdJoinSpec(
            source_id_path="$.ids[*]",
            lookup_collection_path="$.people[*]",
            lookup_id_field="id",
            lookup_extract_fields=("name",),
            context_fields=("_unresolved_id",),
            label="bad_ctx_unresolved",
        ),
        LocalIdJoinSpec(
            source_id_path="$.ids[*]",
            lookup_collection_path="$.people[*]",
            lookup_id_field="id",
            lookup_extract_fields=("name",),
            context_fields=("_duplicate_lookup_id",),
            label="bad_ctx_dup",
        ),
    ):
        spec = StructuredOutputProjectionSpec(local_id_joins=(bad_join,))
        with pytest.raises(ProjectionSpecError, match="reserved FK marker field"):
            project_document_for_f1({"ids": ["p1"], "people": [{"id": "p1", "name": "Alice"}]}, spec)


def test_reserved_fk_marker_join_labels_rejected_fail_closed_single_and_multi_join() -> None:
    """Join labels matching _RESERVED_FK_MARKER_KEYS fail closed with ProjectionSpecError."""
    valid_join = LocalIdJoinSpec(
        source_id_path="$.ids[*]",
        lookup_collection_path="$.people[*]",
        lookup_id_field="id",
        lookup_extract_fields=("name",),
        label="people",
    )
    doc = {"ids": ["p1"], "people": [{"id": "p1", "name": "Ada"}]}

    for reserved_label in ("_unresolved_id", "_duplicate_lookup_id"):
        bad_join = LocalIdJoinSpec(
            source_id_path="$.ids[*]",
            lookup_collection_path="$.people[*]",
            lookup_id_field="id",
            lookup_extract_fields=("name",),
            label=reserved_label,
        )
        for spec in (
            StructuredOutputProjectionSpec(local_id_joins=(bad_join,)),
            StructuredOutputProjectionSpec(local_id_joins=(valid_join, bad_join)),
        ):
            with pytest.raises(ProjectionSpecError, match="reserved FK marker label"):
                project_document_for_f1(doc, spec)


def test_linear_time_subsumption_and_projection_on_2400_paths() -> None:
    import time

    group_count = 60
    leaf_count = 40
    paths = [f"$.g{i}.f{j}" for i in range(group_count) for j in range(leaf_count)]
    assert len(paths) == 2_400
    # Add ancestor $.g0 (subsuming all 40 $.g0.f*) and wildcard $.wide.* (subsuming $.wide.k1.v).
    paths.extend(["$.g0", "$.wide.k1.v", "$.wide.*"])
    spec = StructuredOutputProjectionSpec(target_paths=tuple(paths))
    doc: dict[str, Any] = {
        "g0": {"f0": "v0", "f1": "v1"},
        "g1": {"f0": "kept"},
        "wide": {"k1": {"v": "w1"}, "k2": {"v": "w2"}},
    }

    prune_started = time.monotonic()
    pruned = _prune_subsumed_paths(paths)
    prune_elapsed = time.monotonic() - prune_started
    assert prune_elapsed < 1.0, f"Expected <1.0s for 2,400-path subsumption pruning, took {prune_elapsed:.3f}s"
    assert len(pruned) < len(paths)

    started = time.monotonic()
    result = project_document_for_f1(doc, spec)
    elapsed = time.monotonic() - started

    assert elapsed < 3.0, f"Expected <3.0s for 2,400-path projection, took {elapsed:.3f}s"
    assert result.projected_for_judge == doc
    assert result.fk_violations == ()


def test_array_position_preservation_for_optional_fields_nested_arrays_and_budget() -> None:
    """Unpopulated array slots keep containers and index positions and stay budget-bounded."""
    ranked_spec = StructuredOutputProjectionSpec(target_paths=("$.ranked[*].name",))
    first_blank = project_document_for_f1({"ranked": [{"note": "drop"}, {"name": "Bob"}]}, ranked_spec)
    second_blank = project_document_for_f1({"ranked": [{"name": "Bob"}, {"note": "drop"}]}, ranked_spec)
    assert first_blank.projected_for_judge == {"ranked": [{}, {"name": "Bob"}]}
    assert second_blank.projected_for_judge == {"ranked": [{"name": "Bob"}, {}]}
    assert first_blank.projected_for_judge != second_blank.projected_for_judge

    empty_res = project_document_for_f1({"ranked": []}, ranked_spec)
    assert empty_res.projected_for_judge == {"ranked": []}

    all_missing_res = project_document_for_f1({"ranked": [{"note": "a"}, {"note": "b"}]}, ranked_spec)
    assert all_missing_res.projected_for_judge == {"ranked": [{}, {}]}

    nested_spec = StructuredOutputProjectionSpec(
        target_paths=("$.groups[*].members[*].name", "$.matrix[*][*].x", "$.nullable_rows[*].name")
    )
    nested_doc: dict[str, Any] = {
        "groups": [
            {"members": [{}, {"name": "Alice"}]},
            {"members": []},
            {"members": [{}, {}]},
            {"members": [{"name": "Bob"}, {}]},
        ],
        "matrix": [[{}, {"x": 1}], [], [{"x": 2}, {}]],
        "nullable_rows": [None, {"name": "Carol"}, None],
    }
    nested_res = project_document_for_f1(nested_doc, nested_spec)
    assert nested_res.projected_for_judge == nested_doc

    groups_only_spec = StructuredOutputProjectionSpec(target_paths=("$.groups[*].members[*].name",))
    for groups_doc in ({"groups": [{"members": []}]}, {"groups": [{"members": [{}, {}]}]}):
        assert project_document_for_f1(groups_doc, groups_only_spec).projected_for_judge == groups_doc

    oversized_placeholders: dict[str, Any] = {"ranked": [{} for _ in range(30_000)] + [{"name": "Bob"}]}
    with pytest.raises(ProjectionExpansionLimitError):
        project_document_for_f1(oversized_placeholders, ranked_spec)

    oversized_all_missing: dict[str, Any] = {"ranked": [{} for _ in range(30_000)]}
    with pytest.raises(ProjectionExpansionLimitError):
        project_document_for_f1(oversized_all_missing, ranked_spec)


def test_structural_root_join_collisions_wildcards_and_mixed_root_containers_fail_closed() -> None:
    """Root wildcard + join, direct generated join key collisions, and mixed root containers fail structurally."""
    join = LocalIdJoinSpec(
        source_id_path="$.selected_ids[*]",
        lookup_collection_path="$.people[*]",
        lookup_id_field="person_id",
        lookup_extract_fields=("name",),
        label="people",
    )
    join2 = LocalIdJoinSpec(
        source_id_path="$.selected_ids[*]",
        lookup_collection_path="$.people[*]",
        lookup_id_field="person_id",
        lookup_extract_fields=("name",),
        label="people_backup",
    )
    valid_doc: dict[str, Any] = {
        "summary": "ok",
        "selected_ids": ["p1"],
        "people": [{"person_id": "p1", "name": "Alice"}],
    }

    # Direct collisions + root object wildcard $.* + root array wildcard $[*] with joins all fail closed.
    for bad_spec in (
        StructuredOutputProjectionSpec(target_paths=("$._resolved_people",), local_id_joins=(join,)),
        StructuredOutputProjectionSpec(context_paths=("$._resolved_people",), local_id_joins=(join,)),
        StructuredOutputProjectionSpec(target_paths=("$.*",), local_id_joins=(join,)),
        StructuredOutputProjectionSpec(context_paths=("$.*",), local_id_joins=(join,)),
        StructuredOutputProjectionSpec(target_paths=("$[*].name",), local_id_joins=(join,)),
        StructuredOutputProjectionSpec(target_paths=("$._resolved_local_id_joins",), local_id_joins=(join, join2)),
        StructuredOutputProjectionSpec(target_paths=("$.*",), local_id_joins=(join, join2)),
        StructuredOutputProjectionSpec(
            local_id_joins=(
                LocalIdJoinSpec(
                    source_id_path="$[*].id",
                    lookup_collection_path="$.people[*]",
                    lookup_id_field="person_id",
                    lookup_extract_fields=("name",),
                ),
            )
        ),
        StructuredOutputProjectionSpec(target_paths=("$[*].name", "$.summary")),
        StructuredOutputProjectionSpec(target_paths=("$[*].name",), context_paths=("$.summary",)),
        StructuredOutputProjectionSpec(target_paths=("$[*].name", "$.*")),
    ):
        with pytest.raises(ProjectionSpecError):
            project_document_for_f1(valid_doc, bad_spec)

    # Non-dict document with local_id_joins fails on reference, returns clean empty result on miner.
    join_only_spec = StructuredOutputProjectionSpec(local_id_joins=(join,))
    miner_non_dict = project_document_for_f1([{"id": "p1"}], join_only_spec, require_reference_integrity=False)
    assert miner_non_dict.projected_for_judge == {}
    assert miner_non_dict.fk_violations == ()
    with pytest.raises(ProjectionSpecError, match="JSON object at the document root"):
        project_document_for_f1([{"id": "p1"}], join_only_spec, require_reference_integrity=True)


def test_array_root_projection_works_cleanly_in_direct_api_and_fast_judge_messages() -> None:
    """Array-root schemas ($[*].name without joins) project cleanly to list-root JSON with output_contract omitted."""
    array_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "array",
        "items": {
            "type": "object",
            "required": ["name", "bio"],
            "additionalProperties": False,
            "properties": {
                "name": {"type": "string"},
                "bio": {"type": "string"},
            },
        },
    }
    validate_output_schema(array_schema)
    ref_doc = [{"name": "Ada", "bio": "Long ref bio"}, {"name": "Grace", "bio": "Long ref bio 2"}]
    miner_doc = [{"name": "Ada", "bio": "Miner bio"}, {"name": "Grace", "bio": "Miner bio 2"}]
    spec = StructuredOutputProjectionSpec(target_paths=("$[*].name",))

    direct = project_document_for_f1(ref_doc, spec, require_reference_integrity=True)
    assert direct.projected_for_judge == [{"name": "Ada"}, {"name": "Grace"}]
    assert direct.fk_violations == ()

    # Empty array-root document is also valid under require_reference_integrity=True.
    empty_direct = project_document_for_f1([], spec, require_reference_integrity=True)
    assert empty_direct.projected_for_judge == []

    msgs = build_fast_judge_messages(
        query=Query(text="List names.", output_schema=array_schema, fast=True),
        reference_answer=ReferenceAnswer(
            text=compact_json(ref_doc),
            note="Ref note stripped when scope present.",
            rubric=ReferenceAnswerRubric(
                answer_components=("Ada", "Grace"),
                scope="Exact names.",
                projection_spec=spec,
            ),
        ),
        miner_response=Response(output=miner_doc),
    )
    payload = json.loads(msgs.user_prompt.removeprefix("Payload:\n"))
    assert "output_contract" not in payload
    assert payload["reference_note"] is None
    assert json.loads(payload["reference_answer"]) == [{"name": "Ada"}, {"name": "Grace"}]
    assert json.loads(payload["miner_answer"]) == [{"name": "Ada"}, {"name": "Grace"}]
    assert msgs.fk_violations == ()


def test_zero_schema_reference_integrity_allows_empty_containers_and_rejects_broken_specs() -> None:
    """Reference integrity passes legitimate empty containers, rejects missing/mismatched ref paths, tolerates miner."""
    vessel_spec = StructuredOutputProjectionSpec(target_paths=("$.vessels[*].name",))

    # Legitimate empty reference array passes require_reference_integrity=True.
    assert project_document_for_f1(
        {"vessels": []}, vessel_spec, require_reference_integrity=True
    ).projected_for_judge == {"vessels": []}
    # Legitimate empty reference map passes require_reference_integrity=True.
    map_spec = StructuredOutputProjectionSpec(target_paths=("$.songs.*.title",))
    assert project_document_for_f1({"songs": {}}, map_spec, require_reference_integrity=True).projected_for_judge == {}

    # Missing key inside non-empty ref array, root typo, or type-mismatched empty container fail on reference.
    for bad_doc, bad_spec in (
        ({"vessels": [{"other": 1}]}, vessel_spec),
        ({"vessels": {}}, vessel_spec),
        ({"songs": []}, map_spec),
        ({"x": "Ada"}, StructuredOutputProjectionSpec(target_paths=("$.typo",))),
        ({"x": "Ada"}, StructuredOutputProjectionSpec(target_paths=("$.x",), context_paths=("$.missing_ctx",))),
        ([{"name": "Ada"}], StructuredOutputProjectionSpec(target_paths=("$.name",))),
        ({"name": "Ada"}, StructuredOutputProjectionSpec(target_paths=("$[*].name",))),
    ):
        with pytest.raises(ProjectionSpecError):
            project_document_for_f1(bad_doc, bad_spec, require_reference_integrity=True)

    # Miner omitting optional keys or returning [] succeeds cleanly when require_reference_integrity=False.
    assert project_document_for_f1({"vessels": [{"other": 1}]}, vessel_spec).projected_for_judge == {"vessels": [{}]}
    assert project_document_for_f1({"vessels": []}, vessel_spec).projected_for_judge == {"vessels": []}
    assert project_document_for_f1({}, vessel_spec).projected_for_judge == {}

    # Join reference integrity catches missing extract fields and broken/duplicate reference FK IDs.
    join_bad_extract = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="id",
                lookup_extract_fields=("nonexistent",),
                label="people",
            ),
        )
    )
    with pytest.raises(ProjectionSpecError, match="matched no fields"):
        project_document_for_f1(
            {"ids": ["p1"], "people": [{"id": "p1", "name": "Ada"}]},
            join_bad_extract,
            require_reference_integrity=True,
        )

    join_ok = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="id",
                lookup_extract_fields=("name",),
                label="people",
            ),
        )
    )
    with pytest.raises(ProjectionSpecError, match="FK integrity violation"):
        project_document_for_f1(
            {"ids": ["p999"], "people": [{"id": "p1", "name": "Ada"}]},
            join_ok,
            require_reference_integrity=True,
        )
    join_bad_id_field = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="typo_id",
                lookup_extract_fields=("name",),
                label="people",
            ),
        )
    )
    with pytest.raises(ProjectionSpecError, match="matched no keys"):
        project_document_for_f1(
            {"ids": [], "people": [{"id": "p1", "name": "Ada"}]},
            join_bad_id_field,
            require_reference_integrity=True,
        )
    assert project_document_for_f1(
        {"ids": [], "people": []}, join_ok, require_reference_integrity=True
    ).projected_for_judge == {"_resolved_people": []}


def test_exponential_ref_dag_schema_scores_cleanly_without_ref_expansion() -> None:
    """Compact schema with nested exponential $ref DAG scores cleanly without $ref expansion."""
    # 20-level binary-branching $ref DAG (~3.6KB JSON) would expand to >2^20 nodes if inlined naively.
    defs: dict[str, Any] = {
        "L0": {"type": "object", "properties": {"leaf": {"type": "string"}}, "additionalProperties": False}
    }
    for level in range(1, 21):
        defs[f"L{level}"] = {
            "type": "object",
            "properties": {
                "left": {"$ref": f"#/$defs/L{level - 1}"},
                "right": {"$ref": f"#/$defs/L{level - 1}"},
            },
            "additionalProperties": False,
        }
    dag_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "$defs": defs,
        "required": ["answer", "dag_node"],
        "additionalProperties": False,
        "properties": {
            "answer": {"type": "string"},
            "dag_node": {"$ref": "#/$defs/L20"},
        },
    }
    assert len(compact_json(dag_schema)) < 4_500
    validate_output_schema(dag_schema)

    doc = {"answer": "Ada", "dag_node": {}}
    msgs = build_fast_judge_messages(
        query=Query(text="Who?", output_schema=dag_schema, fast=True),
        reference_answer=ReferenceAnswer(
            text=compact_json(doc),
            note="Note",
            rubric=ReferenceAnswerRubric(
                answer_components=("Ada",),
                scope="Exact name.",
                projection_spec=StructuredOutputProjectionSpec(target_paths=("$.answer",)),
            ),
        ),
        miner_response=Response(output=doc),
    )
    payload = json.loads(msgs.user_prompt.removeprefix("Payload:\n"))
    assert "output_contract" not in payload
    assert json.loads(payload["reference_answer"]) == {"answer": "Ada"}
    assert json.loads(payload["miner_answer"]) == {"answer": "Ada"}
    assert msgs.fk_violations == ()


def test_universal_miner_non_crash_invariant_for_permissive_schemas_non_object_entities_and_unhashable_ids() -> None:
    """Once spec structure is valid, miner-side projection never raises ProjectionSpecError/TypeError on any JSON."""
    array_join_spec = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.selected_ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="id",
                lookup_extract_fields=("name",),
                label="people",
            ),
        )
    )
    map_join_spec = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.selected_ids[*]",
                lookup_collection_path="$.people.*",
                lookup_id_field="$key",
                lookup_extract_fields=("name",),
                label="people",
            ),
        )
    )
    ref_array_doc = {"selected_ids": ["p1"], "people": [{"id": "p1", "name": "Ada"}]}
    ref_map_doc = {"selected_ids": ["p1"], "people": {"p1": {"name": "Ada"}}}

    # 1. Non-dict miner roots ([], 1, None, "str") under multi-type and untyped schemas never crash miner projection.
    permissive_schemas: tuple[tuple[dict[str, Any], tuple[Any, ...]], ...] = (
        (
            {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": ["object", "array"]},
            ([], [{"id": "p1"}]),
        ),
        (
            {"$schema": "https://json-schema.org/draft/2020-12/schema"},
            ([], 1, None, "str", True),
        ),
    )
    for schema, miner_docs in permissive_schemas:
        validate_output_schema(schema)
        for miner_doc in miner_docs:
            direct = project_document_for_f1(miner_doc, array_join_spec, require_reference_integrity=False)
            assert direct.projected_for_judge == {}
            assert direct.fk_violations == ()
            with pytest.raises(ProjectionSpecError, match="JSON object at the document root"):
                project_document_for_f1(miner_doc, array_join_spec, require_reference_integrity=True)

            msgs = build_fast_judge_messages(
                query=Query(text="Who?", output_schema=schema, fast=True),
                reference_answer=ReferenceAnswer(
                    text=compact_json(ref_array_doc),
                    note="Note",
                    rubric=ReferenceAnswerRubric(
                        answer_components=("Ada",),
                        scope="Exact.",
                        projection_spec=array_join_spec,
                    ),
                ),
                miner_response=Response(output=miner_doc),
            )
            payload = json.loads(msgs.user_prompt.removeprefix("Payload:\n"))
            assert "output_contract" not in payload
            assert json.loads(payload["miner_answer"]) == {}
            assert msgs.fk_violations == ()

    # Array-root spec (no joins) also never crashes on non-list miner documents.
    array_root_spec = StructuredOutputProjectionSpec(target_paths=("$[*].name",))
    for non_list_doc in ({}, 1, None, "str"):
        res = project_document_for_f1(non_list_doc, array_root_spec, require_reference_integrity=False)
        assert res.projected_for_judge == []
        assert res.fk_violations == ()

    # 2. Non-dict lookup entities (None, [], scalar) in array and $key map lookups fail on ref, never crash on miner.
    untyped_schema: dict[str, Any] = {"$schema": "https://json-schema.org/draft/2020-12/schema"}
    for bad_entity in (None, [], "scalar", 42):
        bad_array_doc = {"selected_ids": ["p1"], "people": [bad_entity]}
        bad_map_doc = {"selected_ids": ["p1"], "people": {"p1": bad_entity}}

        for spec, ref_doc, bad_doc in (
            (array_join_spec, ref_array_doc, bad_array_doc),
            (map_join_spec, ref_map_doc, bad_map_doc),
        ):
            with pytest.raises(ProjectionSpecError, match="non-object lookup entity"):
                project_document_for_f1(bad_doc, spec, require_reference_integrity=True)

            miner_res = project_document_for_f1(bad_doc, spec, require_reference_integrity=False)
            assert miner_res.projected_for_judge == {"_resolved_people": []}
            assert miner_res.fk_violations == (
                FkIntegrityViolation(kind="fk_unresolved", join_index=0, type_tag="str", raw_id="p1"),
            )

            msgs = build_fast_judge_messages(
                query=Query(text="Who?", output_schema=untyped_schema, fast=True),
                reference_answer=ReferenceAnswer(
                    text=compact_json(ref_doc),
                    note="Note",
                    rubric=ReferenceAnswerRubric(
                        answer_components=("Ada",),
                        scope="Exact.",
                        projection_spec=spec,
                    ),
                ),
                miner_response=Response(output=bad_doc),
            )
            assert msgs.fk_violations == (
                FkIntegrityViolation(kind="fk_unresolved", join_index=0, type_tag="str", raw_id="p1"),
            )

    # 3. Unhashable list/dict source IDs and lookup IDs never raise ProjectionSpecError or TypeError on miner.
    unhashable_miner_doc: dict[str, Any] = {
        "selected_ids": [{"nested": "dict"}, [["nested_list"]], ["p1"], None],
        "people": [
            {"id": ["unhashable_list"], "name": "Ignored1"},
            {"id": {"unhashable": "dict"}, "name": "Ignored2"},
            {"id": "p1", "name": "Ada"},
        ],
    }
    unhashable_res = project_document_for_f1(unhashable_miner_doc, array_join_spec, require_reference_integrity=False)
    assert unhashable_res.projected_for_judge == {"_resolved_people": [{"_source_id": "p1", "name": "Ada"}]}
    assert unhashable_res.fk_violations == ()

    unhashable_msgs = build_fast_judge_messages(
        query=Query(text="Who?", output_schema=untyped_schema, fast=True),
        reference_answer=ReferenceAnswer(
            text=compact_json(ref_array_doc),
            note="Note",
            rubric=ReferenceAnswerRubric(
                answer_components=("Ada",),
                scope="Exact.",
                projection_spec=array_join_spec,
            ),
        ),
        miner_response=Response(output=unhashable_miner_doc),
    )
    assert json.loads(json.loads(unhashable_msgs.user_prompt.removeprefix("Payload:\n"))["miner_answer"]) == {
        "_resolved_people": [{"_source_id": "p1", "name": "Ada"}]
    }
    assert unhashable_msgs.fk_violations == ()
