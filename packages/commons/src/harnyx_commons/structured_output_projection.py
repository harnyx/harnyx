"""Pure-Python RFC 9535 minimal-subset JSON projector and typed FK resolver for Fast F1."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from harnyx_commons.domain.shared_config import COMMONS_STRICT_CONFIG
from harnyx_miner_sdk.json_types import JsonValue
from harnyx_miner_sdk.structured_output import (
    MAX_STRUCTURED_JSON_CHARS,
    compact_json,
)

MAX_PROJECTED_OUTPUT_CHARS = MAX_STRUCTURED_JSON_CHARS

_FkViolationKind = Literal["fk_duplicate", "fk_unresolved"]
_TypedKeyTag = Literal["bool", "int", "float", "str"]
_TypedRawId = bool | int | float | str

_VIOLATION_MODEL_CONFIG = ConfigDict(
    extra="forbid",
    frozen=True,
    strict=True,
    str_strip_whitespace=False,
)
_IDENT_RE = re.compile(r"^[A-Za-z0-9_\-$]+$")
_RESERVED_FK_MARKER_KEYS = frozenset({"_duplicate_lookup_id", "_unresolved_id"})
_FK_VIOLATION_ENTRY_OVERHEAD_CHARS = len('{"component_id":},')


class ProjectionSpecError(ValueError):
    """Fail-closed error raised whenever a projection spec is empty, malformed, or fails reference integrity."""


class ProjectionExpansionLimitError(ValueError):
    """Raised when projected structured output exceeds the projected character limit during expansion."""


class LocalIdJoinSpec(BaseModel):
    """Declarative per-answer foreign-key resolution spec."""

    model_config = COMMONS_STRICT_CONFIG

    source_id_path: str = Field(min_length=2)
    lookup_collection_path: str = Field(min_length=2)
    lookup_id_field: str | None = Field(default=None, min_length=1)
    lookup_extract_fields: tuple[str, ...] = Field(min_length=1)
    context_fields: tuple[str, ...] = ()
    label: str | None = Field(default=None, min_length=1)

    @field_validator("lookup_extract_fields", "context_fields", mode="before")
    @classmethod
    def _normalize_field_tuples(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @field_validator("lookup_extract_fields", "context_fields")
    @classmethod
    def _validate_nonblank_fields(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped:
                raise ValueError("local_id_join field names must not be blank")
            cleaned.append(stripped)
        return tuple(cleaned)


class StructuredOutputProjectionSpec(BaseModel):
    """Versioned declarative projection spec linking rubric components to an output schema."""

    model_config = COMMONS_STRICT_CONFIG

    version: Literal["v1"] = "v1"
    target_paths: tuple[str, ...] = ()
    context_paths: tuple[str, ...] = ()
    local_id_joins: tuple[LocalIdJoinSpec, ...] = ()
    rationale: str = ""

    @field_validator("target_paths", "context_paths", "local_id_joins", mode="before")
    @classmethod
    def _normalize_tuples(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value


class FkIntegrityViolation(BaseModel):
    """One typed foreign-key integrity violation detected during local ID join projection."""

    model_config = _VIOLATION_MODEL_CONFIG

    kind: _FkViolationKind
    join_index: int = Field(ge=0)
    type_tag: _TypedKeyTag
    raw_id: _TypedRawId
    linked_component_id: str | None = None

    @model_validator(mode="after")
    def _validate_typed_raw_id(self) -> FkIntegrityViolation:
        if self.type_tag == "bool":
            if not isinstance(self.raw_id, bool):
                raise ValueError("raw_id must be bool when type_tag is 'bool'")
        elif self.type_tag == "int":
            if not isinstance(self.raw_id, int) or isinstance(self.raw_id, bool):
                raise ValueError("raw_id must be int (not bool) when type_tag is 'int'")
        elif self.type_tag == "float":
            if not isinstance(self.raw_id, float) or not math.isfinite(self.raw_id):
                raise ValueError("raw_id must be a finite float when type_tag is 'float'")
        elif self.type_tag == "str":
            if not isinstance(self.raw_id, str):
                raise ValueError("raw_id must be str when type_tag is 'str'")
        if self.linked_component_id is not None and not self.linked_component_id.strip():
            raise ValueError("linked_component_id must not be blank")
        return self


class ProjectionResult(BaseModel):
    """Clean projected JSON document for the Fast F1 judge plus typed FK integrity violations."""

    model_config = _VIOLATION_MODEL_CONFIG

    projected_for_judge: dict[str, Any] | list[Any]
    fk_violations: tuple[FkIntegrityViolation, ...] = ()

    @field_validator("fk_violations", mode="before")
    @classmethod
    def _normalize_fk_violations(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value


@dataclass(frozen=True, slots=True)
class _PathStep:
    kind: Literal["prop", "array_wildcard", "object_wildcard"]
    prop: str | None = None


_OBJECT_WILDCARD_STEP = _PathStep(kind="object_wildcard")


class _PathTrieNode:
    __slots__ = ("terminal", "children")

    def __init__(self) -> None:
        self.terminal: bool = False
        self.children: dict[_PathStep, _PathTrieNode] = {}


@dataclass(frozen=True, slots=True)
class _MatchedNode:
    concrete_path: tuple[str | int, ...]
    value: Any
    parent_key: str | None = None


@dataclass(frozen=True, slots=True)
class _EvalResult:
    matches: list[_MatchedNode]
    saw_empty_typed_container: bool


class _SparseList:
    """Private sparse-list accumulator; cannot collide with untrusted JSON object keys."""

    __slots__ = ("items",)

    def __init__(self) -> None:
        self.items: dict[int, Any] = {}


class _WholeValue:
    """Marks a node selected in full so narrower descendant writes never clobber it."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


def iter_projection_spec_strings(spec: StructuredOutputProjectionSpec) -> Iterator[str]:
    """Yield every string stored inside a StructuredOutputProjectionSpec for storage validation."""
    yield spec.version
    yield from spec.target_paths
    yield from spec.context_paths
    yield spec.rationale
    for join in spec.local_id_joins:
        yield join.source_id_path
        yield join.lookup_collection_path
        if join.lookup_id_field is not None:
            yield join.lookup_id_field
        yield from join.lookup_extract_fields
        yield from join.context_fields
        if join.label is not None:
            yield join.label


def typed_key(value: Any) -> tuple[_TypedKeyTag, _TypedRawId] | None:
    """Return a strict typed lookup key distinguishing bool, int, float, and str without coercion."""
    if value is None:
        return None
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return ("float", 0.0 if value == 0.0 else value)
    if isinstance(value, str):
        return ("str", value)
    return None


def parse_jsonpath(path: str) -> tuple[_PathStep, ...]:
    """Parse the minimal RFC 9535 subset ($, .prop, [*], .*); reject everything else with ProjectionSpecError."""
    if not isinstance(path, str):
        raise ProjectionSpecError(f"JSONPath must be a string, got {type(path).__name__}")
    trimmed = path.strip()
    if not trimmed.startswith("$"):
        raise ProjectionSpecError(f"JSONPath must start with '$': {path!r}")

    idx = 1
    length = len(trimmed)
    steps: list[_PathStep] = []
    while idx < length:
        ch = trimmed[idx]
        if ch == ".":
            if idx + 1 < length and trimmed[idx + 1] == ".":
                raise ProjectionSpecError(
                    f"Recursive descent '..' is not supported in deterministic JSONPath: {path!r}"
                )
            idx += 1
            if idx >= length:
                raise ProjectionSpecError(f"Trailing '.' in JSONPath: {path!r}")
            if trimmed[idx] == "*":
                steps.append(_PathStep(kind="object_wildcard"))
                idx += 1
                continue
            start = idx
            while idx < length and trimmed[idx] not in ".[":
                idx += 1
            prop = trimmed[start:idx]
            if not prop or not _IDENT_RE.match(prop):
                raise ProjectionSpecError(f"Invalid property segment {prop!r} in JSONPath: {path!r}")
            steps.append(_PathStep(kind="prop", prop=prop))
        elif ch == "[":
            if trimmed[idx : idx + 3] == "[*]":
                steps.append(_PathStep(kind="array_wildcard"))
                idx += 3
                continue
            raise ProjectionSpecError(f"Only '[*]' array wildcard is supported in deterministic JSONPath: {path!r}")
        else:
            raise ProjectionSpecError(f"Unexpected character {ch!r} at pos {idx} in JSONPath: {path!r}")

    if not steps:
        raise ProjectionSpecError(f"JSONPath cannot be bare root '$': {path!r}")
    return tuple(steps)


def _is_subsumed_by_trie(root: _PathTrieNode, steps: tuple[_PathStep, ...]) -> bool:
    active: list[_PathTrieNode] = [root]
    for step in steps:
        next_active: list[_PathTrieNode] = []
        for node in active:
            exact = node.children.get(step)
            if exact is not None:
                if exact.terminal:
                    return True
                next_active.append(exact)
            if step.kind == "prop":
                wild = node.children.get(_OBJECT_WILDCARD_STEP)
                if wild is not None:
                    if wild.terminal:
                        return True
                    next_active.append(wild)
        if not next_active:
            return False
        active = next_active
    return False


def _insert_into_trie(root: _PathTrieNode, steps: tuple[_PathStep, ...]) -> None:
    node = root
    for step in steps:
        child = node.children.get(step)
        if child is None:
            child = _PathTrieNode()
            node.children[step] = child
        node = child
    node.terminal = True


def _prune_subsumed_paths(paths: Sequence[str]) -> tuple[tuple[str, tuple[_PathStep, ...]], ...]:
    """Deduplicate paths and drop any path strictly subsumed by a broader ancestor in O(N * depth)."""
    parsed: list[tuple[int, str, tuple[_PathStep, ...]]] = []
    seen_steps: set[tuple[_PathStep, ...]] = set()
    for path in paths:
        steps = parse_jsonpath(path)
        if steps in seen_steps:
            continue
        seen_steps.add(steps)
        parsed.append((len(parsed), path, steps))

    # Shorter paths first; at equal length, object wildcards (.*) precede explicit props so .* subsumes .prop.
    ordered = sorted(
        parsed,
        key=lambda item: (len(item[2]), sum(1 for step in item[2] if step.kind == "prop")),
    )
    trie = _PathTrieNode()
    kept_indices: set[int] = set()
    for orig_idx, _, steps in ordered:
        if _is_subsumed_by_trie(trie, steps):
            continue
        kept_indices.add(orig_idx)
        _insert_into_trie(trie, steps)

    return tuple((path, steps) for orig_idx, path, steps in parsed if orig_idx in kept_indices)


def _eval_jsonpath_detailed(
    document: Any,
    steps: Sequence[_PathStep],
    *,
    on_array_wildcard: Callable[[tuple[str | int, ...]], None] | None = None,
) -> _EvalResult:
    nodes: list[_MatchedNode] = [_MatchedNode(concrete_path=(), value=document, parent_key=None)]
    saw_empty_typed_container = False
    for step in steps:
        next_nodes: list[_MatchedNode] = []
        for node in nodes:
            val = node.value
            if step.kind == "prop":
                assert step.prop is not None
                if isinstance(val, Mapping) and step.prop in val:
                    next_nodes.append(
                        _MatchedNode(
                            concrete_path=(*node.concrete_path, step.prop),
                            value=val[step.prop],
                            parent_key=step.prop,
                        )
                    )
            elif step.kind == "array_wildcard":
                if isinstance(val, list):
                    if on_array_wildcard is not None:
                        on_array_wildcard(node.concrete_path)
                    if not val:
                        saw_empty_typed_container = True
                    for item_idx, item in enumerate(val):
                        next_nodes.append(
                            _MatchedNode(
                                concrete_path=(*node.concrete_path, item_idx),
                                value=item,
                                parent_key=None,
                            )
                        )
            elif step.kind == "object_wildcard":
                if isinstance(val, Mapping):
                    if not val:
                        saw_empty_typed_container = True
                    for key, item in val.items():
                        key_str = str(key)
                        next_nodes.append(
                            _MatchedNode(
                                concrete_path=(*node.concrete_path, key_str),
                                value=item,
                                parent_key=key_str,
                            )
                        )
        nodes = next_nodes
    return _EvalResult(matches=nodes, saw_empty_typed_container=saw_empty_typed_container)


def _join_label(join: LocalIdJoinSpec, join_index: int) -> str:
    return join.label if join.label is not None else f"resolved_join_{join_index + 1}"


def _generated_root_join_key(spec: StructuredOutputProjectionSpec) -> str | None:
    if not spec.local_id_joins:
        return None
    if len(spec.local_id_joins) == 1:
        return f"_resolved_{_join_label(spec.local_id_joins[0], 0)}"
    return "_resolved_local_id_joins"


def _validate_join_spec_structure(
    spec: StructuredOutputProjectionSpec,
    spec_errors: list[str],
) -> list[tuple[int, LocalIdJoinSpec, tuple[_PathStep, ...], tuple[_PathStep, ...]]]:
    parsed_joins: list[tuple[int, LocalIdJoinSpec, tuple[_PathStep, ...], tuple[_PathStep, ...]]] = []
    seen_labels: set[str] = set()
    for idx, join in enumerate(spec.local_id_joins):
        label = _join_label(join, idx)
        if label in _RESERVED_FK_MARKER_KEYS:
            spec_errors.append(
                f"local_id_joins[{idx}]: reserved FK marker label {label!r} cannot be used as join label"
            )
        if label in seen_labels:
            spec_errors.append(f"local_id_joins[{idx}]: duplicate join label {label!r}")
        seen_labels.add(label)

        source_steps: tuple[_PathStep, ...] | None = None
        try:
            source_steps = parse_jsonpath(join.source_id_path)
        except ProjectionSpecError as exc:
            spec_errors.append(f"local_id_joins[{idx}].source_id_path: {exc}")
        else:
            if source_steps[0].kind == "array_wildcard":
                spec_errors.append(
                    f"local_id_joins[{idx}].source_id_path {join.source_id_path!r} "
                    "cannot use root array wildcard '$[*]' with local_id_joins"
                )

        lookup_steps: tuple[_PathStep, ...] | None = None
        try:
            lookup_steps = parse_jsonpath(join.lookup_collection_path)
        except ProjectionSpecError as exc:
            spec_errors.append(f"local_id_joins[{idx}].lookup_collection_path: {exc}")
        else:
            if lookup_steps[0].kind == "array_wildcard":
                spec_errors.append(
                    f"local_id_joins[{idx}].lookup_collection_path {join.lookup_collection_path!r} "
                    "cannot use root array wildcard '$[*]' with local_id_joins"
                )
            if join.lookup_id_field in (None, "$key") and lookup_steps[-1].kind == "array_wildcard":
                spec_errors.append(
                    f"local_id_joins[{idx}].lookup_id_field={join.lookup_id_field!r} "
                    "requires an object/map lookup_collection_path"
                )

        for field_name in (*join.lookup_extract_fields, *join.context_fields):
            if field_name in _RESERVED_FK_MARKER_KEYS:
                spec_errors.append(
                    f"local_id_joins[{idx}]: reserved FK marker field {field_name!r} "
                    "cannot be extracted in lookup_extract_fields or context_fields"
                )

        if source_steps is not None and lookup_steps is not None:
            parsed_joins.append((idx, join, source_steps, lookup_steps))
    return parsed_joins


def _validate_spec_structure(
    spec: StructuredOutputProjectionSpec,
) -> tuple[
    str | None,
    bool,
    list[tuple[str, str, tuple[_PathStep, ...]]],
    list[tuple[int, LocalIdJoinSpec, tuple[_PathStep, ...], tuple[_PathStep, ...]]],
]:
    """Validate spec syntax, labels, root container compatibility, reserved keys, and join collisions."""
    if not isinstance(spec, StructuredOutputProjectionSpec):
        raise ProjectionSpecError(f"projection_spec must be StructuredOutputProjectionSpec, got {type(spec).__name__}")
    if not spec.target_paths and not spec.local_id_joins:
        raise ProjectionSpecError("projection_spec must define at least one target_path or local_id_join")

    spec_errors: list[str] = []
    join_root_key = _generated_root_join_key(spec)
    parsed_paths: list[tuple[str, str, tuple[_PathStep, ...]]] = []
    has_root_array_path = False
    has_root_object_path = False

    for path_kind, paths in (("target_path", spec.target_paths), ("context_path", spec.context_paths)):
        for path in paths:
            try:
                steps = parse_jsonpath(path)
            except ProjectionSpecError as exc:
                spec_errors.append(f"{path_kind}: {exc}")
                continue
            parsed_paths.append((path_kind, path, steps))
            first_step = steps[0]
            if first_step.kind == "array_wildcard":
                has_root_array_path = True
                if join_root_key is not None:
                    spec_errors.append(f"{path_kind} {path!r} cannot combine root array wildcard with local_id_joins")
            else:
                has_root_object_path = True
                if join_root_key is not None:
                    if first_step.kind == "object_wildcard":
                        spec_errors.append(
                            f"{path_kind} {path!r} cannot combine root object wildcard with local_id_joins "
                            f"(can collide with generated key {join_root_key!r})"
                        )
                    elif first_step.kind == "prop" and first_step.prop == join_root_key:
                        spec_errors.append(
                            f"{path_kind} {path!r} collides with generated root join key {join_root_key!r}"
                        )

    if has_root_array_path and has_root_object_path:
        spec_errors.append("cannot mix root array paths ('$[*]') with root object paths in the same projection_spec")

    parsed_joins = _validate_join_spec_structure(spec, spec_errors)

    if spec_errors:
        raise ProjectionSpecError("; ".join(spec_errors))
    return join_root_key, has_root_array_path, parsed_paths, parsed_joins


def _insert_concrete_path(tree: Any, concrete_path: tuple[str | int, ...], value: Any) -> Any:
    if isinstance(tree, _WholeValue):
        return tree
    if not concrete_path:
        return _WholeValue(copy.deepcopy(value))
    head = concrete_path[0]
    rest = concrete_path[1:]
    if isinstance(head, int):
        if not isinstance(tree, _SparseList):
            tree = _SparseList()
        tree.items[head] = _insert_concrete_path(tree.items.get(head), rest, value)
        return tree
    if not isinstance(tree, dict):
        tree = {}
    tree[head] = _insert_concrete_path(tree.get(head), rest, value)
    return tree


def _ensure_sparse_list(tree: Any, concrete_path: tuple[str | int, ...]) -> Any:
    if isinstance(tree, _WholeValue):
        return tree
    if not concrete_path:
        return tree if isinstance(tree, _SparseList) else _SparseList()
    head = concrete_path[0]
    rest = concrete_path[1:]
    if isinstance(head, int):
        if not isinstance(tree, _SparseList):
            tree = _SparseList()
        tree.items[head] = _ensure_sparse_list(tree.items.get(head), rest)
        return tree
    if not isinstance(tree, dict):
        tree = {}
    tree[head] = _ensure_sparse_list(tree.get(head), rest)
    return tree


def _empty_array_slot_placeholder(source_item: Any) -> Any:
    if isinstance(source_item, Mapping):
        return {}
    if isinstance(source_item, list):
        return []
    return None


def _finalize_tree(node: Any, source_node: Any = None, *, max_projected_chars: int) -> Any:
    if isinstance(node, _WholeValue):
        return node.value
    if isinstance(node, _SparseList):
        if isinstance(source_node, list):
            if len(source_node) * 2 + 1 > max_projected_chars:
                raise ProjectionExpansionLimitError(
                    f"projected structured output exceeds {max_projected_chars} compact JSON characters"
                )
            return [
                _finalize_tree(node.items[idx], item, max_projected_chars=max_projected_chars)
                if idx in node.items
                else _empty_array_slot_placeholder(item)
                for idx, item in enumerate(source_node)
            ]
        return [_finalize_tree(node.items[key], max_projected_chars=max_projected_chars) for key in sorted(node.items)]
    if isinstance(node, dict):
        source_map = source_node if isinstance(source_node, Mapping) else None
        return {
            key: _finalize_tree(
                value,
                source_map.get(key) if source_map is not None else None,
                max_projected_chars=max_projected_chars,
            )
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_finalize_tree(item, max_projected_chars=max_projected_chars) for item in node]
    return node


def _strip_reserved_fk_markers(node: Any) -> Any:
    """Recursively remove reserved FK diagnostic keys from every subtree visible to the LLM judge."""
    if isinstance(node, dict):
        return {
            key: _strip_reserved_fk_markers(value) for key, value in node.items() if key not in _RESERVED_FK_MARKER_KEYS
        }
    if isinstance(node, list):
        return [_strip_reserved_fk_markers(item) for item in node]
    return node


def _build_hierarchy_for_paths(
    document: Any,
    pruned_paths: Sequence[tuple[str, tuple[_PathStep, ...]]],
    *,
    expect_array_root: bool,
    max_projected_chars: int,
) -> dict[str, Any] | list[Any]:
    tree: Any = _SparseList() if expect_array_root else {}

    def _materialize_array(path: tuple[str | int, ...]) -> None:
        nonlocal tree
        tree = _ensure_sparse_list(tree, path)

    for _, steps in pruned_paths:
        eval_res = _eval_jsonpath_detailed(document, steps, on_array_wildcard=_materialize_array)
        for match in eval_res.matches:
            tree = _insert_concrete_path(tree, match.concrete_path, match.value)
    finalized = _finalize_tree(tree, document, max_projected_chars=max_projected_chars)
    if expect_array_root:
        return finalized if isinstance(finalized, list) else []
    return finalized if isinstance(finalized, dict) else {}


def _extract_entity_fields(
    entity: Any,
    extract_keys: Sequence[str],
    *,
    join_index: int,
    require_reference_integrity: bool,
) -> dict[str, Any]:
    if not isinstance(entity, Mapping):
        if require_reference_integrity:
            raise ProjectionSpecError(
                f"local_id_joins[{join_index}] resolved a non-object lookup entity of type {type(entity).__name__}"
            )
        return {}
    return {
        field_name: _strip_reserved_fk_markers(entity[field_name])
        for field_name in extract_keys
        if field_name in entity
    }


def _record_fk_violation_with_budget(
    *,
    kind: _FkViolationKind,
    join_index: int,
    type_tag: _TypedKeyTag,
    raw_id: _TypedRawId,
    seen_violation_keys: set[tuple[_FkViolationKind, int, _TypedKeyTag, str]],
    violations: list[FkIntegrityViolation],
    cumulative_chars: int,
    max_projected_chars: int,
) -> int:
    key = (kind, join_index, type_tag, repr(raw_id))
    if key in seen_violation_keys:
        return cumulative_chars
    canonical_id = f"{kind}:j{join_index}:{type_tag}:{raw_id}".strip()
    violation_chars = len(compact_json(canonical_id)) + _FK_VIOLATION_ENTRY_OVERHEAD_CHARS
    if cumulative_chars + violation_chars > max_projected_chars:
        raise ProjectionExpansionLimitError(
            f"projected structured output and FK violation evidence exceed {max_projected_chars} characters"
        )
    cumulative_chars += violation_chars
    seen_violation_keys.add(key)
    violations.append(
        FkIntegrityViolation(
            kind=kind,
            join_index=join_index,
            type_tag=type_tag,
            raw_id=raw_id,
        )
    )
    return cumulative_chars


def _resolve_local_id_join(
    document: Any,
    join: LocalIdJoinSpec,
    *,
    join_index: int,
    source_steps: Sequence[_PathStep],
    lookup_steps: Sequence[_PathStep],
    cumulative_chars: int,
    seen_violation_keys: set[tuple[_FkViolationKind, int, _TypedKeyTag, str]],
    max_projected_chars: int,
    require_reference_integrity: bool,
) -> tuple[list[dict[str, Any]], list[FkIntegrityViolation], int]:
    source_eval = _eval_jsonpath_detailed(document, source_steps)
    lookup_eval = _eval_jsonpath_detailed(document, lookup_steps)

    if require_reference_integrity:
        if not source_eval.matches and not source_eval.saw_empty_typed_container:
            raise ProjectionSpecError(
                f"local_id_joins[{join_index}].source_id_path {join.source_id_path!r} "
                "matched no nodes in reference document"
            )
        if not lookup_eval.matches and not lookup_eval.saw_empty_typed_container:
            raise ProjectionSpecError(
                f"local_id_joins[{join_index}].lookup_collection_path {join.lookup_collection_path!r} "
                "matched no nodes in reference document"
            )

    lookup_rows_by_key: dict[tuple[_TypedKeyTag, _TypedRawId], list[Any]] = {}
    keyed_by_map_key = join.lookup_id_field in (None, "$key")
    for match in lookup_eval.matches:
        entity = match.value
        if not isinstance(entity, Mapping):
            if require_reference_integrity:
                raise ProjectionSpecError(
                    f"local_id_joins[{join_index}] resolved a non-object lookup entity of type {type(entity).__name__}"
                )
            continue
        if keyed_by_map_key:
            key = typed_key(match.parent_key)
        else:
            assert join.lookup_id_field is not None
            key = typed_key(entity.get(join.lookup_id_field))
        if key is not None:
            lookup_rows_by_key.setdefault(key, []).append(entity)

    if require_reference_integrity and lookup_eval.matches and not lookup_rows_by_key:
        raise ProjectionSpecError(
            f"local_id_joins[{join_index}].lookup_id_field {join.lookup_id_field!r} "
            "matched no keys in reference lookup collection"
        )

    resolved_rows: list[dict[str, Any]] = []
    violations: list[FkIntegrityViolation] = []
    extract_keys = tuple(dict.fromkeys((*join.lookup_extract_fields, *join.context_fields)))
    required_extract_set = frozenset(join.lookup_extract_fields)
    extracted_cache: dict[tuple[_TypedKeyTag, _TypedRawId], tuple[dict[str, Any], int]] = {}
    matched_entities = 0
    extracted_required_field_hits = 0

    for match in source_eval.matches:
        raw_value = match.value
        id_items = raw_value if isinstance(raw_value, list) else [raw_value]
        for single_id in id_items:
            key = typed_key(single_id)
            if key is None:
                continue
            type_tag, typed_val = key
            if key not in lookup_rows_by_key:
                cumulative_chars = _record_fk_violation_with_budget(
                    kind="fk_unresolved",
                    join_index=join_index,
                    type_tag=type_tag,
                    raw_id=typed_val,
                    seen_violation_keys=seen_violation_keys,
                    violations=violations,
                    cumulative_chars=cumulative_chars,
                    max_projected_chars=max_projected_chars,
                )
                continue
            matches = lookup_rows_by_key[key]
            if len(matches) > 1:
                cumulative_chars = _record_fk_violation_with_budget(
                    kind="fk_duplicate",
                    join_index=join_index,
                    type_tag=type_tag,
                    raw_id=typed_val,
                    seen_violation_keys=seen_violation_keys,
                    violations=violations,
                    cumulative_chars=cumulative_chars,
                    max_projected_chars=max_projected_chars,
                )
                continue

            matched_entities += 1
            cached = extracted_cache.get(key)
            if cached is None:
                extracted = _extract_entity_fields(
                    matches[0],
                    extract_keys,
                    join_index=join_index,
                    require_reference_integrity=require_reference_integrity,
                )
                row_chars = len(compact_json(cast(JsonValue, {"_source_id": typed_val, **extracted})))
                cached = (extracted, row_chars)
                extracted_cache[key] = cached
            else:
                extracted, row_chars = cached

            if any(field_name in extracted for field_name in required_extract_set):
                extracted_required_field_hits += 1

            separator_chars = 1 if resolved_rows else 0
            if cumulative_chars + separator_chars + row_chars > max_projected_chars:
                raise ProjectionExpansionLimitError(
                    f"projected structured output exceeds {max_projected_chars} compact JSON characters"
                )
            cumulative_chars += separator_chars + row_chars

            row: dict[str, Any] = {"_source_id": copy.deepcopy(typed_val)}
            row.update({field_name: copy.deepcopy(val) for field_name, val in extracted.items()})
            resolved_rows.append(row)

    if require_reference_integrity:
        if violations:
            raise ProjectionSpecError(
                f"reference document produced {len(violations)} FK integrity violation(s) "
                f"for local_id_joins[{join_index}]"
            )
        if matched_entities > 0 and extracted_required_field_hits == 0:
            raise ProjectionSpecError(
                f"local_id_joins[{join_index}].lookup_extract_fields {join.lookup_extract_fields!r} "
                "matched no fields on resolved reference entities"
            )

    return resolved_rows, violations, cumulative_chars


def canonicalize_fk_violations(
    violations: Iterable[FkIntegrityViolation],
) -> tuple[FkIntegrityViolation, ...]:
    """Deduplicate and sort FK integrity violations by strict typed identity (order-independent)."""
    deduped: dict[tuple[_FkViolationKind, int, _TypedKeyTag, str], FkIntegrityViolation] = {}
    for violation in violations:
        key = (
            violation.kind,
            violation.join_index,
            violation.type_tag,
            repr(violation.raw_id),
        )
        existing = deduped.get(key)
        if existing is None or (existing.linked_component_id is None and violation.linked_component_id is not None):
            deduped[key] = violation
    return tuple(deduped[key] for key in sorted(deduped))


def project_document_for_f1(
    document: Any,
    spec: StructuredOutputProjectionSpec,
    *,
    max_projected_chars: int = MAX_PROJECTED_OUTPUT_CHARS,
    require_reference_integrity: bool = False,
) -> ProjectionResult:
    """Fail-closed pure-JSON projector returning clean resolved JSON for the Fast F1 judge plus typed FK violations."""
    join_root_key, expect_array_root, parsed_paths, parsed_joins = _validate_spec_structure(spec)

    if spec.local_id_joins and not isinstance(document, Mapping):
        if require_reference_integrity:
            raise ProjectionSpecError("local_id_joins requires a JSON object at the document root")
        return ProjectionResult(projected_for_judge={}, fk_violations=())

    if require_reference_integrity:
        for path_kind, path, steps in parsed_paths:
            eval_res = _eval_jsonpath_detailed(document, steps)
            if not eval_res.matches and not eval_res.saw_empty_typed_container:
                raise ProjectionSpecError(f"{path_kind} {path!r} matched no nodes in reference document")

    pruned_paths = _prune_subsumed_paths((*spec.target_paths, *spec.context_paths))
    projected = _build_hierarchy_for_paths(
        document,
        pruned_paths,
        expect_array_root=expect_array_root,
        max_projected_chars=max_projected_chars,
    )
    projected = cast(dict[str, Any] | list[Any], _strip_reserved_fk_markers(projected))

    cumulative_chars = len(compact_json(cast(JsonValue, projected)))
    if cumulative_chars > max_projected_chars:
        raise ProjectionExpansionLimitError(
            f"projected structured output exceeds {max_projected_chars} compact JSON characters"
        )

    all_violations: list[FkIntegrityViolation] = []
    seen_violation_keys: set[tuple[_FkViolationKind, int, _TypedKeyTag, str]] = set()
    if parsed_joins:
        assert isinstance(projected, dict)
        assert join_root_key is not None
        joins_out: dict[str, list[dict[str, Any]]] = {}
        if len(parsed_joins) > 1:
            cumulative_chars += len(',"_resolved_local_id_joins":{}')
        for join_index, join, source_steps, lookup_steps in parsed_joins:
            label = _join_label(join, join_index)
            key_name = f"_resolved_{label}" if len(parsed_joins) == 1 else label
            cumulative_chars += len(compact_json(key_name)) + 3  # ,"<key>":[]
            if cumulative_chars > max_projected_chars:
                raise ProjectionExpansionLimitError(
                    f"projected structured output exceeds {max_projected_chars} compact JSON characters"
                )
            rows, join_violations, cumulative_chars = _resolve_local_id_join(
                document,
                join,
                join_index=join_index,
                source_steps=source_steps,
                lookup_steps=lookup_steps,
                cumulative_chars=cumulative_chars,
                seen_violation_keys=seen_violation_keys,
                max_projected_chars=max_projected_chars,
                require_reference_integrity=require_reference_integrity,
            )
            joins_out[label] = rows
            all_violations.extend(join_violations)
        if require_reference_integrity and join_root_key in projected:
            raise ProjectionSpecError(
                f"Projected root property {join_root_key!r} collides with generated local_id_joins output key"
            )
        if len(joins_out) == 1:
            _, only_rows = next(iter(joins_out.items()))
            projected[join_root_key] = only_rows
        else:
            projected[join_root_key] = joins_out

    if len(compact_json(cast(JsonValue, projected))) > max_projected_chars:
        raise ProjectionExpansionLimitError(
            f"projected structured output exceeds {max_projected_chars} compact JSON characters"
        )

    return ProjectionResult(
        projected_for_judge=projected,
        fk_violations=canonicalize_fk_violations(all_violations),
    )


__all__ = [
    "FkIntegrityViolation",
    "LocalIdJoinSpec",
    "MAX_PROJECTED_OUTPUT_CHARS",
    "ProjectionExpansionLimitError",
    "ProjectionResult",
    "ProjectionSpecError",
    "StructuredOutputProjectionSpec",
    "canonicalize_fk_violations",
    "iter_projection_spec_strings",
    "parse_jsonpath",
    "project_document_for_f1",
    "typed_key",
]
