"""Bounded JSON messages on a single query's private connection."""

from __future__ import annotations

import asyncio
import json
import math
import struct
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from harnyx_miner_sdk.tools.image_models import MAX_IMAGE_BYTES, ImageUploadRequest
from harnyx_miner_sdk.tools.llm_chat_stream_models import LlmChatFrame

MAX_PENDING_WORKER_TOOL_CALLS = 20

MAX_FRAME_BYTES = 64 * 1024 * 1024


class WorkerResultProtocolError(RuntimeError):
    """A worker sent an invalid or incomplete frame."""


class WorkerMessageViolationError(WorkerResultProtocolError):
    """Complete input proves this private worker violated its protocol."""


class WorkerTransportError(WorkerResultProtocolError):
    """Worker connection closed mid-frame or before terminal result."""


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class WorkerReady(Message):
    """Trusted child signal emitted after pre-exec setup and before miner code."""

    kind: Literal["ready"] = "ready"


class Invocation(Message):
    entrypoint: str
    payload: dict[str, JsonValue]
    context: dict[str, JsonValue]


class ToolCall(Message):
    kind: Literal["tool"] = "tool"
    call_id: int = Field(ge=0)
    method: str
    args: list[JsonValue]
    kwargs: dict[str, JsonValue]


class ImageUpload(Message):
    kind: Literal["image_upload"] = "image_upload"
    call_id: int = Field(ge=0)
    request: ImageUploadRequest


class WorkerError(Message):
    code: str
    exception: str
    message: str


class QueryResult(Message):
    kind: Literal["result"] = "result"
    result: JsonValue = None
    error: WorkerError | None = None


class ToolReply(Message):
    call_id: int
    result: JsonValue = None
    error: str | None = None


class ToolStreamRead(Message):
    kind: Literal["stream_read"] = "stream_read"
    call_id: int = Field(ge=0)


class ToolStreamClose(Message):
    kind: Literal["stream_close"] = "stream_close"
    call_id: int = Field(ge=0)


class StreamReply(Message):
    call_id: int
    kind: Literal["open", "frame", "closed"]
    frame: LlmChatFrame | None = None


WorkerMessage = Annotated[
    ToolCall | ImageUpload | ToolStreamRead | ToolStreamClose | QueryResult, Field(discriminator="kind"),
]
WORKER_MESSAGE = TypeAdapter(WorkerMessage)
HOST_REPLY = TypeAdapter(ToolReply | StreamReply)


def load_json(payload: bytes) -> object:
    def finite_float(value: str) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise WorkerMessageViolationError("JSON number exceeds finite float range")
        return result

    def reject_constant(value: str) -> object:
        raise WorkerMessageViolationError(f"invalid JSON constant: {value}")

    def unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise WorkerMessageViolationError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(payload, parse_float=finite_float, parse_constant=reject_constant, object_pairs_hook=unique_keys)


def decode_worker_ready(payload: bytes) -> WorkerReady:
    try:
        load_json(payload)
        return WorkerReady.model_validate_json(payload)
    except RecursionError as exc:
        raise WorkerMessageViolationError("worker JSON exceeds supported nesting depth") from exc


def decode_worker_message(payload: bytes) -> WorkerMessage:
    try:
        load_json(payload)  # Reject duplicate keys and nonfinite numbers before schema parsing.
        return WORKER_MESSAGE.validate_json(payload)
    except RecursionError as exc:
        raise WorkerMessageViolationError("worker JSON exceeds supported nesting depth") from exc


def encode(message: BaseModel) -> bytes:
    payload = json.dumps(message.model_dump(mode="json"), allow_nan=False, separators=(",", ":")).encode()
    if len(payload) > MAX_FRAME_BYTES:
        raise WorkerMessageViolationError("worker frame exceeds size limit")
    return struct.pack(">Q", len(payload)) + payload


async def read_frame(reader: asyncio.StreamReader) -> bytes:
    try:
        length = struct.unpack(">Q", await reader.readexactly(8))[0]
        if length > MAX_FRAME_BYTES:
            raise WorkerMessageViolationError("worker frame exceeds size limit")
        return await reader.readexactly(length)
    except asyncio.IncompleteReadError as exc:
        raise WorkerTransportError("worker connection closed without a complete frame") from exc


async def send(writer: asyncio.StreamWriter, message: BaseModel) -> None:
    writer.write(encode(message))
    await writer.drain()


async def read_image_payload(reader: asyncio.StreamReader, expected_size: int) -> bytes:
    """Require a typed raw frame; never interpret its bytes as control JSON."""
    try:
        if await reader.readexactly(1) != b"I":
            raise WorkerMessageViolationError("expected image payload frame")
        length = struct.unpack(">Q", await reader.readexactly(8))[0]
        if length != expected_size or not 0 < length <= MAX_IMAGE_BYTES:
            raise WorkerMessageViolationError("invalid image payload length")
        return await reader.readexactly(length)
    except asyncio.IncompleteReadError as exc:
        raise WorkerTransportError("incomplete image upload frame") from exc
