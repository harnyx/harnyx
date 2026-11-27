"""Read only the competition inputs bound to one endpoint assignment."""

from __future__ import annotations

import asyncio
import base64
import codecs
import hashlib
import json
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
from pydantic import BaseModel, ConfigDict, Field

from harnyx_commons.domain.competition_input import CompetitionInputDownload
from harnyx_commons.infrastructure.image_metadata import InvalidImageMetadataError, ProcessImageMetadataReader
from harnyx_commons.json_types import JsonObject
from harnyx_miner.tooling import require_tooling_url
from harnyx_miner_sdk.endpoint_protocol import EndpointAssignment
from harnyx_miner_sdk.tools.image_models import MAX_IMAGE_BYTES


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _List(_Arguments):
    cursor: int = Field(ge=0)


class _File(_Arguments):
    handle: int = Field(ge=0)


class _Range(_File):
    offset: int = Field(ge=0)
    length: int = Field(gt=0, le=32768)


@dataclass(frozen=True, repr=False)
class InputImage:
    data_url: str


_TOOLS = {
    "list_inputs": (_List, "List this problem's attachments. Start at cursor 0 and follow next_cursor."),
    "read_input": (_Range, "Read up to 32768 original bytes from a listed handle. Offsets count bytes."),
    "view_input_image": (_File, "View a listed PNG, JPEG or WebP as an image."),
}


class InputReadError(ValueError):
    """Safe diagnostic that may enter a model tool reply."""


class _ExpiredLinkError(Exception):
    pass


async def _manifest_entries(response: httpx.Response) -> AsyncIterator[CompetitionInputDownload]:
    # Consume the producer's JSON envelope without buffering its files array.
    chunks = response.aiter_raw(chunk_size=8192)
    utf8 = codecs.getincrementaldecoder("utf-8")()
    decoder = json.JSONDecoder()
    buffer = ""
    eof = False

    async def fill() -> None:
        nonlocal buffer, eof
        chunk = await anext(chunks, None)
        eof = chunk is None
        buffer += utf8.decode(chunk or b"", final=eof)

    async def token(literal: str) -> None:
        nonlocal buffer
        while len(buffer.lstrip()) < len(literal) and not eof:
            buffer = buffer.lstrip()
            await fill()
        buffer = buffer.lstrip()
        if not buffer.startswith(literal):
            raise InputReadError("Invalid input manifest.")
        buffer = buffer[len(literal) :]

    for literal in ("{", '"files"', ":", "["):
        await token(literal)
    first = True
    while True:
        while not buffer.strip() and not eof:
            buffer = ""
            await fill()
        buffer = buffer.lstrip()
        if buffer.startswith("]"):
            break
        if not first:
            await token(",")
        await token("{")
        buffer = "{" + buffer
        while True:
            try:
                entry, end = decoder.raw_decode(buffer)
                break
            except json.JSONDecodeError:
                if eof or len(buffer) > 65536:
                    raise InputReadError("Invalid input manifest entry.") from None
                await fill()
        if end > 65536:
            raise InputReadError("Invalid input manifest entry.")
        buffer = buffer[end:]
        first = False
        yield CompetitionInputDownload.model_validate(entry)
    await token("]")
    await token("}")
    while not eof and not buffer.strip():
        buffer = ""
        await fill()
    if buffer.strip():
        raise InputReadError("Unexpected data after the input manifest.")


class EndpointInputs:
    def __init__(
        self,
        assignment: EndpointAssignment,
        platform_base_url: str | None,
        transport: Callable[[], httpx.AsyncBaseTransport] | None = None,
    ) -> None:
        self._assignment = assignment
        self._origin = platform_base_url
        self._transport = transport or (lambda: httpx.AsyncHTTPTransport(trust_env=False))

    def refresh(self, assignment: EndpointAssignment) -> None:
        # Admission has authenticated this redelivery and matched its stable identity.
        self._assignment = assignment

    @staticmethod
    def definitions() -> list[JsonObject]:
        return [
            {"name": name, "description": description, "parameters": model.model_json_schema()}
            for name, (model, description) in _TOOLS.items()
        ]

    @staticmethod
    def handles(name: str) -> bool:
        return name in _TOOLS

    async def _page(
        self,
        transport: httpx.AsyncBaseTransport,
        start: int,
        count: int,
    ) -> tuple[list[CompetitionInputDownload], int]:
        assignment = self._assignment
        url, token = assignment.input_manifest_url, assignment.input_manifest_token
        if not url or not token:
            raise InputReadError("Input manifest is unavailable.")
        require_tooling_url(url, assignment.assignment_id, self._origin, "input-manifest")
        request = httpx.Request("GET", url, headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"})
        total = rows = 0
        digest = hashlib.sha256(b"[")
        previous = None
        selected = []
        async with aclosing(await transport.handle_async_request(request)) as response:
            if response.status_code != 200:
                raise InputReadError("Input manifest request failed.")
            async for entry in _manifest_entries(response):
                target = httpx.URL(entry.download_url)
                if target.scheme != "https" or not target.host or target.userinfo or target.fragment:
                    raise InputReadError("Invalid input download location.")
                total += entry.size_bytes
                if (previous is not None and entry.filename <= previous) or total > 1024**3:
                    raise InputReadError("Invalid input manifest.")
                previous = entry.filename
                if rows:
                    digest.update(b",")
                digest.update(
                    json.dumps(
                        [entry.filename, entry.size_bytes, entry.sha256], separators=(",", ":"), ensure_ascii=False
                    ).encode()
                )
                if start <= rows < start + count:
                    selected.append(entry)
                rows += 1
        digest.update(b"]")
        if digest.hexdigest() != assignment.input_manifest_sha256:
            raise InputReadError("Input manifest digest mismatch.")
        return selected, rows

    async def _read(self, transport: httpx.AsyncBaseTransport, file: CompetitionInputDownload, args: _File) -> bytes:
        headers = {"Accept-Encoding": "identity"}
        start, length = 0, file.size_bytes
        if isinstance(args, _Range):
            start = args.offset
            if start > file.size_bytes:
                raise InputReadError("Offset exceeds file size.")
            length = min(args.length, file.size_bytes - start)
            if length:
                headers["Range"] = f"bytes={start}-{start + length - 1}"
        elif length > MAX_IMAGE_BYTES:
            raise InputReadError("Image exceeds the encoded image limit.")
        data = bytearray()
        if length:
            request = httpx.Request("GET", file.download_url, headers=headers)
            async with aclosing(await transport.handle_async_request(request)) as response:
                if response.status_code in (401, 403):
                    raise _ExpiredLinkError
                ranged = "Range" in headers
                if response.status_code != (206 if ranged else 200):
                    raise InputReadError("Unexpected input download status.")
                interval = f"bytes {start}-{start + length - 1}/{file.size_bytes}"
                if ranged and response.headers.get("Content-Range") != interval:
                    raise InputReadError("Input range mismatch.")
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise InputReadError("Unexpected input encoding.")
                async for chunk in response.aiter_raw():
                    if len(data) + len(chunk) > length:
                        raise InputReadError("Input exceeded requested length.")
                    data.extend(chunk)
        if len(data) != length or (length == file.size_bytes and hashlib.sha256(data).hexdigest() != file.sha256):
            raise InputReadError("Input verification failed.")
        return bytes(data)

    async def call(self, name: str, arguments: JsonObject) -> str | InputImage:
        try:
            remaining = (self._assignment.expires_at - datetime.now(UTC)).total_seconds()
            if remaining <= 0:
                raise TimeoutError
            async with asyncio.timeout(remaining), self._transport() as transport:
                if name == "list_inputs":
                    cursor = _List.model_validate(arguments).cursor
                    entries, total = await self._page(transport, cursor, 32)
                    end = cursor + len(entries)
                    return json.dumps(
                        {
                            "files": [
                                {"handle": i, "filename": e.filename, "size_bytes": e.size_bytes}
                                for i, e in enumerate(entries, cursor)
                            ],
                            "next_cursor": end if end < total else None,
                        },
                        ensure_ascii=False,
                    )
                if name not in ("read_input", "view_input_image"):
                    raise InputReadError("Unknown input operation.")
                args = (_Range if name == "read_input" else _File).model_validate(arguments)
                for attempt in range(2):
                    entries, _ = await self._page(transport, args.handle, 1)
                    if not entries:
                        raise InputReadError("Unknown input handle.")
                    try:
                        data = await self._read(transport, entries[0], args)
                        break
                    except _ExpiredLinkError:
                        if attempt:
                            raise InputReadError("Input download authorization expired.") from None
                if isinstance(args, _Range):
                    try:
                        payload = {"text": data.decode("utf-8")}
                    except UnicodeDecodeError:
                        payload = {"base64": base64.b64encode(data).decode("ascii")}
                    return json.dumps({"end": args.offset + len(data), **payload}, ensure_ascii=False)
                metadata = await ProcessImageMetadataReader().read(data)
                return InputImage(f"data:{metadata.mime_type};base64," + base64.b64encode(data).decode("ascii"))
        except (InputReadError, InvalidImageMetadataError) as exc:
            return json.dumps({"error": str(exc)})
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, RuntimeError):
            # Validation and HTTP exceptions can contain credentials in the offending input.
            return json.dumps({"error": "Input request failed."})
