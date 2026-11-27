"""Own the limited metadata reader child and reap it on every completion path."""

import asyncio
import contextlib
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harnyx_miner_sdk.tools.image_models import MAX_IMAGE_PIXELS


class ImageMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mime_type: Literal["image/png", "image/jpeg", "image/webp"]
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class InvalidImageMetadataError(ValueError):
    pass


class ProcessImageMetadataReader:
    async def read(self, data: bytes) -> ImageMetadata:
        child = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            str(Path(__file__).with_name("image_metadata_child.py")),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env={},
            close_fds=True,
        )

        async def feed() -> None:
            assert child.stdin is not None
            try:
                child.stdin.write(data)
                await child.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                child.stdin.close()

        sender = asyncio.create_task(feed())
        try:
            async with asyncio.timeout(10):
                assert child.stdout is not None
                try:
                    output = await child.stdout.readexactly(1025)
                except asyncio.IncompleteReadError as exc:
                    output = exc.partial
                if len(output) > 1024:
                    raise RuntimeError("image metadata response exceeded its limit")
                await sender
                await child.wait()
            if child.returncode == 2:
                raise InvalidImageMetadataError("image metadata inspection failed")
            if child.returncode != 0:
                raise RuntimeError("image metadata reader failed or exceeded its resource limits")
            try:
                image = ImageMetadata.model_validate_json(output)
            except ValidationError:
                raise RuntimeError("image metadata reader returned an invalid response") from None
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InvalidImageMetadataError("image dimensions exceed the pixel limit")
            return image
        finally:
            sender.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sender
            if child.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    child.kill()
            # Reap only after draining the killed child's finite pipe contents.
            # wait() alone can hang if its stdout transport paused at the buffer limit.
            cleanup = asyncio.create_task(child.communicate())
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    continue
            cleanup.result()
