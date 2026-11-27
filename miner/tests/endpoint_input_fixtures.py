"""Serve a producer-format manifest and object over independent HTTP requests."""

import hashlib
import json

import httpx

from harnyx_miner.endpoint_inputs import EndpointInputs


def input_reader(assignment, files, *, download=None, size=None):
    entries = [
        {
            "filename": name,
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "download_url": f"https://objects.example/{i}?signature=secret-grant",
        }
        for i, (name, data) in enumerate(files)
    ]
    if size is not None:
        entries[0]["size_bytes"] = size
    triples = [[e["filename"], e["size_bytes"], e["sha256"]] for e in entries]
    digest = hashlib.sha256(json.dumps(triples, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    url = assignment.search_url.removesuffix("/search") + "/input-manifest"
    attached = assignment.model_copy(
        update={"input_manifest_sha256": digest, "input_manifest_url": url, "input_manifest_token": "c" * 64}
    )
    requests = []

    def handle(request):
        requests.append(request)
        if request.url.host == "platform.example":
            assert str(request.url) == url
            assert request.headers["Authorization"] == "Bearer " + "c" * 64
            payload = json.dumps({"files": entries}, ensure_ascii=False).encode()
            return httpx.Response(200, stream=httpx.ByteStream(payload))
        assert "Authorization" not in request.headers and request.url.host == "objects.example"
        if download:
            return download(request)
        data = files[int(request.url.path[1:])][1]
        if "Range" not in request.headers:
            return httpx.Response(200, stream=httpx.ByteStream(data))
        start, end = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
        return httpx.Response(
            206,
            headers={"Content-Range": f"bytes {start}-{end}/{len(data)}"},
            stream=httpx.ByteStream(data[start : end + 1]),
        )

    reader = EndpointInputs(attached, "https://platform.example", lambda: httpx.MockTransport(handle))
    return reader, attached, requests, entries


def attachment_problem(assignment, image, monkeypatch):
    """Embed an unpredictable answer in original text or lossless RGB pixels."""
    import io
    import secrets
    import sys

    from PIL import Image

    from harnyx_commons.infrastructure.image_metadata import ImageMetadata, ProcessImageMetadataReader

    value = secrets.token_bytes(3)
    if image:
        stream = io.BytesIO()
        Image.new("RGB", (1, 1), tuple(value)).save(stream, format="PNG")
        files = [("problem.png", stream.getvalue())]
        if sys.platform != "linux":
            # The restricted Linux metadata child is covered in the packaged image.
            async def inspect(self, data):
                with Image.open(io.BytesIO(data)) as picture:
                    assert picture.format == "PNG"
                    return ImageMetadata(mime_type="image/png", width=picture.width, height=picture.height)

            monkeypatch.setattr(ProcessImageMetadataReader, "read", inspect)
    else:
        files = [("problem.txt", value.hex().encode())]
    reader, _, _, _ = input_reader(assignment, files)
    return reader, value.hex()


def read_test_pixel(data_url):
    import base64
    import io

    from PIL import Image

    prefix, encoded = data_url.split(",", 1)
    assert prefix == "data:image/png;base64"
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as picture:
        return bytes(picture.getpixel((0, 0))).hex()
