from __future__ import annotations

import hashlib
import os

os.environ.setdefault("EXTERNAL_CLIENT_RETRY_ATTEMPTS", "1")
os.environ.setdefault("EXTERNAL_CLIENT_RETRY_INITIAL_MS", "0")
os.environ.setdefault("EXTERNAL_CLIENT_RETRY_MAX_MS", "0")
os.environ.setdefault("EXTERNAL_CLIENT_RETRY_JITTER", "0")


def pytest_make_parametrize_id(config: object, val: object, argname: str) -> str | None:
    del config
    if isinstance(val, (str, bytes, bytearray)) and len(val) > 200:
        raw = val.encode("utf-8", errors="replace") if isinstance(val, str) else bytes(val)
        digest = hashlib.sha256(raw).hexdigest()[:8]
        return f"{argname}:{type(val).__name__}({len(val)}:{digest})"
    return None

