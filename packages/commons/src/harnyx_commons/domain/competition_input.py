"""Immutable identity and scoped read access for a competition input."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CompetitionInputDownload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    filename: str
    size_bytes: int = Field(ge=0, le=1024**3)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    download_url: str = Field(min_length=1, repr=False)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, name: str) -> str:
        if not name or name in (".", "..") or any(c in name for c in ("/", "\\", "\x00")) or len(name.encode()) > 255:
            raise ValueError("expected a single UTF-8 filename")
        return name
