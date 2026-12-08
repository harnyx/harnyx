"""Strict provider-specific controls for miner web search and page fetch calls."""

from __future__ import annotations

from datetime import date, datetime
from ipaddress import ip_address
from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator


class _SearchExtra(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    def to_provider_payload(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True, mode="json", by_alias=True)


class DeSearchSearchExtra(_SearchExtra):
    start: int | None = Field(default=None, ge=0)


class DeSearchFetchExtra(_SearchExtra):
    format: Literal["text", "html"] = "text"
    js: bool | None = None
    wait: int | None = Field(default=None, ge=0)


class DeepSeekSearchExtra(_SearchExtra):
    ori_question: str | None = Field(default=None, min_length=1, max_length=128)
    localization: str | None = None
    need_content: bool = False

    @field_validator("localization")
    @classmethod
    def _validate_localization(cls, value: str | None) -> str | None:
        if value:
            ip_address(value)
        return value


class DeepSeekFetchExtra(_SearchExtra):
    """DeepSeek fetch accepts only the common URL argument."""


class ExpandFetchExtra(_SearchExtra):
    """Expand uses the fixed full-page Markdown and State JSON request."""


class ParallelSourcePolicy(_SearchExtra):
    include_domains: tuple[str, ...] | None = None
    exclude_domains: tuple[str, ...] | None = None
    after_date: date | None = None

    @model_validator(mode="after")
    def _validate_domains(self) -> ParallelSourcePolicy:
        if self.include_domains and self.exclude_domains:
            raise ValueError("Parallel include_domains and exclude_domains cannot be combined")
        return self


class ParallelFetchPolicy(_SearchExtra):
    max_age_seconds: int | None = Field(default=None, ge=0)
    disable_cache_fallback: bool | None = None


class ParallelExcerptSettings(_SearchExtra):
    max_chars_per_result: int | None = Field(default=None, gt=0)


class ParallelSearchExtra(_SearchExtra):
    mode: Literal["turbo", "basic", "advanced"] | None = None
    max_chars_total: int | None = Field(default=None, gt=0)
    source_policy: ParallelSourcePolicy | None = None
    fetch_policy: ParallelFetchPolicy | None = None
    excerpt_settings: ParallelExcerptSettings | None = None
    location: str | None = Field(default=None, min_length=2, max_length=2)


class ParallelFetchExtra(_SearchExtra):
    objective: str | None = Field(default=None, min_length=1)
    max_chars_total: int | None = Field(default=None, gt=0)
    fetch_policy: ParallelFetchPolicy | None = None
    excerpt_settings: ParallelExcerptSettings | None = None
    full_content: bool | None = None


class FirecrawlCategory(_SearchExtra):
    type: Literal["developer", "research", "pdf"]


class FirecrawlSearchExtra(_SearchExtra):
    categories: tuple[FirecrawlCategory | Literal["developer", "research", "pdf"], ...] | None = None
    include_domains: tuple[str, ...] | None = Field(default=None, alias="includeDomains")
    exclude_domains: tuple[str, ...] | None = Field(default=None, alias="excludeDomains")
    tbs: str | None = Field(default=None, min_length=1)
    location: str | None = Field(default=None, min_length=1)
    country: str | None = Field(default=None, min_length=2, max_length=2)
    ignore_invalid_urls: bool | None = Field(default=None, alias="ignoreInvalidURLs")
    privacy_mode: Literal["anon"] | None = None

    @model_validator(mode="after")
    def _validate_categories(self) -> FirecrawlSearchExtra:
        if self.categories and len(self.categories) > 1:
            if any(
                (category.type if isinstance(category, FirecrawlCategory) else category) == "developer"
                for category in self.categories
            ):
                raise ValueError("Firecrawl developer must be the only category")
        return self

    @model_validator(mode="after")
    def _validate_domains(self) -> FirecrawlSearchExtra:
        if self.include_domains and self.exclude_domains:
            raise ValueError("Firecrawl include_domains and exclude_domains cannot be combined")
        return self

    def to_provider_payload(self) -> dict[str, Any]:
        payload = super().to_provider_payload()
        privacy_mode = payload.pop("privacy_mode", None)
        if privacy_mode is not None:
            payload["enterprise"] = [privacy_mode]
        return payload


class FirecrawlLocation(_SearchExtra):
    country: str | None = Field(default=None, min_length=2, max_length=2)
    languages: tuple[str, ...] | None = None


class FirecrawlFetchExtra(_SearchExtra):
    formats: tuple[Literal["markdown", "rawHtml"], ...] = Field(
        default=("markdown",),
        min_length=1,
    )
    only_main_content: bool | None = Field(default=None, alias="onlyMainContent")
    include_tags: tuple[str, ...] | None = Field(default=None, alias="includeTags")
    exclude_tags: tuple[str, ...] | None = Field(default=None, alias="excludeTags")
    max_age: int | None = Field(default=None, alias="maxAge", ge=0)
    min_age: int | None = Field(default=None, alias="minAge", ge=0)
    wait_for: int | None = Field(default=None, alias="waitFor", ge=0)
    mobile: bool | None = None
    parse_pdf: Literal[True] | None = Field(default=None, alias="parsers")
    location: FirecrawlLocation | None = None
    remove_base64_images: bool | None = Field(default=None, alias="removeBase64Images")
    block_ads: bool | None = Field(default=None, alias="blockAds")
    proxy: Literal["basic", "enhanced", "auto"] | None = None
    store_in_cache: bool | None = Field(default=None, alias="storeInCache")

    def to_provider_payload(self) -> dict[str, Any]:
        payload = super().to_provider_payload()
        parse_pdf = payload.pop("parsers", None)
        if parse_pdf is not None:
            payload["parsers"] = ["pdf"]
        return payload


class ExaSearchExtra(_SearchExtra):
    type: Literal["auto", "instant", "fast"] = "auto"
    category: Literal["company", "publication", "news", "personal site", "financial report", "people"] | None = None
    include_domains: tuple[str, ...] | None = Field(default=None, alias="includeDomains", max_length=1200)
    exclude_domains: tuple[str, ...] | None = Field(default=None, alias="excludeDomains", max_length=1200)
    start_published_date: datetime | None = Field(default=None, alias="startPublishedDate")
    end_published_date: datetime | None = Field(default=None, alias="endPublishedDate")
    user_location: str | None = Field(default=None, alias="userLocation", min_length=2, max_length=2)
    moderation: bool | None = None

    @model_validator(mode="after")
    def _validate_category_filters(self) -> ExaSearchExtra:
        if self.category in {"company", "people"} and (
            self.start_published_date is not None
            or self.end_published_date is not None
            or self.exclude_domains is not None
        ):
            raise ValueError("Exa company/people searches do not support published dates or exclude_domains")
        return self


class ExaTextOptions(_SearchExtra):
    max_characters: int | None = Field(default=None, alias="maxCharacters", gt=0)
    verbosity: Literal["compact", "standard", "full"] | None = None
    include_html_tags: bool | None = Field(default=None, alias="includeHtmlTags")


class ExaFetchExtra(_SearchExtra):
    text: ExaTextOptions | Literal[True] = True
    max_age_hours: int | None = Field(default=None, alias="maxAgeHours", ge=-1, le=720)
    livecrawl_timeout: int | None = Field(default=None, alias="livecrawlTimeout", gt=0, le=90_000)


class TavilySearchExtra(_SearchExtra):
    search_depth: Literal["basic", "advanced", "fast", "ultra-fast"] = "fast"
    chunks_per_source: int | None = Field(default=None, ge=1, le=3)
    topic: Literal["general", "news", "finance"] = "general"
    time_range: Literal["day", "week", "month", "year", "d", "w", "m", "y"] | None = None
    start_date: date | None = None
    end_date: date | None = None
    include_domains: tuple[str, ...] | None = Field(default=None, max_length=300)
    exclude_domains: tuple[str, ...] | None = Field(default=None, max_length=150)
    country: str | None = Field(default=None, min_length=1)
    include_favicon: bool | None = None
    exact_match: bool | None = None
    safe_search: bool | None = None

    @model_validator(mode="after")
    def _validate_combinations(self) -> TavilySearchExtra:
        if self.country is not None and self.topic != "general":
            raise ValueError("Tavily country is only supported for the general topic")
        if self.safe_search is True and self.search_depth in {"fast", "ultra-fast"}:
            raise ValueError("Tavily safe_search cannot be combined with fast or ultra-fast search_depth")
        if self.chunks_per_source is not None and self.search_depth == "ultra-fast":
            raise ValueError("Tavily chunks_per_source cannot be combined with ultra-fast search_depth")
        return self


class TavilyFetchExtra(_SearchExtra):
    query: str | None = Field(default=None, min_length=1)
    chunks_per_source: int | None = Field(default=None, ge=1, le=5)
    extract_depth: Literal["basic", "advanced"] = "basic"
    format: Literal["text", "markdown"] = "markdown"

    @model_validator(mode="after")
    def _validate_chunks(self) -> TavilyFetchExtra:
        if self.chunks_per_source is not None and self.query is None:
            raise ValueError("Tavily fetch chunks_per_source requires query")
        return self


OctenSearchMode = Literal["fast", "dynamic", "premier"]
OctenLanguage = Literal[
    "ar", "de", "en", "es", "fr", "hi", "id", "it", "ja", "ko",
    "nl", "pl", "pt", "ru", "th", "tr", "vi", "zh",
]


class OctenHighlightOptions(_SearchExtra):
    enable: bool = True
    max_tokens: int | None = Field(default=None, ge=100, le=20_000)


class OctenFullContentOptions(_SearchExtra):
    enable: bool = False
    max_tokens: int | None = Field(default=None, ge=100, le=100_000)


class OctenSearchExtra(_SearchExtra):
    mode: OctenSearchMode
    include_domains: tuple[str, ...] | None = Field(default=None, max_length=1200)
    exclude_domains: tuple[str, ...] | None = Field(default=None, max_length=1200)
    include_text: tuple[str, ...] | None = Field(default=None, max_length=5)
    exclude_text: tuple[str, ...] | None = Field(default=None, max_length=5)
    time_basis: Literal["auto", "published", "crawled"] | None = None
    time_range: Literal["day", "week", "month", "year", "d", "w", "m", "y"] | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    language: tuple[OctenLanguage, ...] | None = None
    highlight: OctenHighlightOptions | None = None
    full_content: OctenFullContentOptions | None = None
    format: Literal["markdown", "text"] | None = None
    safesearch: Literal["off", "strict"] | None = None

    def to_provider_payload(self) -> dict[str, Any]:
        payload = super().to_provider_payload()
        mode = payload.pop("mode")
        if mode == "fast":
            payload["result_type"] = "standard"
        elif mode == "dynamic":
            payload["result_type"] = "dynamic"
        return payload


class OctenFetchExtra(_SearchExtra):
    mode: Literal["standard", "advanced", "auto"] = "standard"
    query: str | None = Field(default=None, min_length=1, max_length=500)
    max_age_seconds: int | None = Field(default=None, ge=300, le=31_536_000)
    format: Literal["markdown", "text"] = "markdown"
    timeout: int | None = Field(default=None, ge=1, le=60)


EpochalSearchCategory = Literal[
    "news", "finance", "legal", "publications", "companies", "people", "maps"
]


class EpochalLocation(_SearchExtra):
    country: str | None = Field(default=None, min_length=2, max_length=2)
    latitude: float = Field(ge=-90.0, le=90.0, allow_inf_nan=False)
    longitude: float = Field(ge=-180.0, le=180.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_country_code(self) -> EpochalLocation:
        if self.country is not None and (not self.country.isascii() or not self.country.isalpha()):
            raise ValueError("Epochal location country must be a two-letter ISO country code")
        return self


class EpochalSearchExtra(_SearchExtra):
    domains: tuple[str, ...] | None = None
    exclude_domains: tuple[str, ...] | None = None
    languages: tuple[str, ...] | None = Field(default=None, max_length=8)
    location: str | EpochalLocation | None = None
    published_after: datetime | None = None
    published_before: datetime | None = None
    categories: tuple[EpochalSearchCategory, ...] | None = None
    include_text: bool | None = None

    @field_validator("published_after", "published_before", mode="before")
    @classmethod
    def _require_rfc3339_timestamp(cls, value: object) -> object:
        if value is None or isinstance(value, datetime):
            return value
        if not isinstance(value, str):
            raise ValueError("Epochal published timestamps must be timezone-aware RFC 3339 strings")
        text = value.strip()
        if not text or ("T" not in text and "t" not in text and " " not in text):
            raise ValueError("Epochal published timestamps must be timezone-aware RFC 3339 strings")
        return text

    @model_validator(mode="after")
    def _validate_epochal_search_extra(self) -> EpochalSearchExtra:
        domains = self.domains or ()
        exclude_domains = self.exclude_domains or ()
        if len(domains) + len(exclude_domains) > 200:
            raise ValueError("Epochal domains and exclude_domains cannot exceed 200 entries combined")
        for entry in (*domains, *exclude_domains):
            if not entry.strip() or len(entry) > 2048:
                raise ValueError("Epochal domain entries must be 1 to 2048 characters")
        if set(domains) & set(exclude_domains):
            raise ValueError("Epochal domains and exclude_domains must not overlap")
        if self.languages is not None:
            for tag in self.languages:
                if len(tag) < 2 or len(tag) > 35:
                    raise ValueError("Epochal language tags must be 2 to 35 characters")
        if isinstance(self.location, str) and (
            len(self.location) != 2 or not self.location.isascii() or not self.location.isalpha()
        ):
            raise ValueError("Epochal location string must be a two-letter ISO country code")
        if self.published_after is not None and (
            self.published_after.tzinfo is None or self.published_after.utcoffset() is None
        ):
            raise ValueError("Epochal published_after must be a timezone-aware RFC 3339 timestamp")
        if self.published_before is not None and (
            self.published_before.tzinfo is None or self.published_before.utcoffset() is None
        ):
            raise ValueError("Epochal published_before must be a timezone-aware RFC 3339 timestamp")
        if (
            self.published_after is not None
            and self.published_before is not None
            and self.published_before <= self.published_after
        ):
            raise ValueError("Epochal published_before must be later than published_after")
        return self


class EpochalFetchExtra(_SearchExtra):
    max_characters: int | None = Field(default=None, ge=1, le=1_000_000)
    max_age: int | None = Field(default=None, ge=0)

    def to_provider_payload(self) -> dict[str, Any]:
        payload = super().to_provider_payload()
        payload.pop("max_age", None)
        return payload


SearchWebProviderExtra: TypeAlias = (
    DeepSeekSearchExtra | DeSearchSearchExtra | ParallelSearchExtra
    | FirecrawlSearchExtra | ExaSearchExtra | TavilySearchExtra | OctenSearchExtra
    | EpochalSearchExtra
)
FetchPageProviderExtra: TypeAlias = (
    DeepSeekFetchExtra | DeSearchFetchExtra | ParallelFetchExtra | FirecrawlFetchExtra
    | ExaFetchExtra | TavilyFetchExtra | ExpandFetchExtra | OctenFetchExtra
    | EpochalFetchExtra
)

_SEARCH_MODELS = {
    "deepseek": TypeAdapter(DeepSeekSearchExtra),
    "desearch": TypeAdapter(DeSearchSearchExtra),
    "parallel": TypeAdapter(ParallelSearchExtra),
    "firecrawl": TypeAdapter(FirecrawlSearchExtra),
    "exa": TypeAdapter(ExaSearchExtra),
    "tavily": TypeAdapter(TavilySearchExtra),
    "octen": TypeAdapter(OctenSearchExtra),
    "epochal": TypeAdapter(EpochalSearchExtra),
}
_FETCH_MODELS = {
    "deepseek": TypeAdapter(DeepSeekFetchExtra),
    "expand": TypeAdapter(ExpandFetchExtra),
    "desearch": TypeAdapter(DeSearchFetchExtra),
    "parallel": TypeAdapter(ParallelFetchExtra),
    "firecrawl": TypeAdapter(FirecrawlFetchExtra),
    "exa": TypeAdapter(ExaFetchExtra),
    "tavily": TypeAdapter(TavilyFetchExtra),
    "octen": TypeAdapter(OctenFetchExtra),
    "epochal": TypeAdapter(EpochalFetchExtra),
}


def validate_search_provider_extra(
    *, operation: Literal["search_web", "fetch_page"], provider: str, provider_extra: object
) -> SearchWebProviderExtra | FetchPageProviderExtra | None:
    if provider_extra is None:
        return None
    models = _SEARCH_MODELS if operation == "search_web" else _FETCH_MODELS
    try:
        adapter = models[provider]
    except KeyError as exc:
        raise ValueError(f"provider_extra is not supported for provider {provider!r}") from exc
    return adapter.validate_python(provider_extra)


__all__ = [
    "DeepSeekSearchExtra", "DeepSeekFetchExtra",
    "EpochalFetchExtra", "EpochalLocation", "EpochalSearchCategory", "EpochalSearchExtra",
    "ExpandFetchExtra", "DeSearchFetchExtra", "DeSearchSearchExtra", "ExaFetchExtra", "ExaSearchExtra",
    "FetchPageProviderExtra", "FirecrawlFetchExtra", "FirecrawlSearchExtra",
    "OctenFetchExtra", "OctenFullContentOptions", "OctenHighlightOptions", "OctenLanguage",
    "OctenSearchExtra", "OctenSearchMode",
    "ParallelFetchExtra", "ParallelSearchExtra", "SearchWebProviderExtra",
    "TavilyFetchExtra", "TavilySearchExtra", "validate_search_provider_extra",
]
