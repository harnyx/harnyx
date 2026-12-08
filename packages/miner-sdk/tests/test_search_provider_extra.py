from __future__ import annotations

import pytest
from pydantic import ValidationError

from harnyx_miner_sdk.tools.search_models import FetchPageRequest, SearchWebSearchRequest
from harnyx_miner_sdk.tools.search_provider_extra import (
    DeepSeekSearchExtra,
    EpochalFetchExtra,
    EpochalLocation,
    EpochalSearchExtra,
    ExaSearchExtra,
    FirecrawlFetchExtra,
    FirecrawlSearchExtra,
    OctenFetchExtra,
    OctenSearchExtra,
    TavilyFetchExtra,
)


@pytest.mark.parametrize("categories", [["developer"], [{"type": "developer"}]])
def test_firecrawl_developer_category_survives_request_serialization(categories: list[str | dict[str, str]]) -> None:
    request = SearchWebSearchRequest.model_validate({
        "provider": "firecrawl",
        "search_queries": ["httpx timeout configuration"],
        "provider_extra": {"categories": categories},
    })

    assert isinstance(request.provider_extra, FirecrawlSearchExtra)
    assert request.provider_extra.to_provider_payload() == {"categories": categories}


@pytest.mark.parametrize("categories", [
    ["developer", "pdf"],
    [{"type": "research"}, {"type": "developer"}],
    ["developer", {"type": "pdf"}],
    ["developer", "developer"],
])
def test_firecrawl_rejects_nonexclusive_developer_search_before_execution(
    categories: list[str | dict[str, str]],
) -> None:
    with pytest.raises(ValidationError, match="developer must be the only category"):
        SearchWebSearchRequest.model_validate({
            "provider": "firecrawl", "search_queries": ["query"],
            "provider_extra": {"categories": categories},
        })


@pytest.mark.parametrize("categories", [["github"], [{"type": "github"}]])
def test_firecrawl_rejects_removed_github_category_before_execution(categories: list[str | dict[str, str]]) -> None:
    with pytest.raises(ValidationError, match="categories"):
        SearchWebSearchRequest.model_validate({
            "provider": "firecrawl", "search_queries": ["query"],
            "provider_extra": {"categories": categories},
        })


@pytest.mark.parametrize("categories", [["research", "pdf"], [{"type": "research"}, {"type": "pdf"}], []])
def test_firecrawl_preserves_other_category_combinations(categories: list[str | dict[str, str]]) -> None:
    extra = FirecrawlSearchExtra.model_validate({"categories": categories})

    assert extra.to_provider_payload() == {"categories": categories}


@pytest.mark.parametrize("queries,num", [(["x" * 129], 5), (["x" * 65, "y" * 65], 5), (["query"], 51)])
def test_deepseek_rejects_requests_that_exceed_vendor_limits_before_execution(queries, num):
    with pytest.raises(ValidationError, match="DeepSeek"):
        SearchWebSearchRequest(provider="deepseek", search_queries=queries, num=num)


def test_deepseek_preserves_native_retrieval_options_and_rejects_foreign_options():
    request = SearchWebSearchRequest.model_validate({
        "provider": "deepseek", "search_queries": ["x" * 128], "num": 50,
        "provider_extra": {"need_content": True, "ori_question": "original", "localization": "8.8.8.8"},
    })
    assert isinstance(request.provider_extra, DeepSeekSearchExtra)
    assert request.provider_extra.to_provider_payload() == {
        "need_content": True, "ori_question": "original", "localization": "8.8.8.8",
    }
    with pytest.raises(ValidationError, match="Extra inputs"):
        FetchPageRequest(provider="deepseek", url="https://example.com", provider_extra={"format": "html"})
    with pytest.raises(ValidationError, match="Extra inputs"):
        SearchWebSearchRequest(provider="deepseek", search_queries=["query"], provider_extra={"include_answer": True})


@pytest.mark.parametrize("localization", ["8.8.8.8", "2001:db8::1", "", None])
def test_deepseek_localization_preserves_valid_ips_and_unlocalized_defaults(localization):
    request = SearchWebSearchRequest.model_validate({
        "provider": "deepseek", "search_queries": ["query"],
        "provider_extra": {"localization": localization},
    })
    assert isinstance(request.provider_extra, DeepSeekSearchExtra)
    payload = request.provider_extra.to_provider_payload()
    assert payload.get("localization") == localization
    assert request.model_dump(mode="json")["provider_extra"]["localization"] == localization
    if localization is None:
        assert "localization" not in payload
    assert DeepSeekSearchExtra().to_provider_payload() == {"need_content": False}


@pytest.mark.parametrize("localization", ["not-an-ip", "999.1.2.3", "2001:db8::xyz", "8.8.8.8/24", 123])
def test_deepseek_rejects_invalid_localization_before_a_provider_request(localization):
    with pytest.raises(ValidationError, match="localization"):
        SearchWebSearchRequest.model_validate({
            "provider": "deepseek", "search_queries": ["query"],
            "provider_extra": {"localization": localization},
        })


def test_exa_search_extra_is_selected_by_provider() -> None:
    request = SearchWebSearchRequest.model_validate(
        {
            "provider": "exa",
            "search_queries": ["harnyx"],
            "provider_extra": {"type": "fast", "include_domains": ["harnyx.ai"]},
        }
    )

    assert isinstance(request.provider_extra, ExaSearchExtra)
    assert request.provider_extra.to_provider_payload() == {
        "type": "fast",
        "includeDomains": ["harnyx.ai"],
    }


def test_tavily_fetch_extra_requires_query_for_chunks() -> None:
    with pytest.raises(ValidationError, match="requires query"):
        FetchPageRequest.model_validate(
            {
                "provider": "tavily",
                "url": "https://example.com",
                "provider_extra": {"chunks_per_source": 2},
            }
        )

    request = FetchPageRequest.model_validate(
        {
            "provider": "tavily",
            "url": "https://example.com",
            "provider_extra": {"query": "relevant section", "chunks_per_source": 2},
        }
    )
    assert isinstance(request.provider_extra, TavilyFetchExtra)


def test_search_extra_rejects_generated_output_state_and_unsupported_controls() -> None:
    rejected_controls = [
        ("exa", {"type": "deep"}, "auto.*instant.*fast"),
        ("exa", {"output_schema": {"type": "string"}}, "[Ee]xtra inputs"),
        ("tavily", {"include_answer": True}, "[Ee]xtra inputs"),
        ("tavily", {"search_depth": "fast", "safe_search": True}, "cannot be combined"),
        ("tavily", {"search_depth": "ultra-fast", "safe_search": True}, "cannot be combined"),
        ("firecrawl", {"scrape_options": {"formats": ["summary"]}}, "[Ee]xtra inputs"),
        ("parallel", {"session_id": "cross-call-state"}, "[Ee]xtra inputs"),
    ]
    for provider, provider_extra, error in rejected_controls:
        with pytest.raises(ValidationError, match=error):
            SearchWebSearchRequest.model_validate(
                {
                    "provider": provider,
                    "search_queries": ["harnyx"],
                    "provider_extra": provider_extra,
                }
            )


def test_exa_company_filters_reject_documented_incompatible_fields() -> None:
    with pytest.raises(ValidationError, match="do not support"):
        SearchWebSearchRequest.model_validate(
            {
                "provider": "exa",
                "search_queries": ["harnyx"],
                "provider_extra": {
                    "category": "company",
                    "start_published_date": "2026-01-01T00:00:00Z",
                },
            }
        )


def test_exa_defaults_to_non_deep_auto_search() -> None:
    request = SearchWebSearchRequest.model_validate(
        {
            "provider": "exa",
            "search_queries": ["harnyx"],
        }
    )

    assert request.provider_extra is None
    assert ExaSearchExtra().to_provider_payload()["type"] == "auto"


@pytest.mark.parametrize("search_depth", ("basic",))
def test_tavily_accepts_ordinary_search_depths(search_depth: str) -> None:
    request = SearchWebSearchRequest.model_validate(
        {
            "provider": "tavily",
            "search_queries": ["harnyx"],
            "provider_extra": {"search_depth": search_depth},
        }
    )

    assert request.provider_extra is not None
    assert request.provider_extra.to_provider_payload()["search_depth"] == search_depth


def test_tavily_ultra_fast_rejects_chunk_controls_it_cannot_apply() -> None:
    with pytest.raises(ValidationError, match="chunks_per_source cannot be combined"):
        SearchWebSearchRequest.model_validate(
            {
                "provider": "tavily",
                "search_queries": ["harnyx"],
                "provider_extra": {"search_depth": "ultra-fast", "chunks_per_source": 2},
            }
        )


def test_tavily_accepts_documented_time_ranges() -> None:
    for time_range in ("day", "week", "month", "year", "d", "w", "m", "y"):
        request = SearchWebSearchRequest.model_validate(
            {
                "provider": "tavily",
                "search_queries": ["harnyx"],
                "provider_extra": {"time_range": time_range},
            }
        )

        assert request.provider_extra is not None
        assert request.provider_extra.to_provider_payload()["time_range"] == time_range


def test_parallel_accepts_turbo_search_mode() -> None:
    request = SearchWebSearchRequest.model_validate(
        {
            "provider": "parallel",
            "search_queries": ["harnyx"],
            "provider_extra": {"mode": "turbo"},
        }
    )

    assert request.provider_extra is not None
    assert request.provider_extra.to_provider_payload()["mode"] == "turbo"


def test_exa_fetch_rejects_disabling_text_content() -> None:
    with pytest.raises(ValidationError, match="Input should be True"):
        FetchPageRequest.model_validate(
            {
                "provider": "exa",
                "url": "https://example.com",
                "provider_extra": {"text": False},
            }
        )


def test_firecrawl_fetch_rejects_disabling_pdf_parsing() -> None:
    with pytest.raises(ValidationError, match="Input should be True"):
        FetchPageRequest.model_validate(
            {
                "provider": "firecrawl",
                "url": "https://example.com/document.pdf",
                "provider_extra": {"parse_pdf": False},
            }
        )


def test_firecrawl_fetch_accepts_documented_enhanced_proxy() -> None:
    request = FetchPageRequest.model_validate(
        {
            "provider": "firecrawl",
            "url": "https://example.com",
            "provider_extra": {"proxy": "enhanced"},
        }
    )

    assert request.provider_extra is not None
    assert request.provider_extra.to_provider_payload()["proxy"] == "enhanced"


@pytest.mark.parametrize(
    "formats",
    [
        ["rawHtml"],
    ],
)
def test_firecrawl_fetch_preserves_provider_formats(formats: list[str]) -> None:
    request = FetchPageRequest.model_validate(
        {
            "provider": "firecrawl",
            "url": "https://example.com",
            "provider_extra": {"formats": formats},
        }
    )

    assert isinstance(request.provider_extra, FirecrawlFetchExtra)
    assert request.provider_extra.to_provider_payload()["formats"] == formats


@pytest.mark.parametrize(
    "formats",
    [
        [],
    ],
)
def test_firecrawl_fetch_rejects_empty_or_unsupported_formats(formats: list[str]) -> None:
    with pytest.raises(ValidationError):
        FetchPageRequest.model_validate(
            {
                "provider": "firecrawl",
                "url": "https://example.com",
                "provider_extra": {"formats": formats},
            }
        )


@pytest.mark.parametrize("extra", [None, {}])
def test_expand_is_fetch_only_and_accepts_only_fixed_options(extra):
    fetch = FetchPageRequest.model_validate(
        {"provider": "expand", "url": "https://example.com", "provider_extra": extra}
    )
    assert fetch.provider == "expand"
    with pytest.raises(ValidationError):
        SearchWebSearchRequest.model_validate(
            {"provider": "expand", "search_queries": ["query"], "provider_extra": extra}
        )
    with pytest.raises(ValidationError):
        FetchPageRequest.model_validate(
            {"provider": "expand", "url": "https://example.com", "provider_extra": {"formats": ["markdown"]}}
        )


@pytest.mark.parametrize("url", [
    "file:///tmp/page", "ftp://example.com/page", "https:///page",
    "https://user@example.com", "https://user:pass@example.com",
    "https://@example.com", "https://example .com/page", "https://example.com:invalid/",
    "https://example.com/" + "a" * 8192,
])
def test_deepseek_fetch_rejects_urls_outside_vendor_contract(url):
    with pytest.raises(ValidationError):
        FetchPageRequest(provider="deepseek", url=url)


@pytest.mark.parametrize("url", [
    "https://EXAMPLE.com/a%2Fb?q=x#fragment",
    "http://localhost:8080/page", "https://[2001:db8::1]/page",
    "https://example.com/" + "a" * (8192 - len("https://example.com/")),
])
def test_deepseek_fetch_preserves_valid_url_and_citation_identity(url):
    request = FetchPageRequest(provider="deepseek", url=url)
    assert request.url == url
    assert request.model_dump(mode="json")["url"] == url


def test_deepseek_url_constraints_do_not_change_other_providers():
    assert FetchPageRequest(provider="tavily", url="custom-page-id").url == "custom-page-id"


@pytest.mark.parametrize(
    "payload",
    [
        {"provider": "octen", "search_queries": ["harnyx"]},
        {"provider": "octen", "search_queries": ["harnyx"], "provider_extra": None},
        {"provider": "octen", "search_queries": ["harnyx"], "provider_extra": {}},
        {"provider": "octen", "search_queries": ["harnyx"], "provider_extra": {"mode": "standard"}},
        {"provider": "octen", "search_queries": ["harnyx"], "provider_extra": {"mode": "fast", "include_images": True}},
        {"provider": "octen", "search_queries": ["x" * 501], "provider_extra": {"mode": "fast"}},
        {"provider": "octen", "search_queries": ["harnyx"], "num": 101, "provider_extra": {"mode": "fast"}},
    ],
)
def test_octen_search_requires_explicit_mode_and_valid_limits(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SearchWebSearchRequest.model_validate(payload)


@pytest.mark.parametrize(
    ("mode", "expected_payload"),
    [
        ("fast", {"result_type": "standard"}),
        ("dynamic", {"result_type": "dynamic"}),
        ("premier", {}),
    ],
)
def test_octen_search_accepts_explicit_modes_and_translates_wire_payload(
    mode: str, expected_payload: dict[str, object]
) -> None:
    request = SearchWebSearchRequest.model_validate(
        {
            "provider": "octen",
            "search_queries": ["harnyx"],
            "num": 10,
            "provider_extra": {"mode": mode, "include_domains": ["octen.ai"]},
        }
    )

    assert isinstance(request.provider_extra, OctenSearchExtra)
    assert request.provider_extra.mode == mode
    assert request.provider_extra.to_provider_payload() == {
        **expected_payload,
        "include_domains": ["octen.ai"],
    }
    dumped = request.model_dump(exclude_none=True, mode="json")
    assert dumped["provider_extra"]["mode"] == mode


def test_octen_fetch_accepts_optional_extract_options_and_enforces_url_limit() -> None:
    default_req = FetchPageRequest.model_validate({"provider": "octen", "url": "https://octen.ai/"})
    assert default_req.provider_extra is None

    custom_req = FetchPageRequest.model_validate(
        {
            "provider": "octen",
            "url": "https://octen.ai/",
            "provider_extra": {"mode": "advanced", "query": "pricing", "format": "text", "timeout": 45},
        }
    )
    assert isinstance(custom_req.provider_extra, OctenFetchExtra)
    assert custom_req.provider_extra.to_provider_payload() == {
        "mode": "advanced",
        "query": "pricing",
        "format": "text",
        "timeout": 45,
    }

    with pytest.raises(ValidationError, match="2048"):
        FetchPageRequest.model_validate({"provider": "octen", "url": "https://octen.ai/" + ("a" * 2040)})


@pytest.mark.parametrize(
    "payload",
    [
        {"provider": "epochal", "search_queries": ["x" * 1001]},
        {"provider": "epochal", "search_queries": ["harnyx"], "num": 21},
        {"provider": "epochal", "search_queries": ["harnyx"], "provider_extra": {"limit": 5}},
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {"domains": ["example.com"], "exclude_domains": ["example.com"]},
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {"domains": [f"d{i}.example.com" for i in range(201)]},
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {"languages": ["e"]},
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {"location": "USA"},
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {
                "published_after": "2026-06-01T00:00:00Z",
                "published_before": "2026-06-01T00:00:00Z",
            },
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {"published_after": "2026-06-01T00:00:00"},
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {"published_before": "2026-06-02T00:00:00"},
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {
                "published_after": "2026-06-01T00:00:00",
                "published_before": "2026-06-02T00:00:00Z",
            },
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {
                "published_after": "2026-06-01T00:00:00Z",
                "published_before": "2026-06-02T00:00:00",
            },
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {"published_after": 1700000000},
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {"published_before": 1700000000.5},
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {"published_after": "1700000000"},
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {"published_after": "2026-06-01"},
        },
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "provider_extra": {"categories": ["invalid_category"]},
        },
    ],
)
def test_epochal_search_validates_limits_and_extra_fields(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SearchWebSearchRequest.model_validate(payload)


def test_epochal_search_and_fetch_accept_valid_extras() -> None:
    search_req = SearchWebSearchRequest.model_validate(
        {
            "provider": "epochal",
            "search_queries": ["harnyx"],
            "num": 15,
            "provider_extra": {
                "domains": ["example.com"],
                "languages": ["en", "pt-BR"],
                "location": {"country": "US", "latitude": 37.7749, "longitude": -122.4194},
                "categories": ["news", "publications"],
                "include_text": True,
            },
        }
    )
    assert isinstance(search_req.provider_extra, EpochalSearchExtra)
    assert isinstance(search_req.provider_extra.location, EpochalLocation)

    fetch_req = FetchPageRequest.model_validate(
        {
            "provider": "epochal",
            "url": "https://example.com/page",
            "provider_extra": {"max_characters": 4000, "max_age": 3600},
        }
    )
    assert isinstance(fetch_req.provider_extra, EpochalFetchExtra)
    assert fetch_req.provider_extra.max_age == 3600
    assert fetch_req.provider_extra.to_provider_payload() == {"max_characters": 4000}

    with pytest.raises(ValidationError):
        FetchPageRequest.model_validate({"provider": "epochal", "url": "not-a-url"})
