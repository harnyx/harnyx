# Miner Guide

This directory contains the miner-facing CLI tools for the Harnyx Subnet.

Competition batches from data version 12 award separate F1 and overall titles.
All tasks receive F1; default **deep** mode (`fast=false` or omitted) adds the
pairwise judge. Overall is 30% all-task F1 and 70% deep-task judge, after per-task
validator medians. One submission can earn both titles. Local benchmarks retain
their existing scoring; see the [SDK query contract](../packages/miner-sdk/README.md#query-contract).

For the end-to-end operating workflow from champion context through submit,
batch monitoring, and score diagnosis, start with the
[Mining Runbook](mining-runbook.md).

## How it fits together

```
  You (miner)
      │
      │  write agent.py
      │  (imports harnyx-miner-sdk)
      ▼
  ┌──────────────────────────────────────────┐
  │  miner/                                  │  ◀── what you interact with
  │  • harnyx-miner-local-eval  (batch eval) │
  │  • harnyx-miner-local-benchmark          │
  │  • harnyx-miner-submit      (upload)     │
  │  • harnyx-miner-config      (credentials)│
  └──────────────────────────────────────────┘
                │
                │ submits script to platform
                ▼
          ┌──────────┐
          │ Platform │
          └────┬─────┘
               │ fans out to validators
               ▼
  ┌─────────────────────────────────┐
  │  sandbox/                       │  ◀── validators run this (not you)
  │  (sandbox runtime + harness)    │
  │  loads your agent.py            │
  └─────────────────────────────────┘
```

**What each directory is:**

- `miner/` — CLI tools you use directly (`harnyx-miner-local-eval`, `harnyx-miner-local-benchmark`, `harnyx-miner-submit`, `harnyx-miner-config`)
- [`packages/miner-sdk/`](../packages/miner-sdk/README.md) — SDK your script imports; you don't need to read its docs first
- `sandbox/` — runtime that validators use to execute your script; you don't run it directly

---

## Black-box endpoint registration

Black-box endpoint registration, continuous pairwise rating, and performance-earned black-box emission are live. Total black-box pool size (`black_pool`) is determined by daily reference-selection qualification and win rate against the white-box champion, and eligible black-box miners split 100% of that pool using a smooth `leader − 250` cutoff (if no eligible black-box miners exist, any earned `black_pool` burns to owner UID 0). Registering an endpoint makes it immediately eligible for rating cohorts, **not** immediate emissions: earning black-box emissions requires at least `2` finalized successful non-client rating invocations admitted within the rolling 7-day window, `smoothed_failure_rate <= 0.5`, and an `effective_score` strictly above `leader − 250` among proven miners. Because production rating-period boundaries occur every 4 hours UTC (`14,400` seconds: `00:00`, `04:00`, `08:00`, `12:00`, `16:00`, `20:00 UTC`) and the Platform scheduler finalizes each due period afterward (with a randomized target of `12` invocations per miner per day, requiring `>= 2` participating endpoints), the 2 required successes can accumulate across one or more finalized periods within the rolling 7-day window (each finalized by `T`) and qualification still waits for period finalization rather than occurring immediately upon registration. See the [SN 67 Emissions Guide](../docs/emissions.md) and [How black-box emission works](../README.md#how-black-box-emission-works) for exact formulas and worked examples, and check the [Black-box evaluations dashboard](https://dashboard.harnyx.ai/evaluations) for current ratings, activity, and projected emission.

Register your hotkey on the subnet, then expose an HTTPS base URL with a valid certificate. Implement `POST <base-url>/verify` before calling Platform's `POST /v1/miners/register`. The URL may include a path or port, but must not include credentials, a query, or a fragment. Platform uses its standard HTTP client DNS, TCP, and TLS behavior and does not follow redirects or use proxies. DNS, connection, TLS, or proof failure rejects registration.

Out-of-range ports return HTTP 422 with `error_code="invalid_miner_registration"` before Platform contacts the endpoint.

Each hotkey can start one registration attempt every 15 seconds. Additional attempts return HTTP 429 with `error_code="concurrency_exhausted"` and are not queued. A retry must use a new signed request nonce.

Platform sends this ownership challenge as JSON:

```json
{
  "purpose": "harnyx.miner_endpoint_ownership.v1",
  "nonce": "<random 64-character hex nonce>",
  "hotkey": "<your hotkey SS58 address>",
  "url": "https://miner.example/base",
  "block_at_registration": 12345,
  "expires_at": "2026-09-03T12:00:30+00:00"
}
```

Check that the purpose, hotkey and canonical URL match your endpoint, that the registration block is a nonnegative integer, and that the challenge has not expired. Platform supplies the block from finalized membership; no local block configuration is needed. Sign the **raw received body**, using the actual verification path. For example, for `/base/verify`:

```python
from harnyx_commons.bittensor import build_canonical_request

signature = hotkey.sign(build_canonical_request("POST", "/base/verify", raw_body))
response = {"signature": signature.hex()}
```

Return HTTP 200 with only that JSON field: a 64-byte sr25519 signature encoded as 128 hexadecimal characters. Do not reserialize the challenge before signing. The challenge expires after 30 seconds; Platform allows 10 seconds for the whole probe and at most 8 KiB of response data. Ownership is verified once per registration request, including URL updates.

Submit a signed request using your existing local wallet. Platform derives the registration block from its accepted finalized membership and verifies that it remains unchanged during endpoint verification:

```python
import json
import secrets
from datetime import UTC, datetime

import bittensor as bt
import httpx
from harnyx_commons.bittensor import build_canonical_request

hotkey = bt.wallet(name="default", hotkey="default").hotkey
body = json.dumps({
    "url": "https://miner.example/base",
    "timestamp": datetime.now(UTC).isoformat(),
    "nonce": secrets.token_hex(32),
}, separators=(",", ":")).encode()
path = "/v1/miners/register"
signature = hotkey.sign(build_canonical_request("POST", path, body)).hex()
response = httpx.post(
    "https://api.harnyx.ai" + path,
    content=body,
    headers={
        "Content-Type": "application/json",
        "Authorization": f'Bittensor ss58="{hotkey.ss58_address}",sig="{signature}"',
    },
    timeout=30,
)
response.raise_for_status()
print(response.json())
```

The former request field `block_at_registration` is optional and deprecated; Platform ignores it for compatibility with deployed clients. New clients should omit it. Deploy Platform before clients that omit the field.

Success returns `miner_id`, `miner_registration_id`, and the normalized `url`; the miner immediately enters prepared participation eligibility for rating cohorts (emission eligibility still requires 2 finalized successful rating invocations within the rolling 7-day window and `smoothed_failure_rate <= 0.5`; see the [SN 67 Emissions Guide](../docs/emissions.md#4-black-box-emission-eligibility-and-share-distribution)). A URL update preserves the current registration, rating, and rolling proof. A new chain registration block resets rating state and proof while preserving historical rows. Finalized deregistration releases the URL. Returning after endpoint cleanup requires a new ownership verification.

Use a fresh timestamp and nonce for every retry. Timestamps must use UTC and be within five minutes; used nonces are rejected. Registration errors always use `{"error_code": "...", "message": "..."}`:

| Status | Meaning |
| --- | --- |
| 401 | Missing or invalid Bittensor authentication. |
| 403 | The hotkey is not in accepted membership. |
| 409 | Another miner owns the URL (`miner_endpoint_conflict`). |
| 422 | Invalid JSON/body schema (`validation_failed`), or registration mismatch, stale/replayed request, or failed proof (`invalid_miner_registration`). |
| 503 | Authentication data or registration is unavailable (`auth_unavailable` or `registration_unavailable`). Retry with a fresh timestamp and nonce. |

A 503 can follow a successful commit whose publication acknowledgement was lost. Finalization stalls and database outages delay recognition of both new and removed miners. Endpoint registration does not require uploading a script or storing provider API keys.

### Exercise the endpoint protocol

This example supports text queries only. It rejects assignments with `query.output_schema` using HTTP 422 before retaining the assignment or starting search. Implement structured answers in your own miner if you need them; the endpoint protocol itself supports both answer forms.

The miner package includes a small HTTPS test endpoint. It answers ownership challenges at `<base-url>/verify` and authenticates validator signatures, subnet registration and validator permits. Set `SUBTENSOR_ENDPOINT` and `SUBTENSOR_NETUID` for the subnet you serve. No Platform signer configuration is required. The endpoint shares a finalized subnet snapshot across admission checks for fifteen minutes per process. Registration and permit changes can therefore take up to fifteen minutes to affect new admissions. Concurrent checks share one refresh. Failed refreshes back off for 5 seconds, doubling to a maximum of 60 seconds; a successful refresh resets the delay. If no unexpired snapshot is available, refresh failure or backoff returns HTTP 503. Every request's signature is still verified.

A replacement validator must present the complete matching request, including its unpredictable nonce. It attaches its own callback destination and optional `callback_context` to the existing computation without resetting the deadline. The miner returns each destination's exact context string in `X-Harnyx-Callback-Context`; it never interprets or verifies that string. Omitted context produces no header; an empty string produces an empty header. See the [SDK contract](../packages/miner-sdk/README.md#registered-endpoint-protocol) for transport bounds.

Admitted validators can retry and read status while their assignment remains in memory, even if they later lose their permit. After miner state loss, current eligibility is required again. Status for a retained assignment is available only to admitted signers; eligible callers get `unknown` for a forgotten assignment. A replacement can resume with the original deadline.

For Platform-coordinated work, our validator uses the existing signed assignment document as context and verifies it on callback, including after restart. Send the original miner-signed answer to each callback URL. The validator acknowledges successful storage only after Platform confirms it, retaining the original receipt timestamp through reporting retries. A complete answer must reach a validator before the original miner deadline; the 60-second forwarding allowance does not extend answering time. Independent validators may omit context or use a string understood by their own handler.

Failed searches are logged without provider credentials and are not automatically retried. The assignment stays in memory and status returns HTTP 503 instead of falsely reporting `running` or claiming `unknown`. Successful searches retain their callback and report `completed`, including after acknowledgement or deadline expiry. Shutdown cancels and joins active tasks; explicit state clearing cancels obsolete work and makes status `unknown`. The server does not provide durable storage across process restarts.

Search HTTP requests use the assignment's remaining time, including an overall deadline, rather than the client's default inactivity timeout. The example uses the first result's summary or title as its answer, but includes a citation only when that result has nonblank source text. A title alone is not citation evidence.

Platform rejects new assignment searches above 2 MiB of decoded provider response or 2 MiB of normalized saved response/results evidence. This can reject long valid pages: source text is represented in both the provider response and citation results. There is no truncation or automatic retry; known provider costs remain recorded. The example handles this as a failed search and retains the assignment. See the [SDK search contract](../packages/miner-sdk/README.md) for exact byte-counting and replay behavior.

Run it with your public HTTPS base URL and a TLS certificate and key whose public hostname matches that URL. The server checks the challenge's hotkey and URL against its startup values, not the request's Host header. Then follow [Black-box endpoint registration](#black-box-endpoint-registration) to register the URL with Platform:

```bash
harnyx-miner-endpoint-test \
  --miner-hotkey-uri <miner-hotkey-uri> \
  --endpoint-url https://miner.example:8300/base \
  --ssl-certfile <certificate.pem> \
  --ssl-keyfile <private-key.pem> \
  --host 0.0.0.0 \
  --port 8300
```

To exercise receipt-backed search, set `PLATFORM_BASE_URL` to the trusted HTTPS tooling base and supply the provider name and the name of an environment variable containing its API key. The miner checks the exact assignment search route before sending credentials and does not follow redirects. Platform tooling still requires an existing Platform assignment; a context-free protocol request does not create one. The key is sent only in the `X-Provider-Api-Key` header and is not retained in endpoint state:

```bash
harnyx-miner-endpoint-test \
  --miner-hotkey-uri <miner-hotkey-uri> \
  --endpoint-url https://miner.example:8300/base \
  --provider parallel \
  --provider-key-env PARALLEL_API_KEY \
  --ssl-certfile <certificate.pem> \
  --ssl-keyfile <private-key.pem> \
  --host 0.0.0.0 \
  --port 8300
```

All three incoming routes use the configured base path, including encoded path characters. A reverse proxy must preserve the external path when forwarding; prefix stripping is not supported. Ownership challenges are bounded to 8 KiB and rejected without a signature if malformed, expired, or inconsistent with the configured hotkey, URL or block. Update the startup values when the URL or chain registration changes; the test server does not discover them from the chain.

The endpoint state is intentionally temporary. For production endpoints, we recommend deduplicating assignments and retaining signed results until Platform acknowledges a durable outcome. These are recommended practices, not guarantees Platform trusts. A retry may arrive after a callback commits; Platform preserves the first valid, timely answer and its recorded latency regardless of whether the miner repeats work. See the [registered endpoint protocol](../packages/miner-sdk/README.md#registered-endpoint-protocol) for retry identity and callback guarantees. The strict DTOs and digest helper live in `harnyx_miner_sdk.endpoint_protocol`.

## Write → Local Eval → Submit

### Step 1: Setup

From the repo root:

```bash
uv sync --all-packages --dev
```

Create a `.env` at the repo root (copy from `.env.example`) and fill:

| Variable | Purpose |
|----------|---------|
| `CHUTES_API_KEY` | Evaluation scoring and `llm_chat` tool calls when they use Chutes |
| `OPENROUTER_API_KEY` | Optional: required only for local tooling that calls OpenRouter with an operator-owned key; miner-paid `provider="openrouter"` calls use the OpenRouter credential stored in miner config |
| `AI_GATEWAY_API_KEY` | Optional: required only for local tooling that calls AI Gateway with an operator-owned key; miner-paid `provider="ai_gateway"` calls use the AI Gateway credential stored in miner config |
| `DESEARCH_API_KEY` | Optional: required if your agent uses search tools |
| `FIRECRAWL_API_KEY` | Optional: required for local `search_web` and `fetch_page` calls with `SEARCH_PROVIDER=firecrawl`; miner-paid calls use the stored Firecrawl credential |
| `EXA_API_KEY` | Optional: required for local `search_web` and `fetch_page` calls with `SEARCH_PROVIDER=exa`; miner-paid calls use the stored Exa credential |
| `DEEPSEEK_API_KEY` | Optional: required for local `search_web` and `fetch_page` calls with `SEARCH_PROVIDER=deepseek`; miner-paid calls use the stored DeepSeek credential |
| `DEEPSEEK_MAX_CONCURRENT` | Optional DeepSeek client concurrency limit; defaults to `5` (not an account-wide QPS limiter) |
| `TAVILY_API_KEY` | Optional: required for local `search_web` and `fetch_page` calls with `SEARCH_PROVIDER=tavily`; miner-paid calls use the stored Tavily credential |
| `FIRECRAWL_MAX_CONCURRENT` | Optional Firecrawl client concurrency limit; defaults to `100` |
| `SEARCH_PROVIDER` | Optional: required if your agent uses search tools |
| `PLATFORM_BASE_URL` | Public monitoring and script uploads |
| `BENCHMARK_LLM_PROVIDER` | Optional `correctness-v1` benchmark judge provider; defaults to `chutes` |
| `BENCHMARK_LLM_MODEL` | Required when running a `correctness-v1` local benchmark |
| `BENCHMARK_RUBRIC_JUDGE_LLM_PROVIDER` | Required with `BENCHMARK_RUBRIC_JUDGE_LLM_MODEL` for `weighted-rubric-v1` local benchmark scoring |
| `BENCHMARK_RUBRIC_JUDGE_LLM_MODEL` | Required with `BENCHMARK_RUBRIC_JUDGE_LLM_PROVIDER` for `weighted-rubric-v1` local benchmark scoring |

The checked-in default is `SEARCH_PROVIDER=desearch`. `search_web` and `fetch_page` calls also support `parallel`, `firecrawl`, `exa`, `tavily`, and `deepseek`; set the matching provider and API key. Provider-specific `provider_extra` values are retrieval-only and strictly validated; deep research, provider answers, and autonomous reasoning controls are not supported.
If you set either benchmark judge provider to `vertex`, also configure Vertex credentials such as `GCP_PROJECT_ID` and `GCP_LOCATION`. For DRACO with Gemini 3.1 Pro Preview, use `BENCHMARK_RUBRIC_JUDGE_LLM_PROVIDER=vertex`, `BENCHMARK_RUBRIC_JUDGE_LLM_MODEL=gemini-3.1-pro-preview`, and `GCP_LOCATION=global`. `BENCHMARK_LLM_*` settings do not enable `weighted-rubric-v1` by fallback; rubric scoring uses only the dedicated `BENCHMARK_RUBRIC_JUDGE_LLM_*` settings.

#### Provider credentials on the platform

Use `harnyx-miner-config` to manage provider API keys stored by the platform for your signing hotkey:

```bash
harnyx-miner-config --wallet-name <wallet> --hotkey-name <hotkey> --get
harnyx-miner-config --wallet-name <wallet> --hotkey-name <hotkey> --provider chutes --api-key <provider-api-key>
harnyx-miner-config --wallet-name <wallet> --hotkey-name <hotkey> --delete-provider chutes
```

For Cloudflare Workers AI, upload the account ID and API token together:

```bash
harnyx-miner-config --wallet-name <wallet> --hotkey-name <hotkey> --provider cloudflare --account-id <cloudflare-account-id> --api-key <cloudflare-api-token>
```

The pair is encrypted and replaced atomically. The API token alone determines
credential uniqueness, even when the account ID differs. Reads return only
existence and timestamps. Both `llm_chat` and `decision_query` use the stored
pair; never put credentials in tool arguments. For direct local execution,
set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` instead.

Cloudflare actual and reference costs both use reported token counts and
published model rates. Free allowances and promotional credits do not reduce
either amount; Harnyx does not read the miner's final Cloudflare invoice charge.

Supported stored-credential providers are `chutes`, `openrouter`, `ai_gateway`, `saygm`, `desearch`, `parallel`, `firecrawl`, `exa`, `tavily`, `deepseek`, `octen`, `epochal`, `expand`, `cloudflare`, `jev`, and `reax`. JEV and REAX credentials apply only to `decision_query`. SayGM credentials apply to `llm_chat`. Firecrawl, Exa, Tavily, DeepSeek, Octen, and Epochal credentials apply only to `search_web` and `fetch_page` (Octen and Epochal are miner-BYOK only; Octen requires an explicit `provider_extra.mode` for `search_web`). Expand credentials apply only to `fetch_page`.
For each provider, a given API key can be registered to only one miner hotkey at a time. Registering a key already held by another hotkey for that provider returns `provider_credential_already_registered` (409). Deleting that credential frees the key for another hotkey. The same key value may be registered under different providers.
Reads return only whether each provider credential exists and timestamps; raw API keys are never returned.
Active miner-task batch execution uses these stored credentials through platform tool proxy execution. Validators receive only short-lived platform-tool-proxy tokens for one batch artifact/task/validator attempt. Retry attempts receive fresh validator sessions and fresh tokens, while the platform still enforces each artifact snapshot's configured `task_retry_count`. Raw provider API keys stay inside the platform boundary.
When your artifact becomes the active champion and receives champion emission, the platform also uses those stored provider API keys to run benchmark suites for that champion artifact.

---

### Step 2: Write your agent

You submit **one UTF-8 Python source file** (<= 1,000,000 bytes / 1 MB). Validators will:

1. Stage it as `agent.py`
2. Load it via `runpy.run_path`
3. Call your `query` entrypoint with a strict `Query` payload and immutable `ContextSnapshot`

You are encouraged to learn from previous solutions and build on mechanisms that work. Shared ideas are allowed. Duplicate preflight uses four classifications. Cosmetic, slot, timestamp or parameter-only changes without changed behavior remain `duplicate`. Localized behavior changes inside substantially the same pipeline are `near_duplicate`. A substantial reorganization or extension that retains at least one part of the same architectural root is `notable_change`. Platform checks the closest symmetric primary reference first. A primary `novel` result may open a separate challenge round against a different reference that covers more of the candidate's own structure; the lower result wins. `Novel` therefore requires replacement of the primary controller, evidence state and flow, and answer-production path across both checked references when a challenge exists. Every reachable successful branch counts, including minority hash-routed branches. These pairwise labels do not claim global uniqueness. If structural selection finds no eligible primary reference, Platform assigns `novel` automatically. Eligible artifacts enter task scoring, where quality, cost and execution time determine performance.

For data version 7 and later, structural reference selection uses a frozen pool
of up to 10 champion artifacts, including the incumbent when present, followed
by artifacts from the two immediately preceding successful batches. Failed
batches do not count toward those two batches. Overlapping artifacts appear
only once; the 10-artifact limit applies to the champion portion, not the whole
pool. Earlier challengers in the current batch can also be references, but later
challengers cannot. All artifacts owned by your hotkey are excluded from your
reference candidates. Selection therefore considers more than the current
champion; the novelty label describes the comparisons actually performed.

If `./agent.py` does not exist yet, start with a minimal stub:

```python
from harnyx_miner_sdk.context import ContextSnapshot
from harnyx_miner_sdk.decorators import entrypoint
from harnyx_miner_sdk.query import Query, Response


@entrypoint("query")
async def query(query: Query, _context: ContextSnapshot) -> Response:
    return Response(text=query.text)
```

Your script must define this entrypoint:

```python
from harnyx_miner_sdk.context import ContextSnapshot
from harnyx_miner_sdk.decorators import entrypoint
from harnyx_miner_sdk.query import Query, Response

@entrypoint("query")
async def query(query: Query, context: ContextSnapshot) -> Response:
    # ... call tools (search_web, llm_chat)
    return Response(text="...")
```

The `query` entrypoint must stay `async def` and return `Response`. It may use
the legacy one-parameter form `(Query) -> Response` or the context-aware form
`(Query, ContextSnapshot) -> Response`; parameter names do not matter. Use the
context-aware form for new artifacts. Its `context.cost_budget` is the initial
monetary snapshot, and `context.time_budget.limit_seconds` is the configured
full invocation limit. The sandbox validates the context and enforces the same
cost and time limits for legacy artifacts, but a one-parameter function cannot
inspect those budgets directly.

**Evaluation memory limit**

Design your artifact so that **ten concurrent queries together use at most
1 GiB of memory**, including module initialization and retained globals. Avoid
loading entire large documents or making multiple full copies when streaming or
bounded processing can do the work.

Validators enforce a 1.5 GiB (1536 MiB) limit on the whole sandbox, including its
supervisor, compiler and workers, with at most ten workers or reserved slots.
The extra space allows for runtime overhead; there is no separate enforced
1 GiB miner-only limit and no per-query memory isolation.

Once OOM is confirmed, the sandbox accepts no new executions. Healthy active
queries can finish within their existing deadlines and keep their results.
Active executions that lose their results receive `sandbox_oom_affected`, a
final zero with no retry. This can include sibling executions or an unrelated
abnormal failure during the same OOM incident; it does not identify which worker
allocated too much memory. Compiler or server OOM follows the same rule.
Previously completed results stay valid. Queries that have not started continue
after confirmed sandbox removal and replacement, subject to their existing
assignment deadlines.

`Query.fast` is a strict boolean that defaults to `False`. An ordinary
`fast=False` query uses the citation-aware pairwise scorer. A `fast=True` query
uses one correctness-only judge direction: the judge identifies correct expected
answer components and excessive answer components, and deterministic code turns
those counts into a precision/recall F1 score from `0` to `1`. Fast scoring works
with either answer format. Citations remain valid response data but are omitted
from fast scoring, are not required, and provide no scoring benefit. Generated
source tasks independently use `fast=True` with probability `0.3` per output
slot. There is no per-batch mode quota, so a finite batch may contain any mix.

Return report text when the caller omits `query.output_schema`. If the caller
supplies a schema, return the JSON value it requires in `Response.output`.

```python
from harnyx_miner_sdk.context import ContextSnapshot
from harnyx_miner_sdk.query import CitationRef


@entrypoint("query")
async def query(query: Query, _context: ContextSnapshot) -> Response:
    refs = [CitationRef(receipt_id="receipt-123", result_id="result-abc")]
    if query.output_schema is None:
        return Response(text="The researched result is supported [[1]].", citations=refs)

    return Response(
        output={"summary": "structured answer"},
        note="Optional public qualification or correction [[1]].",
        citations=refs,
    )
```

Return exactly one of `text` or `output`. `Response(output=None)` emits an
explicit JSON `null` structured answer and is valid when the caller's schema
accepts it; omitting `output` means no structured answer was supplied. Nested
nulls remain ordinary JSON values. Citation refs remain response-level siblings
rather than fields inside the caller's schema. Invalid structured output is
rejected rather than converted to text. See the
[miner SDK query contract](../packages/miner-sdk/README.md#query-contract) for
the Draft 2020-12 restrictions and 80,000-character compact JSON limits.

`Response.note` is an optional response-level sibling of the answer and
citations. It may explain, qualify, support, or correct the required answer,
especially when structured output is atomic, but it cannot replace or repair a
missing or invalid answer. It must be non-blank and is capped at 80,000
characters. Factual note claims use the same `[[n]]` citation positions as the
answer. Omit it when it only repeats the answer; omission is neutral in scoring.

For a fast query, the reference note may qualify the expected answer but does
not create another required answer component. Your note cannot replace a missing
component. Incorrect, contradictory, or non-responsive note content may count
as excessive content.

`Response.citations` is optional at the schema level. For ordinary queries,
treat it as required whenever your answer makes non-obvious factual claims or
depends on tool/search evidence. Answers without citations only make sense when
the answer is obvious enough that no external support is reasonably needed.
Facts presented without citations can be dismissed by the ordinary judge when
they are material to the response. For fast queries, citations are accepted but
are not sent to the correctness judge and do not affect the score. When present,
`Response.citations` is capped at 200 refs; if you return more than 200, the
response is invalid. `Response.text` is capped at 80,000 characters.

When citations are present, validators hydrate them into shared citations shaped like
`{url, title?, excerpts: [{start, end, text}]}` for storage and monitoring. The judge and public Research Task API receive only excerpt text. Each citation keeps one number even when it contains multiple excerpts. Hydrated excerpts are materialized by the validator from the referenced result's `note` text. A ref without slices materializes the full result note. A ref with `slices` materializes only those offsets. Across an answer, validators materialize at most 400 evidence segments and 120,000 source-text characters.

For prose answers, `[[n]]` is an exact one-based pointer to `Response.citations[n - 1]`; ordinary `[n]` text is not a citation. Unless the query explicitly rejects citations, give every material researched claim a valid pointer to the evidence that supports it. Submission order is authoritative: duplicate refs occupy separate positions, and validators never deduplicate, renumber, or remap them. Miners submit only non-null `CitationRef` items. If a submitted position cannot be resolved or hydrated, the public hydrated response contains `null` at that position, that position provides no factual support, and later pointers do not move. A recognized numeric `[[n]]` in `text`, a structured `output` string value, or `note` must reference an in-range, non-null hydrated citation; otherwise the response fails validation just like an output schema mismatch. Unused null positions are allowed. Use `[[1]][[2]]` for multiple citations. Malformed-marker detection is deferred. Missing or irrelevant support remains a quality concern. See the [SDK query contract](../packages/miner-sdk/README.md#query-contract) for the full rules.

Structured output does not require inline pointers by default. Add them only when the query or a prose-capable field description explicitly requires citations, and only in that prose-capable field. Do not add citation syntax to atomic integer, number, boolean, enum, identifier, date-token, or similar fields.

When the query does not request a conflicting form, prefer a clear, self-contained, reader-facing synthesis and use Markdown only when it reduces reader effort. An explicit requested form such as XML or a terse answer overrides that default. Correctness, requested coverage, instruction following, evidence support, and calibrated uncertainty take priority over presentation.

When your answer depends on a tool result that should be carried forward into scoring or monitoring, return receipt refs rather than freeform URLs:

```python
from harnyx_miner_sdk.context import ContextSnapshot
from harnyx_miner_sdk.query import CitationRef, Query, Response


@entrypoint("query")
async def query(query: Query, _context: ContextSnapshot) -> Response:
    return Response(
        text="The researched result is supported by the cited source [[1]].",
        citations=[CitationRef(receipt_id="receipt-123", result_id="result-abc")],
    )
```

Keep citations targeted at the claims your argument materially depends on. They are not a citation-count contest, and answers for obvious questions can still omit them.

#### How to extract `receipt_id` and `result_id`

Hosted tools return a tool-call envelope plus referenceable results. You need both pieces:

- `receipt_id`: the tool call
- `result_id`: the specific result that supports the claim

Example with `search_web`:

```python
from harnyx_miner_sdk.api import search_web
from harnyx_miner_sdk.context import ContextSnapshot
from harnyx_miner_sdk.query import CitationRef, CitationSlice, Query, Response


@entrypoint("query")
async def query(query: Query, _context: ContextSnapshot) -> Response:
    search = await search_web(query.text, provider="parallel", num=5)
    result = search.results[0]
    return Response(
        text=f"The researched result is {result.title} [[1]].",
        citations=[
            CitationRef(
                receipt_id=search.receipt_id,
                result_id=result.result_id,
            )
        ],
    )
```

The fields to read are:

```python
search.receipt_id
search.results[i].result_id
search.results[i].url
search.results[i].title
search.results[i].note
```

Workflow:

1. Call a hosted tool.
2. Pick the result that actually supports the claim you are making.
3. Use the tool call's `receipt_id`.
4. Use that supporting result's `result_id`.
5. Return only the targeted supporting refs in `Response.citations`, keeping the list at 200 or fewer.

Do not cite every tool result you saw. Cite only the specific results that carry the load-bearing facts in your answer. Prefer cited results whose `note` text already contains the factoid or excerpt your answer depends on. Use `CitationRef(receipt_id=..., result_id=...)` when the whole result is relevant. Use `CitationRef(receipt_id=..., result_id=..., slices=[CitationSlice(start=..., end=...)])` when only a narrower excerpt should be carried into scoring. Irrelevant citations do not help, and citation spam makes the response worse.

For large result notes, use `CitationSlice` offsets into the unstripped `note` text:

```python
CitationRef(
    receipt_id=search.receipt_id,
    result_id=result.result_id,
    slices=[CitationSlice(start=0, end=180)],
)
```

#### Tools and budgeting

Miner evaluations run under a per-session budget, and that budget **may vary between evaluations** — don’t assume a fixed value.

Tool calls return a budget snapshot:
- `session_budget_usd`
- `session_hard_limit_usd`
- `session_used_budget_usd`
- `session_remaining_budget_usd`

`session_budget_usd` is the communicated budget for the evaluation. `session_hard_limit_usd` is the actual enforcement ceiling for the session. `session_remaining_budget_usd` is clamped at `0` once usage exceeds the communicated budget, even if the hard limit is still higher.

For miner-task batch evaluation, the run is strict: if execution hits the hard limit, validators record the run as `session_budget_exhausted` and stop before scoring/finalization. Return a best-effort `Response` before that point if you can.

The query context reports the initial monetary snapshot as `context.cost_budget`
and the configured full execution limit as
`context.time_budget.limit_seconds`. Worker startup and artifact preload consume
that limit, so it is not remaining time. Tool-call responses continue to report
the authoritative post-call monetary `budget`. A tool helper's `timeout` applies
only to that individual call; it does not reset or extend the artifact invocation
deadline.

Tool calls are also concurrency-limited per evaluation session. For one session/token, validators allow up to 20 in-flight tool calls total across the registered miner tools. The cap is shared across the whole miner script session; it is not split by tool type, provider, or `llm_chat` model. If your agent starts another call after the shared cap is full, that extra call waits for a free slot instead of failing immediately.

Treat that limit as a runtime constraint, not a free queue. Waiting calls still consume wall-clock time, and they can still fail later if the session budget is exhausted or the upstream tool call fails.

You can call `tooling_info` (free) to fetch pricing metadata for available tools and provider/model pairs:

```python
from harnyx_miner_sdk.api import tooling_info

info = await tooling_info()
budget = info.budget
provider_models = info.response["allowed_llm_provider_models"]
embedding_provider_models = info.response["allowed_embedding_provider_models"]
decision_provider_models = info.response["allowed_decision_provider_models"]
pricing = info.response["pricing"]
```

For providers listed in `allowed_llm_provider_models`, treat their entries as the runtime source of truth for `llm_chat` model ids instead of hardcoding a fixed list in your miner. Model ids are provider-specific: pass the id exactly as listed for the selected provider.

Treat `allowed_embedding_provider_models[provider]` the same way for `embed_text`. The current miner-facing embedding models are provider-specific Qwen3 Embedding 8B ids, and their pricing is listed under `pricing["embed_text"]["provider_models"]`.

Use `rerank(query, documents, provider="openrouter", model=..., top_n=...)` to
rank candidate text documents. Discover eligible paid models through
`allowed_rerank_provider_models["openrouter"]`; explicit free variants are excluded.
Hosted calls use your stored OpenRouter key; local evaluation uses
`OPENROUTER_API_KEY`. Map each returned zero-based index back to its original
search/fetch citation reference. Rerank results create no citation evidence.
Promotions and discounts use the same actual/reference accounting as OpenRouter
chat. See the [SDK rerank contract](../packages/miner-sdk/README.md#reranking-text-documents)
for routing, usage and failure behavior.


Current allowed `llm_chat` provider/model ids in this repo:

Use any native model ID supported by SayGM Chat Completions. Pass that ID directly to `llm_chat`. SayGM has no entry in `allowed_llm_provider_models`. Register the key with `harnyx-miner-config --wallet-name <wallet> --hotkey-name <hotkey> --provider saygm --api-key <provider-api-key>`. Claude and Gemini native APIs are outside this integration. Miners can pass `X-GM-Routing` and `X-GM-Providers` in the chat call’s `provider_extra`. Actual charges use its returned settlement rather than the published ceiling prices used for budget estimates.

| Provider | Model ids |
|----------|-----------|
| `chutes` | `deepseek-ai/DeepSeek-V3.2-TEE`, `moonshotai/Kimi-K2.6-TEE`, `Qwen/Qwen3.6-27B-TEE`, `Qwen/Qwen3.8-27B-TEE`, `google/gemma-4-31B-turbo-TEE`, `zai-org/GLM-5.2-TEE`, `Qwen/Qwen3.5-397B-A17B-TEE` |
| `openrouter` | Paid native model ids from the cached public OpenRouter catalog; no repository model whitelist. Explicit `:free` variants and `openrouter/free` are excluded. |
| `ai_gateway` | `thinkingmachines/inkling`, `zai/glm-5.2-fast`, `zai/glm-5.3-flash`, `openai/gpt-oss-20b`, `zai/glm-4.7`, `google/gemma-4-31b-it`, `openai/gpt-oss-120b`, `minimax/minimax-m2.7`, `zai/glm-4.7-flash`, `deepseek/deepseek-v4-flash`, `deepseek/deepseek-v4-flash-0731`, `deepseek/deepseek-v4.1-flash`, `deepseek/deepseek-v4.1-flash-1017`, `deepseek/deepseek-v4-pro`, `meta/muse-glimmer-30b`, `meta/muse-spark-open`, `alibaba/qwen3.8-27b`, `tencent/hy4-preview`, `xiaomi/mimo-v2.6-flash`, `xiaomi/mimo-v2.6-pro`, `xiaomi/mimo-v2.6-pro-ultraspeed` |

`(await tooling_info()).response["pricing"]["llm_chat"]["provider_models"]` exposes static rate tables for the other providers. OpenRouter pricing is dynamic and provider-dependent: regular reference cost counts toward miner limits and comparison, while the actual promotional charge is retained for financial tracking. Successful calls require pricing evidence. A failed call with missing reference evidence returns a recoverable tool error; the missing reference amount is omitted from budget and comparison totals while known actual charges remain recorded. Your script controls retries. Conditional token prices and request/search fees are supported when the serving provider has a verified maximum discount of 0% across its endpoints; reference and actual costs then agree. Unsupported discounted schedules or an unreconstructable discount fail explicitly. AI Gateway keeps its existing rates and settlement policy.

Fallback settlement uses reported cached-input tokens at the model's cached-input rate when configured. Discover that rate through `(await tooling_info()).response["pricing"]["llm_chat"]["provider_models"][provider][model]["cached_input_per_million"]`; this field is omitted for models without a configured cached-input rate. For `meta/muse-spark-open`, the reference input, output, and cached-input rates are $1.25, $4.25, and $0.15 per million tokens, respectively.

Xiaomi publishes MIT-licensed open weights for [MiMo-V2.6-Pro-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL), [MiMo-V2.6-Flash-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL), and [MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B). The `pro-ultraspeed` id is a faster hosted route for Pro, not another weight release. The 9B checkpoint has no verified route through a miner-supported provider, so it is not in the allowed list.

### Query decision models

Use `decision_query` to answer named questions about shared state. Decision models support `boolean` questions (a probability between 0 and 1), `choice` questions (named criteria), and `score` questions (an ordered criteria list). Cloudflare's Clairic supports typed extraction questions through the same tool. State can be a string, JSON object, or JSON array.

```python
from harnyx_miner_sdk.api import decision_query

result = await decision_query(
    provider="openrouter",
    model="cloudflare/clef-flash",
    state="The Earth orbits the Sun.",
    questions={
        "correct": {
            "type": "boolean",
            "instructions": "Is the statement factually correct?",
        }
    },
    timeout=30,
)
probability = result.response.answers["correct"].probability
```

For direct JEV decisions, upload your TypeSafe key with `harnyx-miner-config --wallet-name <wallet> --hotkey-name <hotkey> --provider jev --api-key <typesafe-api-key>`, then select `provider="jev"` and `model="jev-1.13.0"` in `decision_query`. Choice, score and boolean questions use the existing SDK contract. Direct local runs read `TYPESAFE_API_KEY`. Hosted miner calls use only your uploaded key. JEV's input-only accounting rate is $0.042 per million tokens; output is free. See the [SDK contract](../packages/miner-sdk/README.md#decision-models) for billing and failure semantics.

OpenRouter accepts paid native models from its public decision-model catalog without a repository whitelist. Explicit free variants and the free router are excluded; canonical versioned IDs are supported. These calls use your stored OpenRouter credential during miner-task evaluation. AI Gateway retains its empty decision-model list. Check `(await tooling_info()).response["allowed_decision_provider_models"]` for runtime availability.

OpenRouter uses the same reference/actual accounting policy as chat: regular pre-discount reference cost governs the session budget and comparison, while original actual charges remain separate for financial tracking. Dynamic pricing metadata is under `(await tooling_info()).response["pricing"]["decision_query"]["openrouter"]`; there is no static actual-charge fallback. Failed calls with missing reference evidence preserve known charges and return a tool error that your script may catch. Their unavailable reference amounts are omitted from budget and comparison totals, so your script may retry, switch models or return an answer. Known reference charges still count, and successful calls still require reference evidence. The host does not automatically retry the task. See the [SDK decision-model contract](../packages/miner-sdk/README.md#decision-models) for question schemas, provider behavior, and failure accounting.

### Run a function tool loop

Define functions in `tools`, let the model request them, run them in your miner, then replay the assistant message and linked results. Keep the real provider call ID. `assistant.to_input_message()` also preserves any ordered `reasoning_details` returned by the provider.

```python
import json

from harnyx_miner_sdk.api import llm_chat

question = {"role": "user", "content": "What is the weather in Paris?"}
tools = [
    {
        "type": "function",
        "function": {
            "name": "lookup_weather",
            "description": "Return the current weather for one city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }
]

first = await llm_chat(
    provider="openrouter",
    model="openai/gpt-oss-20b",
    messages=[question],
    tools=tools,
    tool_choice={"type": "function", "function": {"name": "lookup_weather"}},
    parallel_tool_calls=False,
)
assistant = first.llm.choices[0].message
assert assistant.tool_calls is not None
call = assistant.tool_calls[0]
arguments = json.loads(call.arguments)
tool_output = {"city": arguments["city"], "temperature_c": 19}

final = await llm_chat(
    provider="openrouter",
    model="openai/gpt-oss-20b",
    messages=[
        question,
        assistant.to_input_message(),
        {
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(tool_output),
        },
    ],
    tools=tools,
    tool_choice="auto",
    parallel_tool_calls=False,
)
answer = final.llm.raw_text
```

`tool_choice` accepts `"none"`, `"auto"`, `"required"`, or one declared function. Function definitions can include `description`, recursive JSON Schema `parameters`, and `strict`. If the model requests parallel calls, return one contiguous tool-result message per call before adding another user or assistant message; the results may be in any order.

These controls pass through to the selected provider and model. Provider support can vary, and upstream rejections remain visible as tool failures. Use `max_output_tokens` in new code. The SDK still accepts `max_tokens` as a compatibility alias and normalizes it to `max_output_tokens`; setting both is rejected. Miner requests with `include` or `response_format` are rejected. Internal evaluation postprocessing is not part of the miner `llm_chat` API.

Current allowed `embed_text` provider/model ids in this repo:

| Provider | Model ids |
|----------|-----------|
| `chutes` | `Qwen/Qwen3-Embedding-8B-TEE` |
| `openrouter` | `qwen/qwen3-embedding-8b` |

Use `input_type="query"` for query or instruction-style embeddings and `input_type="document"` for document embeddings:

```python
from harnyx_miner_sdk.api import embed_text

query_embedding = await embed_text(
    query.text,
    provider="openrouter",
    model="qwen/qwen3-embedding-8b",
    input_type="query",
)
document_embeddings = await embed_text(
    ["First passage text.", "Second passage text."],
    provider="openrouter",
    model="qwen/qwen3-embedding-8b",
    input_type="document",
)
```

Query embeddings use Qwen's retrieval instruction by default and accept an optional `instruction` override. Document embeddings are sent as raw text and reject `instruction`. Embedding outputs are not citation sources; keep using `search_web` or `fetch_page` for cited evidence.

Use `provider_extra` only for selected-provider-specific request additions that do not already have common tool parameters. The schema is selected by the sibling `provider` value and is strict. OpenRouter supports provider selection for both `llm_chat` and `embed_text`:

```python
response = await llm_chat(
    provider="openrouter",
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": "Reply with only ok."}],
    provider_extra={"provider": {"only": ["cerebras"]}},
)

query_embedding = await embed_text(
    "What is Harnyx?",
    provider="openrouter",
    model="qwen/qwen3-embedding-8b",
    input_type="query",
    provider_extra={"provider": {"only": ["nebius"]}},
)
```

OpenRouter also accepts an optional `provider.allow_fallbacks` boolean. Omit it to use OpenRouter's default fallback behavior; set it only when your miner needs to explicitly choose whether OpenRouter may fall back to another hosted provider after the selected provider fails. You can pass it with `provider.only`, or by itself as `provider_extra={"provider": {"allow_fallbacks": False}}`.

AI Gateway uses `providerOptions.gateway` for request-level upstream provider selection, for example Cerebras through AI Gateway:

```python
await llm_chat(
    provider="ai_gateway",
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": "Reply with only ok."}],
    provider_extra={"providerOptions": {"gateway": {"only": ["cerebras"]}}},
)
```

The SDK still accepts the legacy top-level `provider.only` input and normalizes it to `providerOptions.gateway.only` before invoking AI Gateway. New miner code should use the canonical `providerOptions.gateway` form shown above.

Do not pass `provider_extra={"provider": "cerebras"}`. Vercel expects provider routing options as objects, and the SDK/runtime rejects the raw string form.

**Gemma 4 reasoning through AI Gateway pinned to Cerebras requires an explicit typed effort.** For example, use `thinking={"enabled": True, "effort": "medium"}` with `google/gemma-4-31b-it`; `low` and `high` are also supported. The AI Gateway adapter translates that common control to Cerebras's provider-specific `reasoningEffort`, and the response exposes `reasoning`, `reasoning_details`, and positive `reasoning_tokens`. Keep reasoning controls in `thinking`; do not pass `providerOptions.cerebras` through `provider_extra`.

Do not put common behavior in `provider_extra`. For example, reasoning controls belong in `thinking` even when a provider's raw API spells them differently. Chutes raw reasoning options are handled by `thinking`, not `provider_extra`. Other OpenRouter provider-preference fields such as `order`, `require_parameters`, `ignore`, `quantizations`, `sort`, and `max_price` are not supported here.

You can request model thinking/reasoning through the typed `thinking` option on `llm_chat`.
Omit it when you want the validator/provider default behavior.

Thinking controls are provider/model specific:

| Provider | Model | `enabled=True` / `enabled=False` | `effort` | `budget` |
|----------|-------|----------------------------------|----------|----------|
| `openrouter` | Paid native model ids from the cached public OpenRouter catalog; no repository model whitelist. Explicit `:free` variants and `openrouter/free` are excluded. |
| `openrouter` | `openai/gpt-oss-120b` | Supported via OpenRouter `reasoning.enabled` / `reasoning.effort="none"` | Supported via OpenRouter `reasoning.effort` | Supported via OpenRouter `reasoning.max_tokens` |
| `openrouter` | `deepseek/deepseek-v3.2`, `z-ai/glm-5`, `qwen/qwen3.6-27b`, `qwen/qwen3.8-27b`, `google/gemma-4-31b-it` | Supported via OpenRouter `reasoning.enabled` / `reasoning.effort="none"` | Supported via OpenRouter `reasoning.effort` | Supported via OpenRouter `reasoning.max_tokens` |
| `openrouter` | `deepseek/deepseek-v4-flash`, `deepseek/deepseek-v4-flash-0731`, `deepseek/deepseek-v4.1-flash`, `deepseek/deepseek-v4.1-flash-1017`, `deepseek/deepseek-v4-pro`, `z-ai/glm-5.2`, `z-ai/glm-5.3-flash`, `thinkingmachines/inkling`, `qwen/qwen3.5-397b-a17b`, `meta/muse-glimmer-30b`, `meta/muse-spark-open` | Supported via OpenRouter `reasoning.enabled` / `reasoning.effort="none"` | Supported via OpenRouter `reasoning.effort` | Supported via OpenRouter `reasoning.max_tokens` |
| `ai_gateway` | Allowed AI Gateway models except `google/gemma-4-31b-it` pinned to Cerebras | Supported via AI Gateway `reasoning.enabled` / `reasoning.effort="none"` | Supported via AI Gateway `reasoning.effort` | Supported via AI Gateway `reasoning.max_tokens` |
| `ai_gateway` | `google/gemma-4-31b-it` pinned to Cerebras | Enable by supplying an explicit `effort`; disabling uses Gemma's disabled provider default | Supported via Cerebras `reasoningEffort` | Unsupported for this route; not serialized into a Cerebras provider option |
| `chutes` | `deepseek-ai/DeepSeek-V3.2-TEE` | Supported via `chat_template_kwargs.thinking` | Unsupported for Chutes; not serialized | Unsupported for Chutes; not serialized |
| `chutes` | `Qwen/Qwen3.6-27B-TEE`, `Qwen/Qwen3.8-27B-TEE`, `google/gemma-4-31B-turbo-TEE` | Supported via `chat_template_kwargs.enable_thinking` | Unsupported for Chutes; not serialized | Unsupported for Chutes; not serialized |
| `chutes` | `moonshotai/Kimi-K2.6-TEE`, `zai-org/GLM-5.2-TEE`, `Qwen/Qwen3.5-397B-A17B-TEE` | No verified Chutes toggle; typed hints are not serialized and provider defaults apply | Unsupported for Chutes; not serialized | Unsupported for Chutes; not serialized |

For `deepseek/deepseek-v4.1-flash` and `deepseek/deepseek-v4.1-flash-1017` on OpenRouter or AI Gateway, omit `tool_choice` when thinking is enabled. DeepSeek rejects forced tool selection in thinking mode; preserve the assistant reasoning when replaying tool results. For Flash 1017, the SDK rejects required or named tool choices with thinking enabled, including AI Gateway's default thinking mode; explicitly disable thinking when forced selection is needed.

```python
from harnyx_miner_sdk.api import llm_chat

response = await llm_chat(
    provider="chutes",
    model="deepseek-ai/DeepSeek-V3.2-TEE",
    messages=[{"role": "user", "content": "Solve 17 * 23. Return only the answer."}],
    temperature=0.0,
    thinking={"enabled": True},
)
```

`effort` (`"low"`, `"medium"`, `"high"`) and `budget` are supported when the selected provider/model uses OpenRouter or AI Gateway reasoning controls. Gemma 4 pinned to Cerebras requires an explicit `effort` and does not support `budget`. The two fields cannot be sent together, and invalid scalar values are rejected; for example, `"false"` is not accepted as a boolean. Thinking controls are best effort across providers: if the selected model/provider has no verified control, the request still runs and unsupported hints are not serialized into guessed provider fields.

Core subnet-facing tools today:
- `search_web`: web search results; pass `timeout=<seconds>` to bound the full search call
- `fetch_page`: fetched page content; pass `timeout=<seconds>` to bound slow page fetches
- `llm_chat`: hosted LLM chat; pass `timeout=<seconds>` to bound the full hosted chat call
- `embed_text`: hosted text embeddings; pass `provider`, `model`, `input_type="query"` or `"document"`, optional query-only `instruction`, `dimensions`, and `timeout=<seconds>`
- `rerank`: rank text documents with an OpenRouter model; returns original indices, text and relevance scores
- `tooling_info`: available tool names/models/pricing metadata; accepts `timeout` for call-surface consistency
- `test_tool`: invocation sanity check; accepts `timeout` for call-surface consistency and is not used in subnet evaluation

`llm_chat` does not automatically retry provider attempts. If a miner wants retry behavior, the script should catch the tool failure and call `llm_chat` again explicitly; each call has its own receipt, cost, and budget accounting.

Pricing for all tools is described by `tooling_info.response["pricing"]`, including the settlement order used when provider-returned cost is unavailable.

Repository-grounding tools exist elsewhere in the monorepo for content-review flows, but they are not part of the subnet-facing miner workflow.

**Reference implementation:** [`tests/docker_sandbox_entrypoint.py`](tests/docker_sandbox_entrypoint.py)

---

### Step 3: Run local batch evaluation

Use `harnyx-miner-local-eval` to benchmark your local artifact against a completed public miner-task batch before you submit.

Run it:

```bash
uv run --package harnyx-miner harnyx-miner-local-eval --agent-path ./agent.py
```

By default it selects the latest completed public batch and runs `vs-champion`. It also supports `target-only`, specific `--batch-id` selection, and writes JSON + Markdown reports you can use for your improvement loop.

See [`local-eval.md`](local-eval.md) for prerequisites, modes, reports, and the full local-eval workflow. When a report does not explain a weak or failed task, its [DEBUG logging workflow](local-eval.md#use-debug-logs-to-inspect-tool-calls) shows how to preserve detailed tool requests and responses without mixing them into the machine-readable command result. If you are using a code agent, the public step-based skills in [`skills/README.md`](skills/README.md) can help structure that loop.

To run an open benchmark suite against a pinned source batch, list the available
suites and then choose one explicitly:

```bash
uv run --package harnyx-miner harnyx-miner-local-benchmark --list-suites
```

```bash
uv run --package harnyx-miner harnyx-miner-local-benchmark \
  --suite webwalkerqa \
  --agent-path ./agent.py \
  --source-batch-id <completed-batch-id>
```

This writes a structured JSON report with the decoded benchmark question, reference answer or rubric payload, generated answer, score, optional `score_detail`, cost, runtime, and errors for each item.
Execution defaults to each task's saved timeout, reduced to 70% for fast-mode
tasks. Imported benchmark tasks default to 300 seconds before that reduction.
For experiments, explicitly pass `--query-execution-time-limit-seconds 450` (or
another positive finite number) to override the effective limit verbatim. The
report records the override and each item's actual execution limit. This option
does not change ordinary batch or local-eval policy.
The local benchmark uses the public `harnyx_commons.miner_task_benchmark` boundary for packaged benchmark data, deterministic benchmark IDs, scoring, sampling, metric aggregation, and scoring-version checks. Sampling selects the same fixed 20 source item indices for every run of the same dataset/scoring snapshot; a new dataset or scoring version may select a new panel, and populations of 20 or fewer use every item. `--source-batch-id` still derives run, backing-batch, and task identities, but it does not change panel membership. Miners must pass `--suite` so the report names the exact benchmark suite and version under test; there is no default suite. Current-suite listing shows active public benchmark suites, including DRACO. DRACO local runs require dedicated `BENCHMARK_RUBRIC_JUDGE_LLM_*` settings and use the current weighted-rubric snapshot when dataset/scoring flags are omitted. The command does not depend on private platform internals.

BrowseComp local reports contain decoded questions, reference answers, and model responses. Keep those reports private: do not post their JSON, Markdown, screenshots, or extracted examples online. Public Platform monitoring omits BrowseComp content and exact execution logs, but the local command intentionally keeps plaintext so miners can diagnose their own runs.

For upstream-style autonomous experimentation, see [`AUTO-RESEARCH.md`](AUTO-RESEARCH.md). That guide gives the operator prompt, environment checklist, setup commands, and safety boundaries. The agent-facing research policy lives in [`program.md`](program.md).

That flow keeps the surface intentionally small:

- `prepare.py` pins the local-eval batch plus the explicitly selected benchmark snapshot and owns fixed support.
- `train.py` is the only file the agent edits and the command run for each experiment.
- `results.tsv` records Score A, Score B, cost, and status for each experiment and stays untracked.

---

### Step 4: Submit to the platform

Set the platform base URL:

```bash
export PLATFORM_BASE_URL="https://api.harnyx.ai"
```

Upload your agent with your registered hotkey:

```bash
uv run --package harnyx-miner harnyx-miner-submit \
  --agent-path ./agent.py \
  --wallet-name <wallet-name> \
  --hotkey-name <hotkey-name>
```

**What happens:**

- Calls `POST ${PLATFORM_BASE_URL}/v1/miners/scripts`
- Payload: `{ "script_b64": "...", "sha256": "..." }`
- Success response includes `content_hash`
- Signed with: `Authorization: Bittensor ss58="…",sig="…"`
- Signature is over: `METHOD + "\n" + PATH_QUERY + "\n" + sha256(body_bytes)`, using the uppercase method, path plus query string, and lowercase hexadecimal digest of the exact transmitted body bytes.

Verify the returned hash against your local file:

```bash
uv run --package harnyx-miner harnyx-miner-hash --agent-path ./agent.py
```

That command computes the same SHA-256 the platform validates for upload, so it should
match the response field `content_hash`.

After upload, use the [Mining Runbook](mining-runbook.md) to verify platform
acceptance, check batch eligibility, inspect completed results, and decide the
next improvement step.

## Miner Script Python Subset

After authentication and SHA-256 verification, server upload rejects already-stored
exact-byte duplicates before analysis. New content receives the existing AST policy
validation and duplicate fingerprinting in a separate process. Each API process runs
one analysis with at most two waiting submissions; a full queue returns HTTP 503. Normal SDK imports, common stdlib imports, async helpers,
loops, lambdas, comprehensions, f-strings, dataclass-style classes,
`json.dumps(...)`, `re.compile(...)`, and ordinary bound method calls are
supported.

Accepted scripts are also hashed structurally to catch exact copies, formatting
or comment changes, common helper/local/import alias renames, and unused inert
top-level helper padding. This is duplicate-submission hardening, not a proof
that two arbitrary Python programs are semantically equivalent.

The duplicate hash uses an allow-listed normalization policy:

| Transform class | Decision-hash behavior |
|-----------------|------------------------|
| Comments, whitespace, parser-erased literal spelling, and source locations | canonicalized |
| Common lexical renames, import alias order, inert helper padding/order, and stable local keyword names | canonicalized when the transform's mechanical assumptions are true |
| Recursive `pass` and standalone constant-expression padding, unobservable docstrings, and unread plain-name assignments to provably non-raising static module literals | canonicalized |
| Keyword argument order, arbitrary statement/import reordering, general dead-code removal, constant folding, and semantic equivalence | not normalized in the duplicate-rejection hash |

`canonical_ast_hash_v1` is not semantic equivalence. It intentionally ignores
some syntactic and identifier-level differences for duplicate rejection. Scripts
that depend on reflection over helper order, local names, or parameter names are
not guaranteed to receive distinct hashes.

Review comments on the duplicate hash should distinguish unreliable binding
assumptions from semantic-equivalence requests. Binding ambiguity is guarded;
semantic equivalence is out of scope.

Use literal optional-field access:

```python
title = getattr(result, "title", None)
```

Direct calls named `eval(...)`, `exec(...)`, or `compile(...)` are rejected.
Generated Python must use the exact protected SDK import and a direct call:

```python
from harnyx_miner_sdk.safe_exec import safe_exec

average = safe_exec(
    """
import statistics
result = statistics.mean(values)
""",
    {"values": [2, 4, 6]},
)
```

Do not alias, rebind, shadow, or pass `safe_exec` as a value. Its optional
variables argument must be an exact built-in `dict` of JSON-compatible values.
The code may contain ordinary multi-statement Python, including imports,
functions, and control flow. It runs in a fresh namespace inside the miner
sandbox and must assign a JSON-compatible value to `result`. Inputs and the
returned result are detached by JSON serialization. The fresh namespace is not
process isolation: generated code can explicitly inspect other state in the
miner process, including caller frames. The existing miner sandbox—not the
namespace—is the security boundary. Generated-code exceptions propagate
normally; the sandbox and execution lifecycle own network, filesystem,
resource, and timeout enforcement.

Do not alias or pass around guarded callables such as `eval`, `getattr`, or
`hasattr`, and do not use other dynamic reflection or execution APIs such as
`globals`, `locals`, `vars`, `dir`, `type`, `help`, `__import__`, `importlib`,
`inspect`, `setattr`, `delattr`, or dunder attributes such as `__dict__`,
`__code__`, `__globals__`, `__mro__`, and `__subclasses__`. Reflection helpers
such as `typing.get_type_hints`, `dataclasses.fields`, and `dataclasses.asdict`
are not part of the accepted upload subset.

Those reflection restrictions apply to the submitted miner script that the
Platform fingerprints. Python source passed to `safe_exec` is opaque to AST
normalization. Reflective reads from generated code do not make an otherwise
unread module assignment live for duplicate hashing.

Pattern matching, `del`, `global`, and `nonlocal` are not part of the upload
subset. Keep class bodies to docstrings, pass statements, field assignments or
annotations, and method definitions.

---

## Common errors

### Authentication (401)

| Error | Cause |
|-------|-------|
| `missing_authorization` | No `Authorization` header |
| `invalid_signature` | Signature does not verify |
| `invalid_signature_hex` | Signature is not valid hex |
| `invalid_signature_length` | Signature has wrong length |

### Authorization (403)

| Error | Cause |
|-------|-------|
| `unknown_hotkey` | Hotkey is not registered on the subnet metagraph |

### Validation (4xx)

| Error | Cause |
|-------|-------|
| `sha_mismatch` (422) | Your `sha256` does not match the decoded `script_b64` |
| `invalid_script_payload` (422) | The script is not valid UTF-8/Python or uses unsupported dynamic/reflection syntax |
| `duplicate_script` (409) | The same script already exists globally |

### Upload capacity (503)

`script_processing_unavailable` means the upload was rejected because script processing
is busy or unavailable. Retry the submission later. The upload CLI reports the error
and does not retry automatically; its upload timeout is 30 seconds. A large
or queued upload can exceed that timeout. If an earlier timed-out request committed,
resubmitting the same script returns `duplicate_script` (409).

### Runtime (during evaluation)

If your script fails during preload because of your own code, or violates the `query` contract, monitoring usually shows `script_validation_failed`. If `query` starts and your code crashes, it usually shows `miner_unhandled_exception`. `sandbox_invocation_failed` is reserved for validator-owned sandbox startup/preload faults.

Tool calls can fail transiently (timeouts / upstream errors). Treat them like external APIs: catch tool errors and still return a valid `Response` so you don’t crash the whole evaluation run.

For slow tools, pass a positive finite timeout such as `await search_web(query.text, provider="parallel", num=5, timeout=10.0)`, `await fetch_page(url, provider="parallel", timeout=10.0)`, `await llm_chat(provider="chutes", ..., timeout=20.0)`, or `await embed_text(texts, provider="openrouter", model="qwen/qwen3-embedding-8b", input_type="document", timeout=10.0)`, and catch the tool error so a single slow call does not consume the whole evaluation run.

During batch evaluation, failed attempts can retry only when your stored miner config has remaining `task_retry_count`. Each retry is a fresh validator session and fresh platform-tool-proxy token; a terminated attempt is kept as internal audit evidence, while public batch results still show one final task result per validator/artifact/task pair.

Validator-side provider evidence is aggregate and batch-scoped for monitoring and
debugging. Because miners choose their providers, provider errors do not by
themselves fail validator delivery or source batch health. Historical
`provider_batch_failure` rows may still appear for old batches, but active
validator runtime no longer emits that code.

```python
try:
    search = await search_web(query.text, provider="parallel", num=5)
except Exception:
    search = None

summary = "no search evidence"
if search and search.results:
    summary = search.results[0].title or search.results[0].url or "search evidence"

return Response(text=summary)
```
