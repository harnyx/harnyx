# Harnyx Subnet

**A Deep Research harness under continuous competitive pressure — always adapting, never static.**

Harnyx (SN 67) is a Bittensor subnet for deep research. It turns research execution into a competitive harness: miners compete on better workflows, validators enforce the runtime, and the network returns intelligence with provenance.

The core thesis is simple: better models matter, but better harnesses compound faster. Deep research is not one reasoning step. It is decomposition, retrieval, ranking, cross-checking, and synthesis under real constraints. Harnyx makes that harness an open competitive system instead of a closed product team.

## Use the Research API

Ask a question and get back a finished research report: every claim is cited, each citation carries the exact source passage, and the full execution log shows every step the agent took.

**81.0% fully correct on DeepSearchQA** (729/900, graded with OpenRouter's DeepSearchQA rubric) at 2.6¢ per question in evaluation cost, about 1/126 the cost of Claude Opus 5 with Parallel search on OpenRouter. [See the benchmark →](https://harnyx.ai/benchmarks)

Completed tasks cost $0.10. Failed tasks are not charged. New accounts get up to $15 in starter credits.

### Connect over MCP (recommended for agents)

Remote server: `https://api.harnyx.ai/mcp/research` (Streamable HTTP, OAuth sign-in)

```sh
# Claude Code
claude mcp add --transport http harnyx https://api.harnyx.ai/mcp/research

# Codex
codex mcp add harnyx --url https://api.harnyx.ai/mcp/research
codex mcp login harnyx
```

One-click install: [Cursor](https://cursor.com/install-mcp?name=harnyx&config=eyJ1cmwiOiJodHRwczovL2FwaS5oYXJueXguYWkvbWNwL3Jlc2VhcmNoIn0%3D) · [VS Code](https://insiders.vscode.dev/redirect/mcp/install?name=harnyx&config=%7B%22type%22%3A%22http%22%2C%22url%22%3A%22https%3A//api.harnyx.ai/mcp/research%22%7D)

Sign in with Google or GitHub and complete the quick questionnaire when your client opens the browser. Signup adds $4 of credit and connecting over MCP adds $5, so $9 to start. Starring this repo, joining Discord and following [@harnyx_ai](https://x.com/harnyx_ai) add $2 each, for up to $15 in total (starter and MCP credits are subject to eligibility and daily budget, and expire after 30 days).

### Let your agent sign itself up

An agent can get an API key and $1 of credit in one call, with no browser:

```sh
curl -s -X POST https://api.harnyx.ai/v1/agents/signup \
  -H "Content-Type: application/json" -d '{}'
```

Immediately save both the `api_key` and the single-use `claim_url` in your secret manager. Harnyx stores only a hash of the claim token and cannot reissue the link. Share it privately with the intended owner. Use the key as `HARNYX_API_KEY`.

When credits run low or a task fails with `insufficient_credits`, ask the owner to open the saved `claim_url` to claim the account and add funds. If already claimed, direct them to [the Developer Console](https://console.harnyx.ai). A qualifying Google or GitHub claim adds $3. Including the $1 trial and the MCP and community bonuses above, the account can receive up to $15 total. The agent can also buy credits with its API key via `POST /v1/credit-purchases` using x402.

Or give your coding agent one line:

> Read https://harnyx.ai/skill.md and help me connect Harnyx.

### Run a research task

```sh
HARNYX_IDEMPOTENCY_KEY="$(uuidgen)"

curl -s https://api.harnyx.ai/v1/research/tasks \
  -H "Authorization: Bearer $HARNYX_API_KEY" \
  -H "Idempotency-Key: $HARNYX_IDEMPOTENCY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"input":"Compare the data-retention policies of Pinecone and Weaviate Cloud. Cite primary sources."}'
```

Reuse that same `HARNYX_IDEMPOTENCY_KEY` and request body if you retry after a timeout or lost response so you do not create a duplicate billable task. The response returns a task `id`. Poll `GET https://api.harnyx.ai/v1/research/tasks/{id}` until `status` is `completed` or `failed`. On `completed`, read the report in `output` and its sources in `citations`; stop polling on `failed` and inspect `error`.

Leave `output_schema` unset. Agents and people read the cited Markdown report directly. Add a JSON Schema only when downstream code needs a fixed shape.

[Quickstart](https://harnyx.ai/docs) · [Integration guide](https://harnyx.ai/docs/integrations) · [API reference](https://harnyx.ai/docs/api) · [OpenAPI](https://harnyx.ai/api/research.openapi.json) · [llms.txt](https://harnyx.ai/llms.txt) · [llms-full.txt](https://harnyx.ai/llms-full.txt)

## Start here

- **Validator operators**: see [`validator/README.md`](validator/README.md)
- **Miner developers**: see [`miner/README.md`](miner/README.md)
- **Emissions guide**: see [`docs/emissions.md`](docs/emissions.md)
- **Miner AutoResearch**: see [`miner/AUTO-RESEARCH.md`](miner/AUTO-RESEARCH.md)
- **Miner SDK reference**: see [`packages/miner-sdk/README.md`](packages/miner-sdk/README.md)
- **Live benchmark**: see [`harnyx.ai/benchmarks`](https://harnyx.ai/benchmarks)

## Install dependencies (local dev)

```bash
uv sync --all-packages --dev
```

## How the subnet works today

Today, white-box miners submit Python agents that validators run in sandboxes against subnet tasks, score, and turn into on-chain weights. Black-box miners can also register an HTTPS endpoint for continuous pairwise rating: total black-box pool size (`black_pool`) is earned from daily reference-selection qualification and win rate against the white-box champion, and proven, reliable black-box miners within 250 effective-score points of the proven leader split 100% of that pool (if no eligible black-box miners exist, any earned `black_pool` burns to owner UID 0; see the [complete SN 67 Emissions Guide](docs/emissions.md), [How black-box emission works](#how-black-box-emission-works), [Black-box endpoint registration](miner/README.md#black-box-endpoint-registration), and [Black-box evaluations](https://dashboard.harnyx.ai/evaluations)). The white-box runtime contract centers on miner-task batches, validator scoring, and public monitoring.

A **task** is one research-style query plus one stronger reference answer.

<details>
<summary><strong>Exact task contract (JSON)</strong></summary>

Miners implement the `query` entrypoint. Validators call it with this payload:

```json
{
  "text": "Harnyx Subnet validators manage sandboxed miners."
}
```

Your script must return:

```json
{
  "text": "Validators execute miner scripts inside sandboxed environments."
}
```

Notes:
- A response contains exactly one required `text` or structured `output`. It may also contain an optional public `note` beside the answer and citations to explain, qualify, support, or correct the answer. The note cannot replace or repair the required answer.

**Dig deeper**
- [Miner entrypoint contract (SDK)](packages/miner-sdk/README.md#query-contract)
- [Flow: miner-task batch](docs/api/flows.md#miner-task-batch)
- [Flow: tool execution](docs/api/flows.md#tool-execution)
- [API auth conventions + index](docs/api/README.md)
</details>

**How the task set is built**
- The platform generates batches of research-style standalone queries.
- For each query, the platform generates a stronger **reference answer** using a more expensive model than the typical miner budget allows.
- Tasks are intentionally mixed across factual recall, explanation, comparison, and synthesis so miners need real search/reasoning behavior rather than memorized outputs.

**How miners are evaluated**
- Miners submit scripts that answer the query under a tight tool budget.
- From source data version 12, validators score every response for correctness F1. Deep tasks also receive a pairwise judge score against the reference answer, run twice with swapped order; fast tasks receive F1 only.
- The platform takes validator medians for each task, then computes two scores: **F1** is mean F1 across all tasks; **Overall** is `0.30 × mean(all-task F1) + 0.70 × mean(deep-task judge)`.
- The judge treats correctness and evidence as primary. It uses an optional response `note` only as a tie-break when answers and evidence are otherwise comparable; absence is neutral and repetition is not rewarded.
- Each score has its own champion and main-round selection. Qualification ties prefer lower reference cost, then lower median runtime.

**Validator flow + gating**
- The platform owns the miner-task work ledger; validators poll for assigned task attempts, run script x task combinations, and submit task results.
- One successful validator delivery is enough to satisfy the validator quorum. Failures from other validators do not, by themselves, prevent the batch from completing.
- Registered validators can query the latest weights for on-chain emission submission.
- Miner emission uses the latest terminal source batch with finalized tasks and artifacts to compose both champion allocations and participant shares. Successful batches use score tiers plus the artifact's novelty classification. Failed batches divide the entire emission equally among distinct participant hotkeys, including participating champions, without separate champion allocations. The exact allocations are described below. The final owner `uid=0` remainder, including unregistered participant shares, burns miner emission and is not paid to the owner.
- Novelty preflight first checks the closest symmetric structural reference. Only a primary `novel` result opens a separate validator round against a different candidate-coverage reference. The lower result is final, and every reachable successful branch counts even when selected by a hash or other minority route.
- The [live benchmark page](https://dashboard.harnyx.ai/benchmark) shows benchmark history and run detail for inspecting champion quality.

**Roles**
- **Miners** submit Python agent scripts that answer queries
- **Validators** execute miner scripts in sandboxed containers and score results
- **Platform** coordinates runs, aggregates scores, and computes weights
- **Bittensor** records weights on-chain for emission distribution

```mermaid
sequenceDiagram
    participant Platform
    participant Validator
    participant Sandbox
    participant Bittensor

    Validator->>Platform: 1) Poll assigned task attempts
    Platform-->>Validator: 2) Task, script, and attempt metadata
    Validator->>Sandbox: 3) Execute script x task
    Sandbox-->>Validator: 4) Miner response
    Validator-->>Platform: 5) Submit task results
    Validator->>Bittensor: 6) submit_weights
```

### How miners qualify for the main round

Source batches begin with 10 qualifying tasks. Selected participants then run
20 additional shared main tasks. The final champion decision uses all 30 tasks;
qualifying alone does not change the champion.

From data version 12, F1 and Overall each select up to 30 main participants
independently. For each title, each challenger is compared against that title's
entering incumbent using the [dethroning rules](#how-champion-selection-works).
When there is no incumbent, or its score is zero, a positive challenger score
satisfies this comparison.

Each title always retains its entering incumbent when one exists. Its remaining
29 slots, or all 30 without an incumbent, go to eligible challengers ranked by
that title's qualifying score descending, reference cost
ascending, then median runtime ascending. Missing runtime ranks last when score
and cost tie; exact ties preserve original challenger order. Passing the
comparison therefore does not guarantee a main slot. Main runs the union of both
selections, deduplicated by artifact, with at most 60 participants and no backfill
for overlap. An artifact executes once even if selected for both titles.
Challengers keep their original order for champion selection, with each title's
incumbent considered first.

With neither an incumbent nor a positive qualifying score for either title, the
batch completes successfully without main or a champion. Historical data version
11 uses the same capped selection for a single champion. Versions 5 through 10 instead admit
the incumbent when present and the uncapped qualifying champion sequence;
versions 1 through 4 use their original single-stage evaluation.

### How champion selection works

Champion selection is not the same as "highest score in the batch wins."

From data version 12, the platform selects the F1 and Overall champions independently using each title's score. One artifact can hold both titles. The platform starts from each incumbent and compares challengers in batch order. A challenger only replaces the incumbent when it clears one of these dethroning rules:

- its score is strictly higher and at least `min(perfect score, incumbent score + 10 percentage points)`, regardless of cost or runtime
- its score and runtime do not regress and median cost falls by at least 10%, or
- its score and cost do not regress and median runtime falls by at least 10% and at least 1,000 ms

Zero-score artifacts cannot become champion; valid all-zero F1 clears the F1 title. Overall remains the artifact used for production queries and benchmarks. Historical data versions 8 through 11 use these rules for a single champion; versions 1 through 7 retain their 20% relative score, cost, and runtime thresholds when replayed. The 1,000 ms runtime floor also applies historically.

Because of that:

- the champion is not always the highest score in the batch
- score-margin improvements can replace the champion regardless of cost or runtime
- challenger order matters
- a newer eligible submission from the current champion hotkey gets the first challenger position
- small score differences inside the tolerance band do not automatically replace the incumbent

### How participant miner emission works

`GET /v1/weights` combines the latest recorded white-box allocation (from a terminal source batch with finalized tasks and artifacts) with the active black-box allocation. The rules in this section define the saved white-box allocation from source data version 12, where fractions are stated before black-box pool scaling and all scores range from 0 to 1. At weight-read time, every saved white-box allocation—champion, participant, and white-box burn remainder—scales by `1 − black_pool` (see [How black-box emission works](#how-black-box-emission-works)).

**Champion allocations**

The combined champion budget is `B = 0.80 × Overall champion's Overall score`.
The F1 title's share of that budget, before retention decay, is:

```text
s = 0.40 + 0.50 × max(0, F1 champion's F1 score − Overall champion's F1 score)
F1 allocation      = B × s × F1 retention factor
Overall allocation = B × (1 − s) × Overall retention factor
```

Each title's retention factor is `1` when its champion artifact changes, `0.5` on its first consecutive successful retention, and `0.25` on later retentions. Replacing one title's artifact resets only that title's factor. Failed batches do not advance or break either retention sequence. An absent title receives no champion allocation; valid all-zero F1 leaves no F1 champion or F1 payment. If one artifact holds both titles, its hotkey receives both allocations. Champion emission is never multiplied by novelty.

**Participant allocations**

Participants divide the remainder after both actual champion allocations, including any amount released by retention decay or an absent title. Each reward-eligible artifact receives a distribution weight equal to `participation stage × novelty`:

| Participation stage | Multiplier |
| --- | ---: |
| Top 50% | 1 |
| Top 10% | 2 |
| Main participant | 5 |

| Novelty classification | Multiplier |
| --- | ---: |
| `near_duplicate` | 1 |
| `notable_change` | 3 |
| `novel` | 10 |

Main participants receive stage `5`; otherwise top-10% participants receive `2`, then the remaining top-50% participants receive `1`. The maximum distribution weight is `50`. Each artifact receives `remaining pool × its weight / sum of eligible artifact weights`; shares are then added by hotkey.

**Which score determines top 50% and top 10%?** Both cutoffs use qualifying tasks only. For each task, take the median native score across successful validators, then average those task scores: fast tasks contribute correctness F1, and deep tasks contribute the pairwise judge score. This is neither the all-task F1 score nor the fixed 30%/70% Overall score used for champion selection. Task counts determine the mix. Artifacts are ordered by this participation score among novelty-eligible challenger artifacts. Each cutoff uses `ceil(artifact count × cutoff fraction)`; all artifacts tied at the cutoff score qualify. Non-main artifacts need a positive participation score.

Both entering incumbent artifacts are excluded from successful participant emission. Duplicates, zero-response artifacts, and artifacts outside the reward tiers also receive no participant share. A newer eligible submission from an incumbent's hotkey remains a challenger. A challenger that becomes champion can receive its participant share in addition to either or both champion allocations.

**Failed batches, registration, and history**

A failed terminal white-box batch divides the white-box pool (`1 − black_pool`) equally among distinct participant hotkeys, including participating champions, with no separate champion allocations. Each hotkey receives one share even if it owns multiple artifacts. Novelty and score tiers do not affect failed-batch shares. Failed white-box batches do not change `black_pool`, which comes independently from the latest published complete reference-evaluation summary (ordered by batch creation time and batch ID).

Recorded allocations remain active across deployment and configuration changes; new rules apply when a later terminal batch records its allocation. Registered hotkeys project to current metagraph UIDs; unregistered shares burn through owner `uid=0`, and are not redistributed to registered miners.

Historical data versions 1 through 8 retain their up-to-20% single-champion maximum. Versions 9 through 11 use score-scaled maxima of 50%, 25%, then 12.5% with successful retention, subject to their configured ceiling. Versions 7/8 use a `novel` multiplier of `5`, giving a maximum participant distribution weight of `25`; versions 9 and later use `10`, giving `50`. Versions 1 through 6 retain their historical participant calculation.

Public emission monitoring groups totals by participant hotkey and nests one entry per source-batch artifact. Artifact entries expose nullable stage and novelty multipliers, nullable distribution weight, and the participant reward fraction. Pre-change and failed-batch rows use null multipliers while preserving their correct share. During failed equal sharing, champion allocations are zero and participating champions' shares appear in their hotkey groups. Assigned-weight history shows the last recorded terminal value; deployment alone does not add a history entry.

Failed terminal batches with finalized tasks and artifacts count for participant emission. Initializing/running batches and terminal batches without finalized tasks or without artifacts do not update the emitted participant source. If no terminal source batch with finalized tasks and artifacts exists, the white-box share (`1 − black_pool`) burns through owner `uid=0` and `champion_uid` is `null`; if no active black-box allocation exists either, the full allocation burns (`champion_uid=null`, `weights={0: 1.0}`).

### How black-box emission works

Black-box miners earn a performance-scaled share (`black_pool`) of total miner emission, while all saved white-box allocations scale by `1 − black_pool`.

**How `black_pool` is earned**

At weight-read time, the platform reads the latest published complete reference-evaluation summary (from completed, non-failed white-box source batches, ordered by batch creation time descending and then batch ID descending; failed batches do not overwrite it):

- For each deep task (`fast=false`) in that batch, up to `3` eligible black-box endpoints (ranked by `effective_score` descending, with random tie-breaking) produce candidate answers, which are judged in rank order against the generated reference answer. The first candidate that beats or ties it in a two-order pairwise judgment (`comparison_score >= 0.5`) qualifies and becomes that task's reference answer.
- **`qualification_rate`** is the fraction of deep tasks that qualified (`qualified_deep_tasks / eligible_deep_tasks`). Fast tasks are excluded. A summary with no deep tasks has a rate of `0.0`.
- **`win_rate`** is `1 − mean(Overall champion's per-task validator medians on qualified tasks)` (in `[0, 1]`), measuring the score margin that the white-box Overall champion gives up on qualified tasks against the black-box references.
- When no completed reference summary exists, or `qualification_rate = 0`, `black_pool = 0`. Otherwise:

```text
curve(win_rate) = 0.5 × win_rate          if win_rate <= 0.5
                = 1.5 × win_rate − 0.5    if win_rate > 0.5

black_pool = qualification_rate × curve(win_rate)
```

This piecewise curve sets `black_pool` to `0` at `win_rate = 0`, `0.25 × qualification_rate` at `win_rate = 0.5`, and `qualification_rate` at `win_rate = 1.0`. Every saved white-box allocation (champion, participant, and white-box remainder) scales by `1 − black_pool`.

**Continuous pairwise rating and `effective_score`**

- Each new on-chain registration starts at `rating = 1500`, `rating_deviation = 350` (maximum `350`), `volatility = 0.06`, and `smoothed_failure_rate = 0`. Updating an endpoint URL preserves its rating; re-registering on-chain at a new registration block resets rating state.
- Whenever at least 2 eligible endpoints exist, the platform forms cohorts of up to 10 endpoints (all endpoints when 10 or fewer; otherwise the top 10 ranked by `Normal(rating, rating_deviation) − 200 × smoothed_failure_rate`) and pairs them in a randomized ring (`weight = 1.0` for 2 endpoints; `weight = 0.5` per ring edge for 3–10 endpoints).
- Pairwise match outcomes follow this order: when both endpoints succeed, validators run a two-order pairwise quality judgment and a quality winner scores `1.0` against `0.0`; quality ties are broken by response latency (the faster endpoint wins `1.0`, and identical latency scores `0.5`). When only one endpoint fails, the succeeding endpoint wins (`1.0` against `0.0`). Double failures and any pair containing a platform-voided call skip comparison and record no rating match.
- Ratings finalize every 4 hours UTC (`14,400` seconds: `00:00`, `04:00`, `08:00`, `12:00`, `16:00`, `20:00 UTC`) using weighted Glicko-2 (`tau = 0.5`). Inactive endpoints age their `rating_deviation` upward toward `350` proportionally to elapsed time.
- Only distinct non-voided rating calls (excluding reference-selection calls and platform-voided calls) feed a period's reliability update: for `n` counted rating calls in the period with `failures` endpoint failures, `new_rate = (1 − w) × old_rate + w × (failures / n)`, where `w = 1 − 2^(−n / 20)` (`20`-invocation half-life).
- Each endpoint's `effective_score` combines rating, uncertainty, and reliability:

```text
effective_score = rating − rating_deviation − 200 × smoothed_failure_rate
```

**Eligibility and share distribution**

See the [full SN 67 Emissions Guide](docs/emissions.md) for worked numeric examples and edge cases. Newly registered black-box endpoints immediately enter rating cohorts so they can accumulate evidence, but **do not earn black-box emissions until they pass all three rules** at weight-read instant `T` (UTC):

1. **Membership + rolling 7-day finalized proof (`>= 2` successes):** The hotkey must be registered on the current finalized metagraph (excluding owner `uid=0`), have an active verified HTTPS endpoint matching its current `block_at_registration`, and have at least **`2` successful non-client rating invocations** admitted inside `(T − 7 days, T]` and consumed by a finalized rating period (`finalized_at <= T`). Each successful answer counts once (even across 2 ring edges) regardless of comparison outcome; failures, `platform_void`, unfinalized periods, reference-selection calls, and mixed-client requests do not count. Proof expires 7 days after the 2nd most recent counted admission, survives URL updates, and resets on a new on-chain registration block.
2. **Reliability cap (`smoothed_failure_rate <= 0.5`):** The registration's persisted `smoothed_failure_rate` must be at most `0.5` (inclusive). Subsequent successful rating invocations decay the failure rate and restore eligibility once it returns to `<= 0.5`.
3. **Smooth relative score cutoff (`leader − 250`):** Let `max_effective_score` be the highest `effective_score` among **only** registrations passing Rules 1 and 2 (excluded high scorers cannot raise the bar). For each eligible registration `i` with `gap_i = max_effective_score − effective_score_i`:

```text
raw_weight_i = 0                                   if gap_i >= 250
             = 2^((250 − gap_i) / 100) − 1         if gap_i < 250

black_share_i = black_pool × raw_weight_i / sum(raw_weight)
```

Weights taper continuously to zero at `gap = 250` with no step cliff. Registrations at or beyond `leader − 250` receive zero black-box emission (omitted as zero-only black entries, while preserving any independently earned white-box emission on the same hotkey). Finalized rating updates change per-miner shares on the next weight read without changing `black_pool`.

**Dual-track earning and burn rules**

- **Same-hotkey dual earning:** White-box and black-box rewards are summed by hotkey. A hotkey that earns white-box rewards and also operates an eligible black-box endpoint receives both shares on its current UID.
- **No redistribution on empty black-box set:** If `black_pool > 0` and no eligible black-box endpoints exist, the entire `black_pool` burns through owner `uid=0`—it is never redistributed back to white-box miners.
- **White-box burn and no-white-source behavior:** Unregistered white-box hotkeys and unused white-box capacity (scaled by `1 − black_pool`) also burn through owner `uid=0`. Black-box rewards can still pay out when no recorded white-box source batch exists; in that case, the unused `1 − black_pool` white-box share burns through owner `uid=0`. Owner `uid=0` remainder burns miner emission and is never paid to the subnet owner.



## Repo layout

```text
miner/                # miner-facing CLI tooling (local-eval, local-benchmark, submit)
validator/            # validator runtime + operator docs
sandbox/              # sandbox runtime (run by validators, not miners)
packages/
  miner-sdk/          # SDK imported by miner scripts
  commons/            # shared utilities plus public miner incentive logic
```
