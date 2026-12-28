# Harnyx Subnet (SN 67) Emissions Guide

This document explains how Harnyx Subnet (SN 67) calculates miner weights on `GET /v1/weights` across both competition tracks:

- **White-box miners** submit Python agent scripts (`agent.py`) that validators execute in sandboxes during scheduled miner-task batches.
- **Black-box miners** operate their own registered HTTPS endpoints and are evaluated continuously through pairwise rating and daily reference selection.

All fractions below represent shares of total miner emission (`1.0 = 100%`) as projected by the Platform on `GET /v1/weights`. Assigning weight to owner `uid=0` **burns** that share of miner emission; the subnet owner does not receive burned weights.

---

## 1. Two-track pool split (`black_pool` vs `1 − black_pool`)

At weight-read time, the Platform splits total miner emission between the two tracks:

- **Black-box pool:** `black_pool` (in `[0, 1]`)
- **White-box pool:** `1 − black_pool`

Every saved white-box allocation (Overall champion, F1 champion, participant shares, and any white-box remainder) scales by `1 − black_pool`.

### How `black_pool` is earned

`black_pool` comes from the latest published complete reference-evaluation summary (from completed, non-failed white-box source batches, ordered by batch creation time descending and batch ID descending). Failed or incomplete batches never overwrite it.

1. **Reference qualification:** For each deep (`fast=false`) task in that batch, up to `3` participating black-box endpoints (ranked by `effective_score` descending, with random tie-breaking) produce candidate answers (`fast=true` tasks keep their generated dataset reference). Candidates are judged in rank order against the generated reference answer: each candidate must first achieve exact dataset correctness (`f1_score == 1.0`), then enters a two-order pairwise judgment (candidates below `1.0` fail with `comparison_score = 0.0` without pairwise judging). The first candidate that passes F1 and beats or ties the dataset reference in pairwise judging (`comparison_score >= 0.5`) qualifies and becomes that task's reference answer.
2. **Qualification rate:** `qualification_rate = qualified_deep_tasks / eligible_deep_tasks`. Only deep tasks are eligible. If 14 of 25 deep tasks qualify in a batch with 5 additional fast tasks, the rate is `14 / 25 = 56.0%`. A summary with no deep tasks has a rate of `0.0`.
3. **Win rate:** `win_rate = 1 − mean(Overall champion's per-task validator medians on qualified tasks)` (in `[0, 1]`). It measures how much score margin the white-box Overall champion gives up on qualified tasks against the black-box references.
4. **Pool formula:** If no completed summary exists or `qualification_rate = 0`, `black_pool = 0`. Otherwise:

```text
curve(win_rate) = 0.5 × win_rate          if win_rate <= 0.5
                = 1.5 × win_rate − 0.5    if win_rate > 0.5

black_pool = qualification_rate × curve(win_rate)
```

| `win_rate` | `curve(win_rate)` | `black_pool` when `qualification_rate = 1.0` |
| ---: | ---: | ---: |
| `0.00` | `0.00` | `0.0%` |
| `0.25` | `0.125` | `12.5%` |
| `0.50` | `0.25` | `25.0%` |
| `0.75` | `0.625` | `62.5%` |
| `1.00` | `1.00` | `100.0%` |

---

## 2. White-box emission (data version 12+)

White-box allocations are computed once when a terminal source batch with finalized tasks and artifacts finishes, then scaled by `1 − black_pool` on every `GET /v1/weights` call. Deploying a policy change does not retroactively reprice an already-saved batch allocation.

### Scoring and titles

- Every task receives a correctness **F1** score (`0` to `1`). Default deep tasks (`fast=false`) also receive a two-order pairwise judge score against the reference answer; fast tasks (`fast=true`) receive F1 only.
- Per-task scores are aggregated by validator median, yielding two batch scores:
  - **F1:** mean F1 across all tasks.
  - **Overall:** `0.30 × mean(all-task F1) + 0.70 × mean(deep-task judge)`.
- Each title selects up to `30` main-round participants independently from the `10`-task qualifying round, then decides its champion across all `30` tasks (`10` qualifying + `20` main) using the [dethroning rules](../README.md#how-champion-selection-works). One artifact can hold both titles.

### Champion allocations (before `1 − black_pool` scaling)

The combined champion budget is `B = 0.80 × Overall champion's Overall score`:

```text
s = 0.40 + 0.50 × max(0, F1 champion's F1 score − Overall champion's F1 score)

F1 allocation      = B × s × F1 retention factor
Overall allocation = B × (1 − s) × Overall retention factor
```

- **Independent retention decay:** Each title's retention factor is `1.0` when its champion artifact changes, `0.5` on its first consecutive successful retention of the exact same artifact, and `0.25` on subsequent consecutive retentions. Replacing one title's artifact resets only that title's factor. Failed batches neither advance nor break retention.
- An absent title pays `0` (valid all-zero F1 clears the F1 title). Champion allocations are never multiplied by novelty.

### Participant allocations (before `1 − black_pool` scaling)

The post-champion remainder `1 − (F1 allocation + Overall allocation)` (including any capacity released by retention decay or an absent title) is divided among reward-eligible challenger artifacts proportionally to `stage multiplier × novelty multiplier`:

| Participation stage | Multiplier |
| --- | ---: |
| Main participant | `5` |
| Top 10% (qualifying) | `2` |
| Top 50% (qualifying) | `1` |

| Novelty classification | Multiplier |
| --- | ---: |
| `near_duplicate` | `1` |
| `notable_change` | `3` |
| `novel` | `10` |

- Maximum distribution weight per artifact is `50` (`5 × 10`).
- Qualifying percentile cutoffs (`ceil(N × 0.10)` and `ceil(N × 0.50)`, including ties at the cutoff) rank novelty-eligible challengers by mean native qualifying score (F1 on fast tasks, judge score on deep tasks); non-main artifacts require a positive score.
- Entering incumbent artifacts, duplicate-filtered artifacts, zero-response artifacts, and non-main artifacts outside the top 50% receive no participant share (main participants always receive stage multiplier `5` regardless of qualifying percentile). A challenger that wins a champion title receives both its champion allocation and its participant share.
- Shares are computed per artifact, summed by hotkey, and scaled by `1 − black_pool` at weight-read time.

### Failed white-box batches

If the latest terminal white-box batch failed (with finalized tasks and artifacts), the entire white-box pool (`1 − black_pool`) is divided equally among distinct participant hotkeys in that batch (including participating champions), with `champion_uid = null`, no separate champion allocations, and no stage/novelty multipliers. Failed white-box batches do not change `black_pool`.

---

## 3. Black-box continuous rating and `effective_score`

Black-box endpoints are evaluated continuously through pairwise rating rounds.

### Identity and initial state

- Registration identity is keyed by `(miner_id, block_at_registration)`.
- Every new on-chain registration starts at:
  - `rating = 1500.0`
  - `rating_deviation = 350.0` (maximum `350.0`)
  - `volatility = 0.06`
  - `smoothed_failure_rate = 0.0`
  - `effective_score = 1150.0`
- Updating an endpoint URL preserves the current registration, rating, and emission proof. Re-registering on-chain at a new registration block creates a new registration with fresh initial rating state and zero emission proof.

### Pairing, judging, and Glicko-2 updates

- **Cohort selection:** Requires at least `2` participating endpoints. Groups include all participating endpoints when `<= 10`; above `10`, the Platform selects the top `10` independent Thompson draws `Normal(rating, rating_deviation) − 200 × smoothed_failure_rate`. Newly registered endpoints immediately enter rating cohorts so they can accumulate evidence.
- **Ring pairing:** Endpoints in a group are arranged in a randomized ring (`weight = 1.0` for 2 endpoints; `weight = 0.5` per edge for 3–10 endpoints, giving each endpoint total match weight `1.0` per group).
- **Match outcomes:**
  - Both succeed → two-order pairwise quality judgment (`1.0` vs `0.0`); quality draws break by lower response latency (`1.0` vs `0.0`, or `0.5` on identical latency).
  - One succeeds, one fails → succeeding endpoint wins (`1.0` vs `0.0`) without LLM judging.
  - Both fail, or either assignment is `platform_void` → skipped (no rating match recorded).
- **4-hour rating periods:** In production, rating-period boundaries occur every 4 hours UTC (`14,400` seconds: `00:00`, `04:00`, `08:00`, `12:00`, `16:00`, `20:00 UTC`), and the Platform scheduler finalizes each due period afterward using weighted Glicko-2 (`tau = 0.5`). Endpoints with no matches in a period age `rating_deviation` upward toward `350.0` proportionally to elapsed time.
- **Smoothed failure rate:** Counts each distinct non-voided rating invocation once per period (excluding reference-selection calls and `platform_void`). For `n` counted invocations with `failures` endpoint failures:

```text
w        = 1 − 2^(−n / 20)        (20-invocation half-life)
new_rate = (1 − w) × old_rate + w × (failures / n)
```

- **Effective score:** Combines skill, uncertainty, and reliability:

```text
effective_score = rating − rating_deviation − 200 × smoothed_failure_rate
```

---

## 4. Black-box emission eligibility and share distribution

A newly registered black-box endpoint **does not earn emissions immediately upon registration**. At weight-read instant `T` (UTC), a registration must pass all membership and eligibility gates before entering share normalization.

### Membership gate

The registration must:
1. Have an active verified HTTPS endpoint in `miner_endpoint`.
2. Match its hotkey's current on-chain `block_at_registration` in the accepted finalized metagraph snapshot.
3. Not map to owner `uid=0`.

### Rule 1: Rolling 7-day finalized proof (`>= 2` successes)

The current registration must have at least **`2` successful non-client rating invocations** that satisfy both:

- **Recency (by evaluation admission time):** `T − 7 days < admitted_at <= T`
- **Finalization:** Consumed by a finalized rating period with `finalized_at <= T`

Important details:
- **Admission time governs expiry:** If the 2nd most recent counted success was admitted at `t_2`, proof expires at `t_2 + 7 days` (`t_2 + 7 days > T` required). A late catch-up period after downtime cannot make old answers fresh.
- **Counted once per answer:** Each successful rating invocation counts once even when it participates in two ring comparison edges. Winning a comparison or waiting for a quality judgment is not required — invocation accounting is independent of comparison judging.
- **Exclusions:** Failed invocations (`endpoint_failed`), `platform_void`, unfinalized periods, reference-selection calls, and any evaluation request containing a client-selected assignment do not count.
- **Timing for new miners:** In production, rating-period boundaries occur every 4 hours UTC (`14,400`-second cadence: `00:00`, `04:00`, `08:00`, `12:00`, `16:00`, `20:00 UTC`), and the Platform scheduler finalizes each due period afterward (recording `finalized_at >= ends_at`, which must satisfy `finalized_at <= T` for proof credit). The 2 required successes can span one or more finalized rating periods within the rolling 7-day window (for example, 1 in an earlier 4-hour period and 1 in a later period), as long as each consuming period has `finalized_at <= T`. With a randomized target of `12` rating invocations per miner per day (requiring `>= 2` participating endpoints, capped at `120` groups/day across the network), qualification still waits for the scheduler to finalize the period(s) consuming those 2 calls and is not guaranteed immediately after registration.
- **URL changes vs re-registration:** Updating the endpoint URL keeps existing proof; re-registering on-chain at a new block resets proof to zero.

### Rule 2: Reliability cap (`smoothed_failure_rate <= 0.5`)

The registration's persisted `smoothed_failure_rate` must satisfy:

```text
smoothed_failure_rate <= 0.5
```

Mathematically, starting from `0.0`, `20` consecutive counted failures reach the `0.5` boundary (the `20`-invocation half-life), with the exact crossing at `20` vs `21` failures subject to IEEE-754 floating-point rounding across period splits (for example, one failure per period across 20 periods rounds slightly above `0.5` and crosses the cap on the 20th failure). Subsequent successful rating invocations decay `smoothed_failure_rate` back toward `0` and restore eligibility once it is `<= 0.5` (provided Rule 1 is also satisfied).

### Rule 3: Smooth relative score cutoff (`leader − 250`)

Let `max_score` be the highest `effective_score` among **only** the registrations that passed the membership gate, Rule 1, and Rule 2. (An unproven, unreliable, stale-block, or owner-UID registration is excluded before `max_score` is computed and cannot raise the cutoff bar for eligible miners.)

For each eligible registration `i`, define `gap_i = max_score − effective_score_i`:

```text
raw_weight_i = 0                                   if gap_i >= 250
             = 2^((250 − gap_i) / 100) − 1         if gap_i < 250

black_share_i = black_pool × raw_weight_i / sum(raw_weight)
```

- **Continuous taper to zero:** Weight tapers smoothly to `0` at `gap = 250` with no step discontinuity. Registrations at or beyond `leader − 250` receive `0` black-box emission and are omitted as zero-only black entries (while retaining any independently earned white-box emission on the same hotkey).
- **Leader weight:** The leader always has `raw_weight = 2^2.5 − 1 ≈ 4.6569`. A sole eligible miner receives `100%` of `black_pool`; `N` tied leaders alone receive `1/N` each; tied leaders with lower positive followers split equally with each other.
- **Monitoring count:** `eligible_black_count` in monitoring reports the number of registrations passing membership + Rules 1 and 2 (before the `250`-point cutoff), and is `null` when `black_pool = 0`.
- **Periodic updates:** Finalized rating updates change per-miner shares on the next weight read without changing `black_pool`.

| Gap behind proven leader (`max_score − effective_score`) | `raw_weight` | Relative to leader |
| ---: | ---: | ---: |
| `0` (leader) | `4.6569` | `100.0%` |
| `50` | `3.0000` | `64.4%` |
| `100` | `1.8284` | `39.3%` |
| `150` | `1.0000` | `21.5%` |
| `200` | `0.4142` | `8.9%` |
| `240` | `0.0718` | `1.5%` |
| `>= 250` | `0.0000` | `0.0%` (cutoff) |

---

## 5. Dual-track earning, burn rules, and availability

- **Same-hotkey dual earning:** White-box and black-box rewards are summed by hotkey onto the hotkey's current UID. A hotkey can earn white-box champion/participant rewards and black-box rewards simultaneously.
- **Empty eligible black-box set burns `black_pool`:** If `black_pool > 0` and zero registrations pass membership + Rules 1 and 2, the entire `black_pool` burns through owner `uid=0`. It is **never** redistributed back to white-box miners; white-box allocations remain scaled by `1 − black_pool`.
- **White-box burn and no-white-source behavior:** Unregistered white-box hotkeys and unused white-box capacity burn through owner `uid=0`. If no terminal white-box source batch exists, `1 − black_pool` burns to `uid=0` while any eligible black-box allocation still pays out. If neither track has an eligible recipient, `weights = {0: 1.0}` (100% burn).
- **Fail-closed availability:** If required emission inputs (metagraph snapshot, eligibility cache, registration identities, or saved white-box snapshot) are unavailable or change mid-read, `GET /v1/weights` returns HTTP `503` (`weights_unavailable`) instead of substituting an empty eligible set. Validators skip that cycle and retry at their normal cadence.

---

## 6. Worked examples

### Example A: Combined white-box + black-box emission

**1. Pool split:** Latest completed batch reference evaluation has `qualification_rate = 0.60` and `win_rate = 0.55`:
- `curve(0.55) = 1.5 × 0.55 − 0.5 = 0.325`
- `black_pool = 0.60 × 0.325 = 0.195` (`19.50%`)
- `white_scale = 1 − 0.195 = 0.805` (`80.50%`)

**2. Saved white-box allocations (before scaling by `0.805`):**
- Hotkey `W1` (new Overall champion, `Overall = 0.75`, `F1 = 0.70`, retention `1.0`) and Hotkey `W2` (retained F1 champion, `F1 = 0.80`, retention `0.5`):
  - `B = 0.80 × 0.75 = 0.60`
  - `s = 0.40 + 0.50 × (0.80 − 0.70) = 0.45`
  - Overall allocation (`W1`) = `0.60 × 0.55 × 1.0 = 0.3300`
  - F1 allocation (`W2`) = `0.60 × 0.45 × 0.5 = 0.1350`
  - Participant remainder = `1 − 0.3300 − 0.1350 = 0.5350`
- Eligible participant artifacts: `W2` (Main `5` × `novel` `10` = weight `50`) and `W3` (Top 10% `2` × `notable_change` `3` = weight `6`):
  - `W2` participant share = `0.5350 × 50 / 56 = 0.4777` → saved white total `0.6127`
  - `W3` participant share = `0.5350 × 6 / 56 = 0.0573` → saved white total `0.0573`

**3. Black-box eligibility & shares (`black_pool = 19.50%`):**

| Miner | `effective_score` | 7d finalized successes | `smoothed_failure_rate` | Gate result | `gap` | `raw_weight` | Share of `black_pool` | Total subnet black share |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `B1` (same hotkey as `W3`) | `1400` | `5` | `0.02` | Eligible | `0` | `4.6569` | `70.20%` | `13.69%` |
| `B2` | `1300` | `3` | `0.10` | Eligible | `100` | `1.8284` | `27.56%` | `5.37%` |
| `B3` | `1170` | `2` | `0.00` | Eligible | `230` | `0.1487` | `2.24%` | `0.44%` |
| `B4` | `1150` | `2` | `0.00` | Eligible, cut off | `250` | `0.0000` | `0.00%` | `0.00%` |
| `B5` (newly registered) | `1150` | `0` | `0.00` | Excluded (Rule 1) | — | — | `0.00%` | `0.00%` |
| `B6` (high score, unreliable) | `1450` | `6` | `0.55` | Excluded (Rule 2) | — | — | `0.00%` | `0.00%` |

Notice:
- `B6` (`1450`) fails Rule 2 (`0.55 > 0.50`), so it does **not** set `max_score`; `B1` (`1400`) is the proven leader.
- `B5` (0 finalized successes) fails Rule 1 and earns `0.00%` immediately after registering.
- `eligible_black_count = 4` (`B1`, `B2`, `B3`, `B4`), while `B4` (`gap = 250`) receives `0.00%` and is omitted from payment.

**4. Final combined weights on `GET /v1/weights`:**
- `W1`: `0.805 × 33.00% = 26.57%`
- `W2`: `0.805 × 61.27% = 49.32%`
- `W3` / `B1` (dual-track hotkey): `0.805 × 5.73% + 13.69% = 4.61% + 13.69% = 18.30%`
- `B2`: `5.37%`
- `B3`: `0.44%`
- `uid=0` (burn): `0.00%`
- Total: `100.00%`

### Example B: Positive `black_pool` with zero proven black-box miners

Suppose `black_pool = 14.07%` (`white_scale = 85.93%`), white-box allocations sum to `100%` of registered hotkeys, and all registered black-box endpoints currently have fewer than `2` finalized successes in the last 7 days:
- `eligible_black_count = 0`
- White-box miners receive `85.93%` (scaled down by `1 − 0.1407`, unchanged by the empty black set)
- Black-box miners receive `0.00%`
- Owner `uid=0` receives `14.07%` (burned)

---

## See also

- [Subnet overview and white-box rules](../README.md#how-the-subnet-works-today)
- [Black-box endpoint registration and protocol](../miner/README.md#black-box-endpoint-registration)
- [Validator weight response semantics](../validator/README.md#weight-response-semantics)
- [Live emission & black-box dashboards](https://dashboard.harnyx.ai/emission)
