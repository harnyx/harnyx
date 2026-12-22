# harnyx-sandbox

This package contains the **sandbox runtime** — the FastAPI server that validators use to execute miner agent scripts in isolated containers.

## What this is

- A lightweight HTTP server exposing `/entry/{entrypoint}` endpoints
- Compiles miner source once and invokes registered entrypoints in isolated query workers
- Provides tool proxies (search, LLM) back to the validator host
- In the subnet miner-task path, validators call `/entry/query` with a sandbox envelope whose `context` contains the initial `cost_budget` and `time_budget.limit_seconds` alongside the query `payload`.
- Runs inside a Docker container with seccomp + resource limits

## How it fits in

```
  Validator
      │
      │ starts container from harnyx/harnyx-subnet-sandbox image
      ▼
  ┌─────────────────────────────────┐
  │  sandbox/                       │  ◀── this package
  │  harnyx-sandbox --serve         │
  │  loads miner agent.py           │
  │  calls query                    │
  └─────────────────────────────────┘
      │
      │ returns plain text or direct structured output
      ▼
  Validator (grades result)
```

The sandbox validates the miner entrypoint query and response envelope through
the miner SDK. A query without `output_schema` requires `Response.text` for a
plain-text answer; a query with a schema requires direct `Response.output`. The
host that submitted the query validates that output against the originating schema before it
hydrates response-level citation refs. This keeps citations outside the
caller-owned output schema and preserves invalid-response classification.

## Execution lifetime

Each artifact container has a trusted compiler process and a separate worker for
each query. The compiler starts in a fresh interpreter, compiles the source once,
and never executes miner code or receives query credentials. Query workers inherit
the compiled code through copy-on-write memory. Each worker executes the module
and initializes its own imports and globals; mutable state is not shared.

The HTTP supervisor holds tool credentials. Each worker sends bounded JSON tool
requests through its own connection, which the supervisor binds to that query.
Worker-supplied IDs cannot select another session or result destination. Process
memory and descriptor protections prevent workers from reading the supervisor or
siblings. Miner code runs only after the supervisor owns its process handle and a default-deny syscall policy is installed. The policy allows required runtime operations and self-directed resource management, while denying peer control and new processes/threads.

The validator reserves admission through `/admission` before starting a query
session, then passes the reservation to `/entry/query`. Unstarted assignments keep
their original dispatch lease. Direct client invocations count admission waiting
against their existing time budget. Compilation and readiness remain bounded;
health checks remain responsive.

At a query deadline, the supervisor signals the worker directly through its process handle: TERM, up to one second of grace, then KILL if needed. Normal reaping remains compiler-owned. An unresponsive compiler triggers bounded generation retirement; unconfirmed cleanup is reported as HTTP 503 with code `SandboxCleanupUnconfirmed`, requiring host retirement. Successful and failed queries also
release their worker and its background tasks. Other queries continue. Compiler
failure retires its workers before replacement; started queries are never replayed.
Closing a worker does not guarantee cancellation of remote provider requests;
the trusted host retains tool settlement and accounting ownership.

Raw query stdout/stderr is attributed using its parent-owned session binding.
Compiler/runtime output remains artifact-scoped. The existing 1 GiB container
limit and concurrency settings are unchanged. Compilation is reused, but imports,
module initialization, and query allocations still consume memory per worker;
arbitrary artifacts can still exhaust the container.

## Building the image

From the repo root:

```bash
docker build --platform linux/amd64 -f sandbox/Dockerfile -t harnyx/harnyx-subnet-sandbox:local .
```

This builds the `harnyx/harnyx-subnet-sandbox:local` Docker image using `sandbox/Dockerfile`.

## Running locally (development)

```bash
export SANDBOX_CONTROL_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uv run --package harnyx-sandbox harnyx-sandbox --serve
```

Send the same per-run value as `x-sandbox-control-token` on admission, release and entry requests. Existing tool-session headers are still required separately. The standard Docker manager provisions and redacts this credential automatically; standalone clients must supply it explicitly. A missing startup credential fails closed. Do not put it in miner code or commit it.

The server starts on `http://127.0.0.1:8000` by default. Set `SANDBOX_HOST` and `SANDBOX_PORT` to customize.

## Tool completion and worker authority

Each private query connection permits 20 outstanding tool calls. Excess calls wait within the original execution deadline; the supervisor enforces this even if a worker bypasses its SDK invoker. The existing frame-size ceiling and shared memory limit still apply, so this is not per-query memory isolation.

Uncaught `SystemExit`/`KeyboardInterrupt` before terminal commitment, proven private-worker protocol violations, and per-query worker channel disconnects after trusted setup completion (when container resources, the compiler process, and supervisor streams remain healthy) fail only the miner run. Worker loss before setup completion, compiler death, supervisor-side stream failures, container OOM, and unconfirmed cleanup retain conservative infrastructure attribution. Error reporting does not call miner-defined exception formatting hooks.

Accepted tool requests stay owned by the invocation. Before returning a worker result (including a reported miner error), the supervisor waits for those requests to complete within the query deadline. On deadline, cancellation, or broken worker transport, it cancels local tool tasks and attempts process, output and proxy cleanup within four seconds. Cleanup timeout closes new admission and activation, retains unresolved ownership, and reports `503 / SandboxCleanupUnconfirmed` for host retirement. Retirement can interrupt unfinished siblings; it is distinct from positively observed OOM. This does not guarantee remote provider cancellation or receipt completion after an HTTP request is cancelled; the transport cannot acknowledge that stronger contract.

On normal worker completion, after sending its result or classified error, the worker keeps receiving late tool replies until the supervisor closes the connection or terminates it. This prevents late replies from discarding results during normal completion; abrupt worker loss, cancellation, and OOM retain their existing failure handling. Workers remain resident during tool settlement, subject to the existing query deadline and bounded cleanup.

Worker signal syscalls are restricted to the worker's own PID/thread. Process-group signals and pidfd-based signals are denied, so a miner cannot stop the compiler, supervisor, or sibling worker. Supervisor-to-child termination remains available.

## Temporary query files

For every competition script, the validator mounts the artifact’s loop-backed filesystem at `/sandbox/queries`. Each invocation gets a fresh working directory on that filesystem. Competition assignments expose their verified original files in the read-only `input/` entry before the script module loads. Empty assignments receive an empty directory. Input bytes reside outside the artifact’s temporary disk budget. The sandbox root remains read-only.

With a shared, disk-image-backed 3 GiB filesystem mounted at `/sandbox/queries`, each query worker enters a unique writable directory there before miner module code runs. Relative file operations and Python `tempfile` use that directory; the supervisor and other workers keep their own cwd. Both evaluation resource mode and the launcher-provided mount are required. Without a mount, the supervisor does not prepare query directories.

After the worker exits, file deletion runs best effort with bounded background work. Preparation failures fail the query without executing miner code; deletion failures do not replace its result. Slow cleanup may leave files until container teardown. Process termination must still be confirmed independently. Absolute `/tmp` writes and link creation are not supported by this feature.

Directories are not access-isolated: peers can read or modify each other's files. Queries in one artifact share its capacity and inode supply; a query can exhaust space for its siblings. Filesystem metadata consumes part of the 3 GiB image. The validator accounts for at most 15 images, including cleanup failures. Memory, process and container-root protections remain in place. Files are temporary and are not returned as result artifacts.
