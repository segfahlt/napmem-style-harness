# ADR 0001: Fork/extend an existing harness vs. build from scratch

- Status: **Decided**; the Phase 2 opencode vehicle was **retired 2026-11-17** (see Amendment at the end)
- Date: 2026-08-07 (decided), drafted 2026-08-07

## Context

**Framing clarification (2026-08-07):** the coding-agent harness is a *delivery vehicle* for the capture/memory/dataset system, not the product itself. The product is the "napmem"-style capture, memory, and dataset-compilation layer described in AGENTS.md. This matters for how the harness integration is built: capture and memory tooling should be designed front-end-agnostic from the start, since multiple delivery vehicles are planned across phases (see Decision below), not a single permanent harness.

AGENTS.md's mission requires a private, single-user agent harness with hookable event capture (prompts, tool calls, tool results, file patches, command/test outcomes), multi-provider model routing (Anthropic, other hosted providers, and local models via Ollama/llama.cpp, all swappable), custom memory-navigation tools, and real permission/sandboxing controls for shell and filesystem access. AGENTS.md's own "First Principle" mandates evaluating fork/extend vs. build-from-scratch, preferring "a proof-of-concept integration ... to a comparison based only on documentation."

Confirmed workflow requirements (2026-08-07): agentic coding in a terminal/CLI, general chat use, remote/background/unattended runs, lightweight task/schedule management (nice-to-have), and a mixed/language-agnostic repo scope. Relationship to Claude Code as a daily driver is explicitly undecided pending this ADR.

## Options considered

A docs-only survey of 8 candidates (OpenHands, Aider, Continue.dev, Cline/Roo Code, opencode, Goose, SWE-agent, Plandex) eliminated most on license or upstream-health grounds:

- **Continue.dev** — no-go, repo went read-only after acquisition by Cursor/Anysphere.
- **Roo Code** — no-go, archived May 2026.
- **Aider** — no-go, single-maintainer, monolithic `Coder` class hierarchy with no real capture seam.
- **SWE-agent** — no-go, workflow-mismatched (benchmark/issue-fixing, not daily chat+coding).
- **Plandex** — no-go, stalled since its commercial wind-down (Oct 2025).
- **Goose** — plausible (MCP-based extensibility, foundation-governed) but not carried into the PoC round; MCP's extension boundary is coarser than OpenHands'/opencode's, and it wasn't a top-2 pick on capture granularity.

Also considered: the **Claude Agent SDK** (the same agent loop/tools/hooks that power Claude Code, officially released for building custom agents). Rejected because it is Anthropic-model-first — non-Anthropic hosted providers and local Ollama models aren't first-class extension points, only reachable via an OpenAI-compatible proxy or `ANTHROPIC_BASE_URL` redirect. Provider swappability including local models is a stated hard requirement, so this was dropped rather than relaxing that requirement.

This left two candidates for a hands-on PoC: **OpenHands** and **opencode**.

## PoC findings (hands-on, 2026-08-07)

### OpenHands

- The fork target is not the `All-Hands-AI/OpenHands` repo people usually cite — that repo is now "Agent Canvas," a separate frontend/control-plane. The actual agent loop lives in `OpenHands/software-agent-sdk`, split across ~4 Python packages (`openhands-sdk`, `openhands-tools`, `openhands-workspace`, `openhands-agent-server`) plus the separate JS frontend. Forking means tracking a multi-repo upstream.
- `uv sync --all-packages` installed clean in 23s.
- Capture (`EventLog`, `openhands-sdk/openhands/sdk/conversation/event_store.py`): append-only, one JSON file per event, flock-protected. **Replay proven**: a fresh `Conversation` opened against a persisted session directory reloaded all events with zero LLM calls.
- Custom tool registered via public `register_tool()`, zero core files touched, confirmed executing in a real run.
- Capture hook (`callbacks=[...]` on `Conversation`) observed the full pipeline in one run: system prompt, messages, tool actions, tool observations, and a real file write to disk — no gaps found.
- Multi-provider: `LLMProfileStore` persists named JSON profiles under `~/.openhands/profiles/`; created and reloaded three real profiles (Anthropic, DeepSeek, local Ollama). Swapping providers is a one-line `model=` change.
- Local model (`llama3.1:8b` via Ollama): needed a manual fix for a `reasoning_effort` incompatibility (undocumented), and even then never reliably emitted structured tool calls across two attempts — printed pseudo-tool-call text instead. A hosted model (DeepSeek) worked immediately. This is a model-capability limitation, not a harness flaw.
- Sandboxing: architecturally present (Docker-based, network-disable option per the original docs survey) but not re-exercised at depth in this PoC session.
- **Verdict from the PoC agent: low-to-medium friction**, once past the repo-split confusion.

### opencode

- Single repo (`sst/opencode`), Bun monorepo. `bun install` hit one native-build hiccup (`tree-sitter-powershell` needed `node-gyp` on PATH), fixed in seconds.
- Capture: `GlobalBus` (EventEmitter) + genuine SSE endpoint; every tool call publishes a typed event delivered to plugins via the generic `event` hook and via `tool.execute.before`/`tool.execute.after` (`packages/opencode/src/session/tools.ts`). **Gap found**: when a tool call throws, `tool.execute.after` does not fire — confirmed live with a malformed `bash` call. Error-path visibility requires the generic `event` hook as a backstop, not just before/after.
- Custom tool via the real `tool()` plugin API, zero core files touched. One friction point: plugin auto-discovery only scans `<project>/.opencode/plugin/*.ts`, not the more intuitive `<project>/plugin/*.ts` — silently loaded nothing until corrected.
- File patches: observable via `diff` metadata on edit/write tool events, delivered through the generic `event` hook. Confirmed with a real unified diff captured in a permission-ask event.
- Multi-provider: static allowlist mapping npm package names to AI-SDK factories, defaulting unknown providers to `@ai-sdk/openai-compatible`. Configured Anthropic, OpenAI, and local Ollama side by side in one config file; `{env:VAR}` substitution confirmed real.
- Local model (`llama3.1:latest` via Ollama): same class of failure as OpenHands — wrong argument names, and additionally hallucinated a literal placeholder path (`/path/to/notes.txt`) copied from the tool's own description text. Model-capability limitation, not opencode's fault.
- **Sandboxing: confirmed zero OS-level isolation.** `packages/opencode/src/permission/index.ts` is a pure in-memory allow/ask/deny wildcard matcher gating a `Deferred`; shell execution goes through a plain OS child-process spawner. Grepped the entire tool-execution path for seccomp/chroot/namespace/container — no hits. The one sandbox-looking module (`code-mode.ts`) is a custom interpreter for LLM-authored orchestration code, not OS isolation for bash/file tools. Live proof: a write outside the intended directory was approved by opencode's own permission gate and only failed because the real OS filesystem rejected it — protection came from the OS, not opencode.
- **Verdict from the PoC agent: low friction**, in line with the original docs survey.

## Decision drivers

1. **Sandboxing is a stated hard requirement** ("real permission/sandboxing controls for shell and filesystem operations," AGENTS.md). OpenHands has this natively (Docker-based). opencode has none — a from-scratch sandboxing layer (e.g., wrapping tool execution in an external container) would need to be built and maintained on top of it.
2. **Fork maintainability** favors opencode (single repo) over OpenHands (multi-repo split across `software-agent-sdk` and a separate frontend, with the frontend repo repurposed since the original docs survey — a sign the project's structure may keep shifting).
3. **Capture completeness**: both are strong. OpenHands showed no gaps and a proven replay guarantee, which maps directly to the "compile versioned training datasets" goal. opencode has one documented gap (error-path `tool.execute.after`), mitigated by the generic `event` hook — a workable but slightly less clean capture story.
4. **Local-model tool-calling reliability was a wash** — both harnesses failed with the same class of small local model, for model-capability reasons unrelated to either harness's design. This does not differentiate the two; it's a signal that the "local Ollama" part of the plan needs a stronger local model (or fine-tuning) regardless of harness choice.
5. Both are MIT-licensed, both support Anthropic + other hosted + local providers with genuine one-line/one-file provider swaps, and both let custom tools and capture hooks be added without touching core logic.

## Decision

Multiple delivery vehicles, phased, all feeding the same front-end-agnostic capture/memory layer — not a single permanent harness choice:

- **Phase 1 (capture-only daily driver):** **OpenHands** (`software-agent-sdk`), on the strength of its native sandboxing and proven replay-complete capture. This is the first integration target for local append-only event capture.
- **Phase 2 (multi-machine durability):** add **opencode** as a second delivery vehicle. Single-repo, TypeScript, clean client/server architecture — good fit for exercising the capture/sync layer against a second, differently-shaped front end and for the secondary 8GB-GPU machine. Its lack of native sandboxing is an accepted tradeoff here since it's additive, not the sole vehicle; real OS-level isolation (e.g. running it inside Docker) should be added before it handles untrusted or unsupervised tasks.
- **Phase 3 (memory and dataset compiler):** evaluate **OpenClaw** as an additional *capture channel*, not a harness replacement — its multi-channel input surface (messaging, email, calendar) could substantially broaden the "user memory canvas" beyond coding sessions. Deliberately sequenced after Phase 3's privacy/redaction/classification foundations exist, given OpenClaw's much larger attack surface (always-on, messaging-connected, shell/browser/email authority) and the existing body of 2026 academic research on attacking it. Treat as a PoC-gated decision, same as this ADR, not an automatic adoption.

Rationale for OpenHands as the Phase 1 starting point specifically: real Docker-based sandboxing out of the box (highest-priority requirement for a daily-driver harness that executes arbitrary shell/file operations), and a proven, replay-complete EventLog that the capture layer can hook into with minimal risk of silent gaps. The multi-repo upstream (`software-agent-sdk` split across packages) is an accepted maintenance cost.

## Amendment (2026-11-17): opencode retired from the plan

The user decided not to use opencode and removed it from the plan. Reasoning:

- **Job 1 -- prove the capture/sync layer against a second, differently shaped
  front end -- is covered.** CFPairAgent (TypeScript, a Cloudflare Worker) is a
  foreign emitter that passes napmem's cross-language contract vectors, and events
  built with its code import, re-import idempotently, are rejected when tampered
  with, and flow through `label` and `eval decisions` (ADR 0002). Object-store sync
  was proven separately with simulated two-device tests and live Cloudflare R2
  (ADR 0003). What that did *not* test: CFPairAgent's own outbox/export path and a
  real second machine.
- **Job 2 -- a harness for the secondary 8GB-GPU machine -- is not covered by
  CFPairAgent** (it runs in the cloud). It is simply unassigned now: OpenHands is
  Python and can run on that machine, but the PoC above found a small local model
  (`llama3.1:8b`) unreliable at tool calls in *both* harnesses, so a local-model
  harness for that machine is an open question, not a solved one.
- opencode's own drawbacks stood: no OS-level sandboxing, and its documentation
  says external-directory reads/edits are allowed without a prompt by default.

Harnesses now in view: OpenHands (Phase 1), OpenClaw (Phase 3 capture channel), DSH
and CFPairAgent (ADR 0003). The harness-agnostic seam is unchanged: a new harness
needs only an adapter or an emitter that satisfies the event contract.
