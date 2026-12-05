# Meta model API support (spec)

Status: **APPROVED by the founder on 2026-12-06 and implemented** (`genai_otel/instrumentors/meta_instrumentor.py`).
The founder's answers are in section 11 and the live verification in section 12. Where the answers changed
the recommendations above (scope, the Llama API), section 11 wins.
Author date: 2026-12-05. Target: next minor release after 1.48.1.

## 1. Problem

The SDK has no Meta instrumentor. Nothing in `genai_otel/` references `llama_api_client`, `api.llama.com` or
`api.meta.ai`. The founder's team calls Meta's OpenAI-compatible endpoint today, so those calls are either not traced
or traced wrongly, as follows.

- **Through the `openai` package** with `base_url=https://api.meta.ai/v1`: the generic OpenAI instrumentor wraps the
  client (nothing claims the host, see `find_base_url_claim` in `instrumentors/base.py`) and stamps
  `gen_ai.system = "openai"` (hard-coded in `openai_instrumentor.py`). Spend and traffic are attributed to OpenAI,
  which is a misattribution, not just a gap.
- **Through plain urllib** (what the team's reference caller does): no span at all, see 3.2.
- Pricing: `llm_pricing.json` already has `muse-spark-1-1`, `muse-spark-1-2`, `muse-spark-1-2-contributor` and dotted
  twins (source note: "models.dev / meta"). It has **no** `muse-ember-1.0` and **no** `muse-spark-1.3`. Both are
  unpriced today, correctly, because the lookup never prices a new version at an older one's rate.

## 2. What we know, and what we do not

Verified by the founder's team (reported, not re-run by this spec):

- Endpoint `https://api.meta.ai/v1`, OpenAI-compatible, `POST /chat/completions`. `/v1/models` and `/v1/responses` exist.
- Called with urllib, model `muse-ember-1.0` at temperature 0 (labeler/judge use). Responses carry an OpenAI-style
  `usage` block (`prompt_tokens`, `completion_tokens`). No thinking text appears.
- Key env var `META_API_KEY`. Reference caller: public repo `Mandark-droid/inkling-sre`, branch `inkling-sre`,
  `inkling_sre/gen_teacher.py`, `make_client`.

**Not verified by us (every item below is marked UNVERIFIED where it appears):** streaming, tool calls, the exact
`/v1/responses` wire shape, `usage` details (cached tokens, reasoning tokens), Meta's public price for Muse Ember,
Muse Spark 1.3 existence and price, and everything about the separate Llama API (`api.llama.com`,
`llama-api-client`, `/compat/v1`).

## 3. Routes to cover

### 3.1 `openai` client with `base_url=https://api.meta.ai/v1` (primary, in scope)

How siblings do it (read from the code):

- OpenRouter and CometAPI are *dedicated instrumentors that detect by `base_url`*: they wrap
  `openai.OpenAI.__init__` with `wrapt`, check `_CLAIM_DOMAIN in str(client.base_url).lower()`, wrap
  `chat.completions.create` / `embeddings.create` on that instance, and call
  `register_base_url_claim(domain, name)` so the generic OpenAI instrumentor skips the client (otherwise a duplicate
  span and double-counted tokens). They emit `gen_ai.system = "openrouter"` / `"cometapi"`, and have an idempotency
  flag on the `openai` module.
- Together, SambaNova, Groq, xAI and Hyperbolic are *own-package* instrumentors (`together`, `sambanova`, `groq`,
  `xai_sdk`; Hyperbolic wraps `requests.post`, which is why it is off by default). They emit `together`, `sambanova`,
  `groq`, `xai`.
- `decision.py` has a separate host table, `_PROVIDER_HOSTS`, for Decision spans only (no Meta row today).

**Recommendation:** a new `MetaInstrumentor` (`genai_otel/instrumentors/meta_instrumentor.py`) modelled on
`OpenRouterInstrumentor`: detect by host, claim `api.meta.ai` with `register_base_url_claim("api.meta.ai", "meta")`,
wrap `chat.completions.create` (and `responses.create` if it exists on the installed `openai`, see 3.4). Match on the
**parsed hostname**, not a substring of the whole URL, so `https://evil.example/api.meta.ai` does not match. Register in
`auto_instrument.py` (`"meta": MetaInstrumentor`), `instrumentors/__init__.py`, and the default-enabled list in
`config.py`. Optional extra `meta = ["openai>=1.0.0"]` in `pyproject.toml`, like `openrouter`.

Embeddings: do not wrap until we know Meta serves `/embeddings` (UNVERIFIED). Decisions: not applicable.

### 3.2 Raw HTTP: urllib, `requests`, httpx

- **urllib: the SDK cannot see it.** Nothing in the SDK wraps `urllib.request`. The team's own reference caller is in
  this class. Options: (a) document it and tell such callers to use the `openai` client, (b) wrap
  `urllib.request.urlopen` matching host `api.meta.ai` and path `/v1/chat/completions`. **Recommend (a) for v1.**
  Wrapping `urlopen` globally is invasive (every stdlib HTTP call, including the OTLP exporter on some configurations)
  and is the same hazard that put Hyperbolic's `requests.post` wrap on the default-off list.
- **`requests` / httpx:** `decision_http.py` already hooks `requests` `Session.send` and httpx `send` for decision
  paths. The same hook point could match `api.meta.ai/v1/chat/completions`. **Recommend deferring**: ship 3.1 first,
  then decide from founder usage (open question Q3). If built, it must be matched on host plus path, must be a no-op
  for every other URL, and must not double-span a request already made through an instrumented `openai` client (the
  `openai` client uses httpx underneath, so an httpx hook would double-count unless it checks for an active Meta
  span).
- A **manual escape hatch** exists today for callers the SDK cannot see (`genai_otel.decision_span` for decisions);
  check whether a chat equivalent exists before promising one, and document the answer.

### 3.3 `llama-api-client` and the Llama API (UNVERIFIED by us)

- Separate product: host `api.llama.com`, package `llama-api-client`, plus an OpenAI-compatible `/compat/v1`.
- `/compat/v1` through the `openai` client is the same mechanism as 3.1: claim host `api.llama.com` in the same
  `MetaInstrumentor` (one extra host entry). Cheap, low risk, but we have never called it, so the tests use mocked
  clients only and the docs say "not exercised against the live service".
- Native `llama-api-client` (`LlamaAPIClient().chat.completions.create(...)`): its response shape (usage field names,
  streaming events) is **unknown to us**. Do not write an instrumentor from memory. Before any code, install the
  package in a scratch venv, read its source for the response/usage types, and add a short appendix to this spec.
  Recommend **separate follow-up, not in the first release.**
- Models on `api.llama.com` are Llama family (e.g. Llama 4 Scout/Maverick). Existing pricing rows for them come from
  other providers; **do not reuse them for Meta-direct calls** (Meta's own price is unknown to us). Meta-direct Llama
  calls stay unpriced until a price is confirmed.

### 3.4 `/v1/responses`

The `openai` SDK's `client.responses.create` posts to `/responses` under the base URL, so it reaches
`api.meta.ai/v1/responses`. Whether Meta's implementation accepts the OpenAI request fields and returns `usage` with
`input_tokens` / `output_tokens` (Responses naming, not `prompt_tokens`) is UNVERIFIED. Check how
`openai_instrumentor.py` handles `responses.create` today and reuse that extractor. If the generic path already handles
it, the Meta instrumentor delegates to it with the provider overridden; if not, **leave `/responses` out of v1** and list
it as follow-up. Never read `prompt_tokens` on a Responses object or the reverse: a wrong field name yields zero tokens,
which must be recorded as absent, not 0.

## 4. Provider attribution

Match the siblings: `gen_ai.system` is a short lowercase vendor id (`openrouter`, `cometapi`, `together`, `groq`, `xai`,
`sambanova`). Recommended values:

| Attribute | Value | Note |
|---|---|---|
| `gen_ai.system` | `"meta"` | Short id, same style as siblings. |
| `gen_ai.operation.name` | `"chat"` | Same as OpenRouter. |
| `gen_ai.request.model` / `gen_ai.response.model` | as sent / as returned | `muse-ember-1.0` kept verbatim. |
| span name | `meta.chat.completion` | Pattern `<provider>.chat.completion`. |

Check whether siblings also set `gen_ai.provider.name` (the newer semconv name) and match exactly what they emit; do not
add an attribute only Meta has. Also add `api.meta.ai` -> `meta` (and `api.llama.com` -> `meta`) to `_PROVIDER_HOSTS` in
`decision.py` only if Meta turns out to serve decisions (UNVERIFIED; otherwise leave it alone).

The `Llama API` host reports as the same `meta` system (one vendor), with the host available from `server.address` if
the siblings set it.

## 5. Token usage and cost

- Usage: `prompt_tokens`, `completion_tokens`, `total_tokens` from the OpenAI-style `usage` block, via the same
  extractor shape as `OpenRouterInstrumentor._extract_usage`. A response with no `usage` produces **no** token
  attributes and no cost, never zeros.
- Cached and reasoning tokens: only record if `usage.prompt_tokens_details.cached_tokens` or
  `completion_tokens_details.reasoning_tokens` is actually present (UNVERIFIED that Meta sends them). Muse Spark rows
  carry a `cacheReadPrice`, so cached tokens matter for cost when present.
- Cost: through the shared `CostCalculator` by model name, as siblings do. Nothing Meta-specific in the calculator.

### 5.1 Pricing rows

| Model | Row today | Action |
|---|---|---|
| `muse-spark-1-1`, `muse-spark-1-2`, `muse-spark-1-2-contributor` (+ dotted) | present: $1.25 / $4.25 per 1M, cache read $0.15 (contributor $0.1 / $0.2) | Keep. Source is "models.dev / meta", a secondary source: re-check against Meta's own price page during verification and record `prices_checked`. |
| `muse-ember-1.0` | **absent** | **Add only when Meta's public price is confirmed from Meta's own page.** Its price is **unknown to this spec**; no number is proposed. Until then it stays unpriced (cost attributes absent, never 0). |
| `muse-spark-1.3` | **absent** | Same rule. Unconfirmed that it exists beyond the founder's note. |
| Llama models on Meta-direct | other providers' rows exist | Do not reuse (3.3). |

Key format: add both `muse-ember-1-0` and `muse-ember-1.0` if priced (the file stores dashed and dotted twins; the
resolver matches on token boundaries). A test must prove an unpriced Meta model yields no `gen_ai.usage.cost.*`
attribute and that `muse-ember-1.0` does not resolve to `muse-spark-*`.

## 6. Streaming and tool calls (UNVERIFIED)

Neither has been tried against Meta. Behaviour for v1:

- Streaming: reuse the OpenAI-shaped stream wrapper the siblings use (check `_stream_context.py` and the OpenRouter
  stream handling). Usage arrives only if Meta honours `stream_options.include_usage` (UNVERIFIED); if it does not, the
  span ends with no token attributes (absent, not 0). The unit tests cover this with a mocked stream; the live check in
  section 8 covers the real one.
- Tool calls: record tool-call names/arguments on the same attributes the siblings use, with content capture rules
  unchanged (arguments are content and dropped when capture is off, per `CONTENT_ATTRIBUTES`).
- Both are described in the docs as "wrapped on the OpenAI-compatible contract; not verified against Meta's service"
  until section 8 passes.

## 7. Tests

New file `tests/instrumentors/test_meta_instrumentor.py`, mirroring `test_openrouter_instrumentor.py`. CI installs only
`.[dev]`, so any test needing an optional package uses `pytest.importorskip("openai")` (and
`importorskip("llama_api_client")` for any later Llama test). Mock the network; no live call in CI.

1. Detection: `base_url=https://api.meta.ai/v1` is detected; `api.openai.com`, `openrouter.ai` and
   `https://evil.example/api.meta.ai` are not.
2. Claim: generic OpenAI instrumentor skips a Meta client, exactly one span per call (no duplicate, no double token
   count).
3. Attributes: `gen_ai.system == "meta"`, model, operation, span name, temperature, max tokens.
4. Usage: normal block, missing block (no tokens, no cost), partial block.
5. Cost: priced `muse-spark-1-2` yields a cost; `muse-ember-1.0` unpriced yields none; no fuzzy match to Spark.
6. Content capture off drops message content and tool arguments.
7. Idempotency: calling `instrument()` twice does not stack wrappers.
8. Streaming and tool calls with mocked responses (marked as contract tests, not proof of Meta behaviour).
9. Error path: an exception from the call records the error, sets span status, and re-raises.
10. `llm_pricing.json` stays valid JSON and passes the existing pricing tests
    (`test_pricing_new_models.py`, `test_pricing_substring_boundaries.py`).
11. If 3.2 option (b) or the httpx hook is later built: host+path match, no match elsewhere, no double span.

## 8. Live verification (needs the founder's explicit go)

Not run by this spec and not run without a typed go: the credits are the founder's and every spend needs a go.

Proposed scope, kept small: about 6 calls to `muse-ember-1.0` with `max_tokens` at most 64, one non-streaming chat, one
streaming chat with `include_usage`, one forced tool call, one `/v1/responses` call, and one `/v1/models` GET (free if
it is). Cost expected to be a fraction of a cent to a few cents at Meta's rates (unknown, so the founder sets a cap, e.g.
USD 1). Uses `META_API_KEY` from the environment, never read from or printed out of any `.env` file. Output: a
short table appended to this spec, recording for each call the span attributes and what Meta's `usage` really
contained, which settles every UNVERIFIED mark above and gives the price-confirmation step something to check against.

## 9. Docs, README, changelog

- `CHANGELOG.md`: entry under `## [Unreleased]` (Added: Meta instrumentor, provider `meta`; pricing if confirmed).
- `README.md`: add Meta to the provider list (line ~150) and a short Meta paragraph noting the urllib limit.
- `docs/` provider reference and `mkdocs.yml` nav if providers are listed there; `CLAUDE.md` step list for adding a
  provider already says add pricing to `llm_pricing.json`.
- `pyproject.toml`: `meta` extra; `sample.env`: `META_API_KEY` placeholder (no value).
- `examples/`: a `meta_example.py` using `openai.OpenAI(base_url="https://api.meta.ai/v1", api_key=os.environ["META_API_KEY"])`.
- Version bump follows the repo's normal release process (not part of this spec).

## 10. Out of scope

Urllib wrapping (recommended against), native `llama-api-client` instrumentation (needs its own read of the package),
Meta-hosted embeddings, decision models, any change to the generic OpenAI instrumentor beyond what the claim already
does, GPU/self-hosted Llama (already covered by vLLM/Ollama/llama.cpp instrumentors).

## 11. Open questions for the founder

1. **Scope of v1:** OpenAI-client route only (recommended), or also the native `llama-api-client` and `api.llama.com`?
2. **urllib callers:** accept "switch to the `openai` client" (recommended), or do you want an `urlopen` hook despite the
   risk?
3. **requests/httpx hook for `api.meta.ai`:** needed, or do your callers use the `openai` client or urllib only?
4. **Provider value:** `meta` for both Muse and Llama-direct, or separate `meta` and `llama`?
5. **Prices:** can you point us at Meta's own price page for Muse Ember and Spark 1.3? Without it they stay unpriced.
   Also OK to treat the existing Spark rows (models.dev source) as good until re-checked?
6. **Live verification:** go for the section 8 spend, and what cap (suggest USD 1)?
7. **Release:** ship as its own minor, or fold into the next planned release?

### Founder's answers (2026-12-06)

1. **Scope:** the whole point is to support Meta as a provider, so the native `llama-api-client` and
   `api.llama.com` are in v1 too. Done: `LlamaAPIClient` / `AsyncLlamaAPIClient` (chat, streaming) and the
   `openai` client on `api.llama.com/compat/v1`.
2. **urllib:** callers use the `openai` client. No `urlopen` hook.
3. **"Our default HTTP instrumenter can capture that, right?"** Only partly, and not as a model call. It is off by
   default (`GENAI_ENABLE_HTTP_INSTRUMENTATION=false`); when on, it never wraps `requests` (it broke the OTLP
   exporter) and records a generic `api.call.post` span for `httpx` with method, URL, status and duration, but no
   model, tokens or cost. `urllib` is not covered at all. A host-and-path matcher like `decision_http.py` would give
   raw `requests`/`httpx` calls a real `meta` span; not built, offered as a follow-up.
4. **Provider value:** `meta` for both APIs.
5. **Prices:** use the API if it has them. It does not: `/v1/models` and `/v1/models/{id}` return only
   `id`/`object`/`owned_by`, and `usage` carries no cost. The pricing table already holds the Muse rows (models.dev:
   Ember $0.10/$0.50, Spark 1.3 $1.25/$4.25, Wonder $4/$20 per 1M), matching the third-party figures the halo session
   used. Meta's own model card is the authoritative check; the founder offered to supply it.
6. **Live verification:** approved, plus a Spark 1.3 call. Done (section 12).
7. **Release:** commit and push, fold into the next release.

## 12. Live verification (2026-12-06)

Thirteen calls against `https://api.meta.ai/v1` with the founder's key, total spend well under one cent. Every
OpenAI-shaped response matched the OpenAI schema the generic extractor already reads.

| Call | Result |
|---|---|
| `GET /v1/models` | 10 models: `muse-ember-1.0`, `muse-wonder-1.0`, `muse-spark-1.1`, `-1.2`, `-1.2-contributor`, `-1.3`, `-1.3-contributor`, `sam-3.1`, `muse-image-1.0`, `muse-voice-transcribe-1.0`. No prices. |
| Ember chat, `max_tokens` 64 | `finish_reason: length`, `content: null`: 62 of 64 tokens were reasoning. Small caps can return no text. |
| Ember chat, 512 | "blue"; `usage` has `prompt_tokens`, `completion_tokens`, `total_tokens`, `completion_tokens_details.reasoning_tokens` (238 of 248), `prompt_tokens_details.cached_tokens`. Reasoning is inside `completion_tokens`. |
| Ember stream, `include_usage` | Content chunks, then a final chunk with `finish_reason` and the full `usage`, then `[DONE]`. |
| Ember tool call, named `tool_choice` | HTTP 400: only `"auto"` is supported. |
| Ember tool call, `auto` | Standard `tool_calls` (`id`, `type: function`, `function.name`, `function.arguments` JSON string); `finish_reason: tool_calls`. |
| Ember `/v1/responses` | Standard Responses object: a `reasoning` item, then a `message` with `output_text`; `usage` uses `input_tokens` / `output_tokens` / `output_tokens_details.reasoning_tokens`. |
| Spark 1.3 chat, 64 and 512 | Same shapes as Ember ("Blue", 385 of 395 output tokens were reasoning). |
| End to end through `genai_otel.instrument()` | One `meta.chat.completion` span per call, `gen_ai.system=meta`, tokens, `gen_ai.usage.reasoning.output_tokens`, and cost from the table (Ember $0.000217, Spark 1.3 $0.001737). |

Not verified live: the Llama API (no `LLAMA_API_KEY` was available; the native shape is read from the
`llama-api-client` 0.6.0 source: `completion_message`, `stop_reason`, and a `metrics` list with
`num_prompt_tokens` / `num_completion_tokens` / `num_total_tokens`), and speech (`muse-voice-transcribe-1.0`; audio
is left unwrapped for Meta clients).

Found on the way, not fixed here: the shared stream finalizer in `base.py` emits no
`gen_ai.usage.reasoning.output_tokens` or cached-token attributes for any OpenAI-compatible stream (OpenAI's own
included); non-streamed calls emit both.
