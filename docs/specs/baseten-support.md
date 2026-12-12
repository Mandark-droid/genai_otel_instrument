# Baseten support (spec)

Status: **requested by the founder on 2026-12-12 ("add that support and release a new build") and implemented**
(`genai_otel/instrumentors/baseten_instrumentor.py`). Released in 1.49.0 with the Meta provider. **Run against the
live Model APIs on 2026-12-12** (section 9); what that found is fixed in 1.49.1.
Author date: 2026-12-12.

## 1. Problem

Baseten sells model inference in two forms, both OpenAI-compatible and both normally called with the `openai` client.
Before this change such a client was traced by the generic OpenAI instrumentor, so:

- every span said `gen_ai.system = "openai"`, and a reader could not tell Baseten spend from OpenAI spend;
- cost came from the shared price table by model name, which holds the **model maker's** rate. Baseten's rate is
  often different (GLM-5.3-Flash: $0.15 / $0.50 per 1M tokens on Baseten, $0.075 / $0.25 from Z.ai), and one model
  Baseten sells (`deepseek-ai/DeepSeek-V4-Flash-0731`) had no row at all;
- a dedicated deployment, which is billed for the time it runs, was given a per-token cost nobody is charged.

## 2. What we know, and what we do not

From Baseten's documentation and pricing page, read on 2026-12-12:

| Fact | Source |
|---|---|
| Model APIs: `https://inference.baseten.co/v1`, OpenAI-compatible chat completions, `Authorization: Bearer` | docs.baseten.co, Model APIs overview |
| Dedicated deployments: `https://model-<id>.api.baseten.co/environments/production/sync/v1`, also `/deployment/<id>/sync/v1` and named environments | docs.baseten.co |
| A stream carries `usage` only with `stream_options.include_usage` | docs.baseten.co |
| `prompt_tokens_details.cached_tokens` is **inside** `prompt_tokens` ("don't add it to the input total") | docs.baseten.co, pricing and limits |
| Reasoning text is in `reasoning_content`; reasoning tokens are counted in `completion_tokens` | docs.baseten.co |
| Model APIs bill per million input and output tokens, with a cached-input rate per model | baseten.co/pricing |
| Dedicated deployments bill per minute of GPU time; no per-token option is published | baseten.co/pricing |
| The model ids of 19 Model API models and their prices | docs (ids) and baseten.co/pricing (prices) |

Not known: how reasoning tokens are billed beyond "output" (no explicit statement was found; they are counted in
`completion_tokens`, so they are priced as output). The pricing page lists models by display name and the docs list
ids; the two were paired by name. Nothing here has been confirmed by a live call.

## 3. Routes

### 3.1 `openai` client on a Baseten host (in scope)

`BasetenInstrumentor` subclasses `OpenAIInstrumentor`, as `MetaInstrumentor` does. It registers two base-URL claims,
`inference.baseten.co` and `.api.baseten.co`, for sync and async clients, so the generic OpenAI instrumentor skips
those clients and one span is emitted per call. Everything the OpenAI instrumentor does is inherited: chat
completions, embeddings, streaming, tool calls, content capture rules, reasoning and cached-token counts.

- `gen_ai.system = "baseten"`, span names `baseten.chat.completion` and so on.
- `api.baseten.co` (the management API) and `app.baseten.co` are not claimed: only `inference.` and a subdomain of
  `api.baseten.co` are.
- The Decisions protocol and the OpenAI audio routes are not wrapped; Baseten serves neither there.

### 3.2 Not traced as a Baseten model call

Stated plainly so nobody assumes otherwise:

- **Plain HTTP** (`httpx`, `requests`, `urllib`). No instrumentor sees a model call there. The optional HTTP
  instrumentation records a generic `api.call.post` span for `httpx` only, with no model, tokens or cost.
- **`/predict`** on a deployment and Baseten's performance client: the body is the model owner's own JSON.
- **A Frontier Gateway on a custom domain**: the host is not Baseten's, so the client stays with the OpenAI
  instrumentor and reads `openai`. Without a custom domain the gateway uses `inference.baseten.co` and is covered.
- **The Anthropic-compatible Messages route** through the `anthropic` client: traced by the Anthropic instrumentor,
  as `anthropic`.

## 4. Cost

### 4.1 Model APIs: Baseten's own rate

The price table is keyed by model name, and for a model sold by several hosts it holds the model maker's rate. A host
with its own rate now stores it as `"<provider>/<model id>"`. `ProviderPricing` (in `cost_calculator.py`) is a view of
the calculator that looks up `baseten/<model id>` first (exact, case-insensitive) and otherwise falls back to the
shared lookup. `BasetenInstrumentor.cost_calculator` returns that view; no other instrumentor is affected.

- 19 rows `baseten/<model id>` were added, each stamped in `prices_checked` with 2026-12-12.
- A model with no Baseten row falls back to the shared row for its name, which may be another host's rate
  (`pricing_source` still says `table`). A model the table does not have is `unpriced`: tokens, no cost.
- An operator overrides a Baseten price with a custom-pricing row named `baseten/<model id>`. A custom row under the
  bare model id does not win over a built-in `baseten/` row.
- The LiteLLM model string for Baseten is also `baseten/<model id>`, so those calls find the same rows.

### 4.2 Cached prompt tokens

Baseten counts cached tokens inside `prompt_tokens`. The cached part is billed at the cached rate and only the rest
at the input rate. Where a model has no cached rate (`openai/gpt-oss-120b`), cached tokens are billed as ordinary
input. The span's `gen_ai.usage.prompt_tokens` is unchanged: it is still the full count.

In 1.49.0 the Baseten price view did this (`cached_in_prompt=True`). Since 1.49.1 the calculator does it for every
provider whose usage does not carry `prompt_tokens_excludes_cache`, and the view's parameter is ignored.

### 4.3 Dedicated deployments: no token cost

A dedicated deployment is billed per minute of GPU time. The SDK cannot see that bill, and a per-token price for the
same model name would be a spend nobody is charged. `BaseInstrumentor._token_cost_applies(span)` is a new hook
(True by default); `BasetenInstrumentor` returns False when `server.address` ends with `.api.baseten.co`. Such a span
has token counts, **no** `gen_ai.usage.cost.*` amount, and `gen_ai.usage.cost.pricing_source = "unpriced"`.

1.49.0 applied this only to the sync client: the async wrapper set no `server.address`, so an async call to a
dedicated deployment was priced by the token when its model name matched a row. Fixed in 1.49.1, where async spans
carry `server.address`, `server.port` and `gen_ai.provider.name` like sync ones.

## 5. Attributes

No attribute is renamed or removed. A Baseten call that used to read `gen_ai.system = "openai"` now reads
`"baseten"`, and its span name starts with `baseten.` instead of `openai.`. A reader that filters on
`gen_ai.system = "openai"` stops seeing Baseten calls, which is the point.

## 6. Shared-code changes

- `OpenAIInstrumentor._wrap_inits` (moved from `MetaInstrumentor`, unchanged): wraps client constructors once.
- `BaseInstrumentor._token_cost_applies` and its two call sites (non-streamed and streamed pricing).
- `ProviderPricing` in `cost_calculator.py`.

## 7. Tests

`tests/instrumentors/test_baseten_instrumentor.py`, the real `openai` client over an httpx mock transport: claims
(both hosts, sync and async, management host not claimed), the generic instrumentor leaving Baseten clients alone,
chat, Baseten's rate, cached tokens billed once, fallback to the shared table, unknown model unpriced, missing
usage, tool call, content capture off, stream with the usage chunk, async, error, dedicated deployment (chat,
stream, embeddings) with no cost, `instrument()` idempotent, the price view, and every `baseten/` row.

## 8. Docs

README provider list and count, `docs/guides/llm-providers.md` (table row and section), `docs/index.md` count,
`examples/baseten/example.py`, `sample.env`, CHANGELOG.

## 9. Live verification (done 2026-12-12, on the founder's go)

Six calls to the Model APIs on `zai-org/GLM-5.3-Flash`: chat, stream with usage, tool call, a reasoning call, an
unknown model, and the async client. A seventh request was refused with 429 (the account's shared limit) and
retried. Spend: about 300 tokens in all, well under one US cent.

What held: every call gave one `baseten.chat.completion` span with `gen_ai.system = "baseten"`; the `model` echoed
is the request's id; cost was Baseten's rate (20 input and 7 output tokens recorded as $0.0000065); reasoning is in
`reasoning_content` and counted inside `completion_tokens`; the tool call was recorded.

What differed from the documentation, with the fix or test in 1.49.1:

| Found live | Effect | In 1.49.1 |
|---|---|---|
| The async span had no `server.address`, `server.port` or `gen_ai.provider.name` | An async dedicated deployment was priced by the token (section 4.3) | Fixed in the shared async wrapper; four tests |
| A tool-call answer has `content: null` | A warning from the OpenTelemetry SDK on every such call with content capture on | Fixed; test |
| With `stream_options.include_usage`, every chunk carries a running `usage`, and the last chunk has no choices | None: tokens were counted once, from the last chunk | Test from the recorded chunks |
| `usage` carries the full OpenAI detail blocks (`prompt_tokens_details.cached_tokens`, `cache_write_tokens`, `completion_tokens_details.reasoning_tokens`) | Confirms cached tokens are reported the OpenAI way | Test from the recorded usage |
| An unknown model answers 404 with a plain string body, not an `error` object | None: the span is marked as an error | Test |
| `chat_template_kwargs.enable_thinking = false` did not stop this model reasoning | None for the SDK | Not covered |

Not exercised live: a call that hits the prompt cache (needs a long repeated prompt), a stream without
`include_usage`, embeddings, and a dedicated deployment (none exists on the account).

## 10. Known limits

- The stream finalizer does not emit reasoning or cached-token attributes, the response model or the finish
  reason for any OpenAI-compatible stream (seen live). Streamed cost is right: it is priced from the same usage.
- Baseten's five embedding-style or unnamed models on the pricing page (`bison-1`, `groundhog-1`, `mammoth-1`,
  `elephant-1`, `joey-1`) have no API id in the docs and no output price, so they have no row.
