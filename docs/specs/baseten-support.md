# Baseten support (spec)

Status: **requested by the founder on 2026-12-12 ("add that support and release a new build") and implemented**
(`genai_otel/instrumentors/baseten_instrumentor.py`). **Not yet run against the live service** (section 9).
Author date: 2026-12-12. Target: the next minor release after 1.48.2, together with the Meta provider.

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

Baseten counts cached tokens inside `prompt_tokens`. The view bills the cached part at the cached rate and only the
rest at the input rate (`cached_in_prompt=True`). Where a model has no cached rate (`openai/gpt-oss-120b`), cached
tokens are billed as ordinary input. The span's `gen_ai.usage.prompt_tokens` is unchanged: it is still the full count.

### 4.3 Dedicated deployments: no token cost

A dedicated deployment is billed per minute of GPU time. The SDK cannot see that bill, and a per-token price for the
same model name would be a spend nobody is charged. `BaseInstrumentor._token_cost_applies(span)` is a new hook
(True by default); `BasetenInstrumentor` returns False when `server.address` ends with `.api.baseten.co`. Such a span
has token counts, **no** `gen_ai.usage.cost.*` amount, and `gen_ai.usage.cost.pricing_source = "unpriced"`.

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

## 9. Live verification (not done; needs the founder's explicit go)

No call has been made to Baseten for this work. The test bodies follow the documented shapes, and the mechanism that
claims a client by its host is the one verified live for Meta on 2026-12-06. A short check (six small calls on the
cheapest model: chat, stream with usage, tool call, a thinking call, an error, async; well under one US cent) would
confirm the usage fields, the `model` value Baseten echoes, and the error body. If it finds a difference, a patch
release follows.

## 10. Known limits

- The shared chat cost formula adds the cache-read cost on top of the full prompt cost. That is right for
  Anthropic-shaped usage (cached tokens outside the input count) and overstates OpenAI-shaped usage, where cached
  tokens are inside `prompt_tokens` (OpenAI, Meta and others, whenever a row has a cache-read price). Baseten calls
  are correct because the price view handles it; the shared formula is unchanged here and is a separate fix.
- The stream finalizer does not emit reasoning or cached-token attributes for any OpenAI-compatible stream.
- Baseten's five embedding-style or unnamed models on the pricing page (`bison-1`, `groundhog-1`, `mammoth-1`,
  `elephant-1`, `joey-1`) have no API id in the docs and no output price, so they have no row.
