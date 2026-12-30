# Semantic Conventions

TraceVerde follows OpenTelemetry semantic conventions for GenAI with additional custom attributes.

## Span Attributes

### GenAI Core (OTel Standard)

| Attribute | Type | Description |
|-----------|------|-------------|
| `gen_ai.system` | string | Provider name (e.g., "openai", "anthropic") |
| `gen_ai.request.model` | string | Requested model identifier |
| `gen_ai.response.model` | string | Actual model used in response |
| `gen_ai.request.type` | string | Call type ("chat", "embedding", "completion") |
| `gen_ai.usage.input_tokens` | int | Input token count |
| `gen_ai.usage.output_tokens` | int | Output token count |
| `gen_ai.usage.total_tokens` | int | Total token count |
| `gen_ai.usage.cache_read.input_tokens` | int | Prompt-cache hits (Anthropic `cache_read_input_tokens`, OpenAI `prompt_tokens_details.cached_tokens`). Included in `gen_ai.usage.input_tokens`. |
| `gen_ai.usage.cache_write.input_tokens` | int | Prompt-cache writes (Anthropic `cache_creation_input_tokens`). Current spelling: [semantic-conventions-genai#440](https://github.com/open-telemetry/semantic-conventions-genai/pull/440) renamed `cache_creation` to `cache_write`. |
| `gen_ai.usage.cache_creation.input_tokens` | int | Superseded spelling of the row above. Emitted alongside it only under `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai/dup` (the default). |
| `gen_ai.usage.reasoning.output_tokens` | int | Reasoning tokens (OpenAI o1/o3-style `completion_tokens_details.reasoning_tokens`). Included in `gen_ai.usage.output_tokens`. |
| `server.address` | string | Host of the model endpoint, derived from the SDK client's base URL. Omitted when the SDK exposes no base URL -- absent means "endpoint unknown", never a guessed vendor host. |
| `server.port` | int | Port of the model endpoint. Explicit port when the base URL carries one, otherwise the scheme default. |
| `gen_ai.usage.{text,image,audio}.input_tokens` | int | Per-modality input tokens ([semantic-conventions-genai#440](https://github.com/open-telemetry/semantic-conventions-genai/pull/440)). A **subset** of `gen_ai.usage.input_tokens` -- do not sum alongside it. Absent when the provider reports no breakdown. |
| `gen_ai.usage.{text,image,audio}.output_tokens` | int | Per-modality output tokens; subset of `gen_ai.usage.output_tokens`. |
| `gen_ai.usage.{text,image,audio}.cache_read.input_tokens` | int | Per-modality prompt-cache hits. |
| `gen_ai.response.finish_reasons` | string[] | Finish reasons as an array (registry spelling). |
| `gen_ai.response.finish_reason` | string | Superseded singular form, emitted alongside the array under `gen_ai/dup`. |
| `gen_ai.embeddings.dimension.count` | int | Requested embedding dimensions (registry spelling; supersedes `gen_ai.request.dimensions`). |
| `gen_ai.request.encoding_formats` | string[] | Requested encoding formats as an array (registry spelling; supersedes the singular `gen_ai.request.encoding_format`). |
| `gen_ai.request.seed` | int | Sampling seed, when the caller passed one. |
| `gen_ai.request.stream` | bool | Whether the caller requested streaming. |
| `gen_ai.request.top_k` | int | Top-k sampling parameter, when passed. |
| `gen_ai.request.choice.count` | int | Number of completions requested (`n`, or Google's `candidate_count`). |
| `gen_ai.output.type` | string | `json` or `text`, derived from the caller's `response_format`. |

| Attribute | Type | Description |
|---|---|---|
| `gen_ai.agent.token_budget` | int | Cumulative token cap configured for the invocation ([semantic-conventions-genai#425](https://github.com/open-telemetry/semantic-conventions-genai/issues/425)). |
| `gen_ai.agent.token_budget.consumed` | int | Tokens actually consumed across the invocation's inference calls. |
| `gen_ai.agent.iteration_budget` | int | Configured iteration / turn / recursion limit. |
| `gen_ai.agent.iteration_budget.consumed` | int | Inference calls completed during the invocation. |
| `gen_ai.latency.time_in_queue` | float | Scheduler queue wait, seconds (self-hosted engines). |
| `gen_ai.latency.time_to_first_token` | float | TTFT, seconds. |
| `gen_ai.latency.e2e` | float | End-to-end request latency, seconds. |
| `gen_ai.latency.time_in_model_prefill` | float | Prefill phase duration, seconds. |
| `gen_ai.latency.time_in_model_decode` | float | Decode phase duration, seconds. |
| `gen_ai.latency.time_in_model_inference` | float | Total on-engine inference duration, seconds. |
| `gen_ai.request.id` | string | Engine-assigned request id (vLLM / SGLang). |

!!! note "Engine latency keys are the de-facto vocabulary, not ours"
    `gen_ai.latency.*` is emitted verbatim as vLLM and SGLang define it, and as
    [semantic-conventions-genai#408](https://github.com/open-telemetry/semantic-conventions-genai/issues/408)
    proposes standardising. Running vLLM's own OTLP tracing alongside this
    library therefore yields one vocabulary rather than two to join. These keys
    are not yet in the registry.

!!! note "Agent budget consumption and threads"
    Consumption is accumulated in a context-local frame, so it survives head
    sampling that drops the child inference spans. A call made on a thread that
    does not carry the context (a bare `threading.Thread`) is not counted --
    consistent with tracing itself, which would also lose the parent/child span
    relationship for such a call.

!!! note "Request parameters are recorded only when the caller passes them"
    An absent `gen_ai.request.*` attribute means the application did not set that
    parameter. The library does not materialise provider defaults, which would
    report a `top_k` or `seed` the application never chose.

| Attribute | Type | Description |
|---|---|---|
| `gen_ai.usage.token_count_estimated` | bool | `true` when prompt/completion token counts came from a fallback estimate (e.g. multimodal Ollama responses lacking `prompt_eval_count`, or HuggingFace vision/audio pipelines that don't surface usage). Absent on spans whose tokens come from the provider response. |
| `gen_ai.usage.image_count` | int | Number of input images counted by the instrumentor for multimodal calls (vision pipelines). |
| `gen_ai.usage.audio_seconds` | float | Total input audio duration in seconds for ASR / audio pipelines. |
| `gen_ai.usage.audio_duration_seconds` | float | Canonical total input audio duration in seconds for speech-to-text and audio pipelines. |
| `gen_ai.operation.name` | string | Operation being performed (`chat`, `embeddings`) |

!!! note "Cost lives under `gen_ai.usage.cost.*`"

    Earlier revisions of this page listed `gen_ai.cost.amount` as the cost
    attribute. Cost is reported under
    [`gen_ai.usage.cost.total`](#cost-attributes) and its breakdown. Only the
    Hyperbolic instrumentor also emits `gen_ai.cost.amount`, for backwards
    compatibility with dashboards built against it; do not query it as a
    general cost attribute, because no other provider sets it.

### Embeddings

Emitted on embedding spans (`openai.embeddings`), which are the retrieval half
of a RAG trace.

| Attribute | Type | Description |
|-----------|------|-------------|
| `gen_ai.request.type` | string | `embedding` - the value cost lookup dispatches on |
| `gen_ai.request.input_count` | int | Number of texts in the request; a batch of chunks counts each one, pre-tokenised input counts as one |
| `gen_ai.request.dimensions` | int | Requested vector dimension, when the caller asked for one |
| `gen_ai.request.encoding_format` | string | Requested encoding format, when set |
| `gen_ai.response.embedding_count` | int | Number of vectors returned |
| `gen_ai.response.vector_size` | int | Dimension of the returned vectors |
| `embedding.model_name` | string | Embedding model; set only when content capture is enabled |
| `embedding.text` | string | The embedded text, truncated to `GENAI_CONTENT_MAX_LENGTH`; set only when content capture is enabled |
| `embedding.vector` | string | JSON-encoded vector; off unless `capture_embedding_vectors` is set, since vectors dominate span size |

Token usage and cost are recorded exactly as for chat, priced against the
`embeddings` table rather than the chat one.

### Retrieval quality

The `rag.*` attributes are additive to `retrieval.*` and `db.vector.*`. They
describe embedding provenance, score quality, corpus version, and downstream
context policy. `top_k` and result count remain `db.vector.top_k` and
`retrieval.document_count`; see the [retrieval quality guide](../guides/retrieval-quality.md).

`gen_ai.rag.context` is application-owned input for evaluation processors. The
library reads it when present but does not emit it automatically.

### Degradation events

Capability downgrades are recorded as a `gen_ai.degraded` span event rather
than an error. The event attributes are `gen_ai.degraded.component`,
`gen_ai.degraded.from`, `gen_ai.degraded.to`, `gen_ai.degraded.reason`, and
`gen_ai.degraded.recoverable`. The span status remains `OK` when the request
successfully completes through the degraded path.

### Cost Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `gen_ai.usage.cost.total` | float | Total cost in USD |
| `gen_ai.usage.cost.prompt` | float | Prompt token cost |
| `gen_ai.usage.cost.completion` | float | Completion token cost |
| `gen_ai.usage.cost.decision` | float | Decision-model cost, on decision spans only. Equal to `cost.total` there, so a reader can keep decision spend apart without reading the span kind |
| `gen_ai.usage.cost.pricing_source` | string | Where the price came from: `table`, `estimated` or `unpriced` (decision spans: `table` or `unpriced`, never `estimated`) |
| `gen_ai.request.model.deprecated` | bool | Set only when the provider has announced the model's retirement |
| `gen_ai.request.model.deprecation_note` | string | Retirement date and migration target |

!!! warning "Read `pricing_source` before summing cost"

    A `gen_ai.usage.cost.total` of `0.0` is ambiguous on its own — it means
    either "this call really was free" or "no price could be found for this
    model". Always read `pricing_source` alongside it:

    | Value | Meaning |
    |-------|---------|
    | `table` | Matched an entry in the shipped pricing file. Billable. |
    | `estimated` | No entry; price inferred from the parameter count in the model name via the local-model size tier. **Indicative only** — do not treat as a billable figure. |
    | `unpriced` | No price could be determined. `cost.total` will be `0.0` and must not be counted as free spend. |

    A dashboard that sums `cost.total` without filtering on `pricing_source`
    will silently under-report spend for every unpriced model.

### Decision Spans

Decision-model calls are OpenInference `DECISION` spans
(`openinference.span.kind = DECISION`). The full attribute table, and which attributes
need content capture, is in [Decision models](../guides/llm-providers.md#decision-models).

| Attribute | Type | Recorded |
|-----------|------|----------|
| `decision.system` | string | always: `openai`, `typesafe` or `custom` |
| `decision.provider` | string | recognised host, or `GENAI_DECISION_PROVIDER` |
| `decision.model_name`, `decision.request.model_name`, `decision.response.model_name` | string | always / when they differ |
| `decision.token_count.input`, `decision.token_count.output` | int | when reported |
| `genai.decision.protocol` | string | always: `openai_decisions`, `systemone`, `granite_adapter`, `manual` |
| `genai.decision.question_count`, `genai.decision.refusal_count` | int | always |
| `genai.decision.question.types` | string[] | always |
| `genai.decision.input.modalities` | string[] | always: `text`, `image`, `audio` |
| `genai.decision.input.audio_seconds` | double | WAV audio inputs |
| `genai.decision.option_count` | int | one-question calls |
| `genai.decision.question.names` | string[] | content capture on |
| `genai.decision.min_confidence` | double | content capture on |
| `genai.decision.choice` | string | content capture on, one-question calls |
| `genai.decision.confidence`, `.probability`, `.score`, `.margin` | double | content capture on, one-question calls |
| `evaluation.skipped_reason` | string | `decision_span` when the response detectors had no text to read |

### Streaming Latency

Emitted **only on streamed calls**. On a non-streamed call these attributes are
absent, not zero.

| Attribute | Type | Description |
|-----------|------|-------------|
| `gen_ai.server.time_to_first_token` | float | Seconds from request start to the first streamed chunk (TTFT) |
| `gen_ai.server.time_per_output_token` | float | Seconds per output token after the first (TPOT), `(duration - ttft) / max(output_tokens - 1, 1)` |
| `gen_ai.server.ttft` | float | Superseded spelling of TTFT, still emitted for consumers already reading it |
| `gen_ai.streaming.token_count` | int | Number of chunks yielded by the stream (chunks, not tokens) |
| `gen_ai.streaming.tpot_unavailable_reason` | string | Why TPOT was omitted; currently only `output_token_count_unavailable` |

!!! warning "An absent TTFT is not a zero"

    Span duration cannot substitute for TTFT: a fast-starting long answer and a
    slow-starting short one can share a duration. But a fabricated `0` is worse
    than nothing — it is indistinguishable from an instant first token and drags
    down every average it enters.

    So these attributes are omitted whenever they were not genuinely measured:

    - **Non-streamed calls** carry neither attribute.
    - **TPOT needs a real output-token count.** Some providers only send usage
      in the final chunk when asked. With OpenAI, for example, pass
      `stream_options={"include_usage": True}`; without it the span gets TTFT
      plus `gen_ai.streaming.tpot_unavailable_reason`, and no TPOT. The chunk
      count is *not* used as a stand-in — chunks are not tokens.
    - **Text-to-speech streams** report TTFT (time to first audio byte) and
      never TPOT, having no output tokens to divide by.

    Report a missing attribute as "not measured" rather than substituting zero.

### Agent Graph

Added to every span that carries `gen_ai.agent.name`, so OpenInference backends
(Arize AX, Phoenix) can draw the agent graph. Keys a span already carries are
kept. Disable with `GENAI_ENABLE_AGENT_GRAPH_ATTRIBUTES=false`.

| Attribute | Type | Description |
|-----------|------|-------------|
| `agent.name` | string | Agent name, copied from `gen_ai.agent.name` |
| `graph.node.id` | string | Graph node; the agent name, so repeat runs share one node |
| `graph.node.name` | string | Node label (OpenInference spelling) |
| `graph.node.display_name` | string | Node label (Arize AX spelling) |
| `graph.node.parent_id` | string | Node of the nearest enclosing agent; unset on a root agent |
| `openinference.span.kind` | string | `AGENT` |

LangGraph node spans (`langgraph.node.<name>`) carry:

| Attribute | Type | Description |
|-----------|------|-------------|
| `langgraph.node` | string | Node name |
| `langgraph.step` | int | Superstep the node ran in |
| `langgraph.triggers` | string[] | Channels that triggered the node |
| `langgraph.node.interrupted` | bool | Set when the node paused with `interrupt()` |
| `graph.node.id` | string | Node name (agent graph attributes enabled) |
| `metadata` | string | JSON `{"langgraph_node", "langgraph_step"}`, the OpenInference key Arize reads for LangGraph |
| `openinference.span.kind` | string | `CHAIN` (also on the graph run span, whose `graph.node.id` is the graph name) |

### Session Tracking

| Attribute | Type | Description |
|-----------|------|-------------|
| `session.id` | string | Session identifier; groups a conversation's traces into one session |
| `gen_ai.conversation.id` | string | Same value as `session.id` (OTel GenAI spelling) |
| `user.id` | string | User identifier |

Every span gets these from the enclosing `genai_otel.session()` block, or else from
its parent span, so a session resolved on a framework span reaches every span
beneath it. A span that already carries a key keeps it. Disable with
`GENAI_ENABLE_SESSION_PROPAGATION=false`.

Between services the ids can travel as W3C baggage under the same keys, when the
caller sets `GENAI_SESSION_BAGGAGE_KEYS` and the callee `GENAI_SESSION_BAGGAGE_ACCEPT`.

### Resource Attributes

Every resource attribute is a name from the OpenTelemetry registry. They
identify *where* a span came from, which is what makes it possible to separate
traffic per host and per instance when several copies of an application run at
once.

| Attribute | Description |
|-----------|-------------|
| `service.name` | Service name |
| `service.instance.id` | Instance identifier. Taken from `OTEL_SERVICE_INSTANCE_ID` when set, otherwise generated - see [Host and Instance Identity](../getting-started/configuration.md#host-and-instance-identity) |
| `deployment.environment.name` | Environment name |
| `telemetry.distro.name` | `"genai-otel-instrument"` |
| `telemetry.distro.version` | Package version |
| `host.name` | Hostname of the machine |
| `host.arch` | CPU architecture |
| `host.ip` | Non-loopback IP addresses of the host (array) |
| `os.type` / `os.version` | Operating system |
| `process.pid` / `process.parent_pid` | Process identifiers |
| `process.command` | Program that was started |
| `process.command_line` | Full startup command line |
| `process.command_args` | Startup arguments (array) |
| `process.executable.name` / `process.executable.path` | Interpreter location |
| `process.owner` | User the process runs as (requires `psutil`) |
| `process.runtime.name` / `.version` / `.description` | Python runtime |

The `host.*`, `os.*` and `process.*` groups come from the OpenTelemetry SDK's
own detectors. This library enables `host` and `os` by default via
`OTEL_EXPERIMENTAL_RESOURCE_DETECTORS`; `process` is opt-in (add it to that
variable). `host.ip` has no upstream detector and is resolved by the library
only when `GENAI_OTEL_RESOURCE_HOST_IP=true`.

!!! warning "Credential values in `process.command_args` are redacted"
    A value following a flag whose name looks like a credential
    (`--password`, `--api-key`, `--token`, `--client-secret`, ...) is replaced
    with `***REDACTED***`, in both the `--flag value` and `--flag=value` forms,
    as are `name=value` pairs and `scheme://user:password@host` URLs. This has
    to happen in the SDK: `process.command_args` is an array, so a flag and its
    value become separate elements and no downstream `name=value` rule can
    reconnect them. Redaction is pattern-based and cannot catch a credential
    passed under an unrecognised flag name - see
    [Host and Instance Identity](../getting-started/configuration.md#host-and-instance-identity)
    for how to drop the process detector entirely.

**Superseded spellings**, still emitted alongside the current names for the same
reason the GenAI token attributes are dual-emitted, and removed at 2.0:

| Superseded | Current |
|------------|---------|
| `environment` | `deployment.environment.name` |
| `telemetry.auto.name` | `telemetry.distro.name` |
| `telemetry.auto.version` | `telemetry.distro.version` |

## Metrics

### GenAI Metrics

| Metric | Type | Unit | Description |
|--------|------|------|-------------|
| `gen_ai.requests` | Counter | requests | Request count by provider/model |
| `gen_ai.client.token.usage` | Counter | tokens | Token usage, labelled `token_type` (`prompt`/`completion`). No longer defined by the conventions; see [Token usage metrics](#token-usage-metrics) |
| `gen_ai.client.operation.duration` | Histogram | seconds | Request latency |
| `gen_ai.cost` | Counter | USD | Estimated costs |
| `gen_ai.errors` | Counter | errors | Error count by type |
| `gen_ai.server.time_to_first_token` | Histogram | seconds | TTFT, recorded on streamed calls only |
| `gen_ai.server.time_per_output_token` | Histogram | seconds | TPOT, recorded when the output-token count is known |
| `gen_ai.server.ttft` | Histogram | seconds | Superseded spelling of TTFT |
| `gen_ai.server.tbt` | Histogram | seconds | Time between streamed chunks: one sample per stream, its mean gap. With `GENAI_METRICS_PROFILE=full`, one sample per gap |

### Token Usage Metrics

[semantic-conventions-genai#374](https://github.com/open-telemetry/semantic-conventions-genai/pull/374)
replaced the `gen_ai.client.token.usage` histogram and its `gen_ai.token.type` attribute with
these instruments. They are recorded for every inference call whose provider reported usage.

| Metric | Type | Unit | Records |
|--------|------|------|---------|
| `gen_ai.client.inference.usage.input_tokens` | Counter | `{token}` | Input tokens, cached ones included |
| `gen_ai.client.inference.usage.output_tokens` | Counter | `{token}` | Output tokens, reasoning ones included |
| `gen_ai.client.inference.usage.cache_read.input_tokens` | Counter | `{token}` | Input tokens served from the provider's cache. Part of `input_tokens` |
| `gen_ai.client.inference.usage.cache_write.input_tokens` | Counter | `{token}` | Input tokens written to the provider's cache. Part of `input_tokens` |
| `gen_ai.client.inference.usage.reasoning.output_tokens` | Counter | `{token}` | Output tokens spent on reasoning. Part of `output_tokens` |
| `gen_ai.client.inference.operation.input_tokens` | Histogram | `{token}` | One call's input tokens |
| `gen_ai.client.inference.operation.output_tokens` | Histogram | `{token}` | One call's output tokens |

Attributes, each only when the span has it: `gen_ai.operation.name`, `gen_ai.provider.name`
(read from `gen_ai.system` when only that is set), `gen_ai.request.model`, `gen_ai.response.model`,
`server.address`, `server.port`. The counters also carry `gen_ai.token.modality`; the histograms do
not, because percentiles taken per modality do not add up to a call.

- **Modality.** Where the provider breaks usage down (`text`, `image`, `audio`), each part is counted
  under its modality and whatever the breakdown leaves over is counted under `unknown`, so the
  modalities of one counter always add up to its total. Usage with no breakdown is all `unknown`.
- **Zero and missing counts record nothing on the counters**, as
  [semantic-conventions-genai#602](https://github.com/open-telemetry/semantic-conventions-genai/pull/602)
  proposes: a call with no cache activity adds no `cache_read` point. The histograms record one value per
  call whenever usage was reported, zero included.
- **Agent runs.** When a framework span (an agent, crew, graph or workflow run) is the one that
  accounts a run's tokens, they are added to the counters but not to the histograms: a run's total is
  not the size of any one model call.
- **Cached input is counted as input.** Anthropic reports `input_tokens` without its cache reads and
  writes; the input counter adds them back so that the cache counters stay subsets of it. The
  `gen_ai.usage.input_tokens` span attribute is unchanged.
- **Not recorded:** embeddings calls (the conventions are to give them their own instrument), token
  counts this library estimated because the provider returned none (they stay on the span, marked
  `gen_ai.usage.token_count_estimated`, and on `gen_ai.client.token.usage`), and failed calls.

`gen_ai.client.token.usage` is still recorded alongside these with its existing `token_type`
label, so dashboards built on it keep working. It is removed at 2.0.

### GPU Metrics

See [GPU Metrics Guide](../guides/gpu-metrics.md) for the complete list.

### Evaluation Metrics

See [Evaluation Guide](../guides/evaluation.md) for detector-specific metrics.

### Evaluation Runtime Attributes

Written on a span by the evaluation runtime, whichever detectors are enabled.

| Attribute | Type | Description |
|-----------|------|-------------|
| `evaluation.completed` | boolean | The detectors ran for this span |
| `evaluation.skipped` | string | Why they did not: `overloaded` (the queue was full) or `shutdown` (the process was exiting) |
| `evaluation.truncated` | boolean | Detectors read only part of the prompt or response |
| `evaluation.prompt.length` | int | Characters in the prompt, when it was cut |
| `evaluation.prompt.analyzed_length` | int | Characters of it the detectors read |
| `evaluation.response.length` | int | Characters in the response, when it was cut |
| `evaluation.response.analyzed_length` | int | Characters of it the detectors read |
| `evaluation.pii.prompt.pattern_analyzed_length` | int | Characters the PII patterns covered |
| `evaluation.pii.prompt.model_analyzed_length` | int | Characters the PII entity model read |
| `evaluation.<detector>.prompt.analyzed_length` | int | Characters read by `prompt_injection`, `restricted_topics` or `bias` when it has a block policy: the whole prompt |

### A2A (Agent2Agent)

`a2a.*` keys follow the OpenTelemetry A2A conventions (development status); the part and
artifact counts are genai_otel additions. `a2a.protocol.binding` is **provisional** while
OpenTelemetry settles how to record the binding. Content rules and error mapping:
[A2A](../guides/multi-agent-frameworks.md#a2a-agent2agent).

| Attribute | Type | Notes |
|---|---|---|
| `a2a.method.name` | string | `SendMessage`, `SendStreamingMessage`, `GetTask`, ... |
| `a2a.protocol.version`, `a2a.protocol.binding` (provisional), `a2a.tenant` | string | binding is `jsonrpc`, `grpc` or `http_json` |
| `a2a.message.id`, `a2a.message.reference_task_ids`, `a2a.task.id`, `a2a.task.state` | string / string[] | state is lower-case, e.g. `input_required` |
| `a2a.message.{text,file,data}_part_count`, `a2a.response.{text,file,data}_part_count`, `a2a.artifact.count`, `a2a.agent.skill_count` | int | counts only (genai_otel) |
| `a2a.message.file_media_types`, `a2a.response.file_media_types` | string[] | media types of file parts; never their bytes, URLs or names |
| `a2a.message.text`, `a2a.message.data`, `a2a.response.text`, `a2a.response.data`, `a2a.agent.skill_names` | string / string[] | only with content capture on |

Also set: `gen_ai.conversation.id` (the A2A `contextId`), `gen_ai.agent.name` / `.description` /
`.version` (from the Agent Card), `gen_ai.operation.name=invoke_agent` (client spans),
`error.type`, `server.address`, `server.port`.

### A2UI (Agent-to-UI)

OpenTelemetry has no convention for A2UI, and the protocol defines no telemetry, so every
`a2ui.*` key is a **provisional genai_otel addition** that may be renamed if a convention
settles on other names. They appear on A2A spans that carry A2UI parts and on the
`a2ui.parse_response`, `a2ui.parse_stream` and `a2ui.process {type}` spans. Content rules:
[A2UI](../guides/multi-agent-frameworks.md#a2ui-agent-to-ui).

| Attribute | Type | Notes |
|---|---|---|
| `a2ui.protocol.version` | string | `1.0`, `0.9` or `0.8`; left off when the operation saw more than one |
| `a2ui.agent_message.count`, `a2ui.renderer_message.count` | int | Messages the agent sent to the renderer, and the renderer sent to the agent |
| `a2ui.message.types` | string[] | Sorted distinct types: `create_surface`, `update_components`, `update_data_model`, `delete_surface`, `call_renderer_function`, `agent_function_response`, `action`, `call_agent_function`, `renderer_function_response`, `error` |
| `a2ui.surface.id`, `a2ui.surface.count` | string / int | The surface when single; the distinct count |
| `a2ui.catalog.id`, `a2ui.catalog.ids` | string / string[] | The catalog when single; every catalog referenced |
| `a2ui.component.count` | int | Components in `createSurface` and `updateComponents` messages |
| `a2ui.renderer.supported_catalog_ids` | string[] | From the renderer's capabilities metadata |
| `a2ui.action.name`, `a2ui.function.name` | string | The user action's name, or the function called, when single |
| `a2ui.error.codes`, `a2ui.error.count` | string[] / int | Renderer and function error codes (`VALIDATION_FAILED`, `UNALLOWED_PARENT`, `EXECUTION_ERROR`, ...) and how many |
| `a2ui.validation.outcome` | string | `valid` or `invalid`, from agent-side parsing |
| `a2ui.extension.active` | bool | The A2UI A2A extension URI was among the call's extensions (set only when true) |
| `a2ui.messages`, `a2ui.data_model`, `a2ui.action.context`, `a2ui.error.paths`, `a2ui.error.messages`, `a2ui.component.types` | string / string[] | only with content capture on; media URLs inside components are never recorded |

Each renderer error or function error is also a span event `a2ui.error` with
`a2ui.error.code` and `a2ui.surface.id`. `error.type` is reused for a parse or validation
failure.

### Object storage (S3 API and SeaweedFS)

| Attribute | Notes |
|---|---|
| `db.system` | `s3` on S3 API spans (unchanged) |
| `db.system.name` | `seaweedfs` on S3 spans to a declared SeaweedFS endpoint, and on Filer spans (custom value; the registry has none) |
| `server.address`, `server.port` | Host and port of the endpoint (credentials, path and query never recorded) |
| `aws.s3.bucket`, `aws.s3.key` | Standard names, added next to the legacy `s3.bucket` / `s3.object` (both emitted; the legacy names are deprecated) |
| `aws.request_id` | From the `x-amz-request-id` response header |
| `db.operation.name`, `http.request.method`, `http.response.status_code` | Filer spans (`seaweedfs.filer.<operation>`) |
| `url.path.prefix` | First N path segments only (default 2) |
| `seaweedfs.request.size`, `seaweedfs.response.size` | Bytes, from `Content-Length` when stated |

### Multimodal Content-Part Attributes (v1.0.0)

Emitted only when `GENAI_OTEL_MEDIA_CAPTURE_MODE` is set to `reference_only` or `full`.
Default behaviour (`off`) emits nothing additional.

| Attribute | Type | Notes |
|---|---|---|
| `gen_ai.prompt.{n}.role` | string | `user`, `system`, `assistant`, `tool` |
| `gen_ai.prompt.{n}.content.{m}.type` | enum | `text` \| `image` \| `audio` \| `video` \| `document` |
| `gen_ai.prompt.{n}.content.{m}.text` | string | text parts only |
| `gen_ai.prompt.{n}.content.{m}.media_uri` | string | URI returned by the configured store |
| `gen_ai.prompt.{n}.content.{m}.media_mime_type` | string | e.g. `image/png` |
| `gen_ai.prompt.{n}.content.{m}.media_byte_size` | int | size of the captured payload |
| `gen_ai.prompt.{n}.content.{m}.media_source` | enum | `inline_offloaded` \| `external_url` \| `reference_only` |
| `gen_ai.completion.{n}.*` | — | mirror namespace for generated content |

### Message events

With content capture on, a chat span carries one `gen_ai.prompt.{n}` event per message that was sent and one
`gen_ai.completion.{n}` event per answer. A streamed answer is recorded when the stream ends, also when the caller
leaves it early. A key without a value is left out.

| Event attribute | Meaning |
|---|---|
| `gen_ai.prompt.role` / `gen_ai.completion.role` | `system`, `user`, `assistant`, `tool`; `unknown` when the message names none |
| `….content` | The text. An image, audio or document part is written as `[image_url]`, never as its bytes |
| `….tool_calls` | JSON list of `{"id", "name", "arguments"}`: the calls the assistant made |
| `gen_ai.prompt.tool_call_id`, `gen_ai.prompt.name` | Which call a tool result answers, and the tool's name |
| `….reasoning` | Reasoning the provider returned apart from the answer (`reasoning_content`, thinking blocks, reasoning summaries); `[redacted]` when it is encrypted |

The system prompt is a numbered message, except for the Responses API, where `instructions` are the event
`gen_ai.prompt.system`. Several tool results in one Anthropic message are several events.

Each text is cut at `GENAI_CONTENT_MAX_LENGTH`, which is **200 characters** unless you set it. OpenTelemetry keeps
the newest 128 events of a span: for longer conversations set `OTEL_SPAN_EVENT_COUNT_LIMIT`, or the oldest messages,
the system prompt among them, are dropped.

| Attribute | Type | Description |
|---|---|---|
| `gen_ai.media.stripped_reason` | enum | `size_exceeded`, `modality_not_allowed`, `redactor_error`, `upload_error` |

Not yet part of upstream OTel GenAI semconv. See
[open-telemetry/semantic-conventions#3672](https://github.com/open-telemetry/semantic-conventions/issues/3672) for the upstream contribution.
