"""Meta API (Muse) and Llama API instrumentation.

The OpenAI-compatible tests drive the real ``openai`` client over an httpx mock
transport, with response bodies copied from live Meta API calls made on
2026-12-06 (spec section 12). The ``llama-api-client`` tests use objects shaped
like that package's response types (0.6.0); its live behaviour is unverified.
"""

import json
import sys
import types
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from genai_otel.config import OTelConfig
from genai_otel.instrumentors import base as base_module
from genai_otel.instrumentors import openai_instrumentor as openai_module
from genai_otel.instrumentors.base import find_base_url_claim, register_base_url_claim
from genai_otel.instrumentors.meta_instrumentor import META_HOSTS, MetaInstrumentor

# --------------------------------------------------------------- live shapes
USAGE = {
    "completion_tokens": 248,
    "prompt_tokens": 23,
    "total_tokens": 271,
    "completion_tokens_details": {"reasoning_tokens": 238},
    "prompt_tokens_details": {"cached_tokens": 0},
}
CHAT_BODY = {
    "id": "chatcmpl-01a247d9-a336-71b7-b1cb-75d8b9cbf7f8",
    "choices": [
        {
            "finish_reason": "stop",
            "index": 0,
            "message": {"content": "blue", "refusal": None, "role": "assistant"},
            "logprobs": None,
        }
    ],
    "created": 1796501775,
    "model": "muse-ember-1.0",
    "service_tier": "default",
    "object": "chat.completion",
    "usage": USAGE,
}
TOOL_BODY = {
    "id": "chatcmpl-01a247d9-df15-7694-8a29-4c554e9774f1",
    "choices": [
        {
            "finish_reason": "tool_calls",
            "index": 0,
            "message": {
                "content": "Calling get_weather for Pune now.",
                "refusal": None,
                "tool_calls": [
                    {
                        "id": "call_c025c22b",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Pune"}'},
                    }
                ],
                "role": "assistant",
            },
            "logprobs": None,
        }
    ],
    "created": 1796501790,
    "model": "muse-ember-1.0",
    "object": "chat.completion",
    "usage": {
        "completion_tokens": 231,
        "prompt_tokens": 486,
        "total_tokens": 717,
        "completion_tokens_details": {"reasoning_tokens": 167},
        "prompt_tokens_details": {"cached_tokens": 0},
    },
}
STREAM_EVENTS = [
    {
        "id": "chatcmpl-s",
        "choices": [
            {"delta": {"content": "blue", "role": "assistant"}, "finish_reason": None, "index": 0}
        ],
        "created": 1796501776,
        "model": "muse-ember-1.0",
        "object": "chat.completion.chunk",
    },
    {
        "id": "chatcmpl-s",
        "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}],
        "created": 1796501776,
        "model": "muse-ember-1.0",
        "object": "chat.completion.chunk",
        "usage": {
            "completion_tokens": 142,
            "prompt_tokens": 23,
            "total_tokens": 165,
            "completion_tokens_details": {"reasoning_tokens": 132},
            "prompt_tokens_details": {"cached_tokens": 0},
        },
    },
]
RESPONSES_BODY = {
    "id": "resp_6b147113c3969abc2ef9426a",
    "object": "response",
    "created_at": 1796501779.0,
    "status": "completed",
    "model": "muse-ember-1.0",
    "output": [
        {"type": "reasoning", "id": "rs_1", "summary": [], "status": "completed"},
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "green", "annotations": []}],
        },
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {
        "input_tokens": 18,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 146,
        "output_tokens_details": {"reasoning_tokens": 136},
        "total_tokens": 164,
    },
}


# ------------------------------------------------------------------ fixtures
@pytest.fixture
def claims():
    """Isolate the process-wide base_url claim registry."""
    saved = dict(base_module._BASE_URL_CLAIMS)
    saved_async = set(base_module._ASYNC_BASE_URL_CLAIMS)
    base_module._BASE_URL_CLAIMS.clear()
    base_module._ASYNC_BASE_URL_CLAIMS.clear()
    for host in META_HOSTS:
        register_base_url_claim(host, "meta", covers_async=True)
    yield
    base_module._BASE_URL_CLAIMS.clear()
    base_module._BASE_URL_CLAIMS.update(saved)
    base_module._ASYNC_BASE_URL_CLAIMS.clear()
    base_module._ASYNC_BASE_URL_CLAIMS.update(saved_async)


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    monkeypatch.setattr(openai_module.trace, "get_tracer", lambda *a, **k: tracer)
    yield exporter, tracer


def _instrumentor(tracer, capture=True):
    inst = MetaInstrumentor()
    inst.config = OTelConfig(enable_content_capture=capture)
    inst.tracer = tracer
    inst._instrumented = True  # what instrument() sets; the wrappers pass through without it
    return inst


def _client(handler, async_client=False, base_url="https://api.meta.ai/v1"):
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    if async_client:
        return openai.AsyncOpenAI(
            api_key="test",
            base_url=base_url,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
    return openai.OpenAI(
        api_key="test",
        base_url=base_url,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _json_handler(body, seen=None):
    httpx = pytest.importorskip("httpx")

    def handler(request):
        if seen is not None:
            seen.append((request.url.path, json.loads(request.content or b"{}")))
        return httpx.Response(200, json=body)

    return handler


def _attrs(exporter):
    finished = exporter.get_finished_spans()
    assert len(finished) == 1, [s.name for s in finished]
    return finished[0].name, dict(finished[0].attributes)


# ------------------------------------------------------------------ claims
def test_meta_hosts_are_claimed_for_sync_and_async_clients(claims):
    assert find_base_url_claim("https://api.meta.ai/v1") == "meta"
    assert find_base_url_claim("https://api.llama.com/compat/v1/") == "meta"
    assert find_base_url_claim("https://api.meta.ai/v1", async_client=True) == "meta"
    assert find_base_url_claim("https://api.openai.com/v1") is None


def test_a_sync_only_claim_does_not_hide_async_clients(claims):
    register_base_url_claim("openrouter.ai", "openrouter")
    assert find_base_url_claim("https://openrouter.ai/api/v1") == "openrouter"
    assert find_base_url_claim("https://openrouter.ai/api/v1", async_client=True) is None


def test_is_meta_client(claims):
    assert MetaInstrumentor.is_meta_client(SimpleNamespace(base_url="https://api.meta.ai/v1"))
    assert MetaInstrumentor.is_meta_client(
        SimpleNamespace(base_url="https://api.llama.com/compat/v1")
    )
    assert not MetaInstrumentor.is_meta_client(SimpleNamespace(base_url="https://api.openai.com"))
    assert not MetaInstrumentor.is_meta_client(SimpleNamespace())


def test_generic_openai_instrumentor_leaves_meta_clients_alone(claims, spans):
    exporter, tracer = spans
    generic = openai_module.OpenAIInstrumentor()
    generic.config = OTelConfig()
    generic.tracer = tracer
    generic._instrumented = True
    client = _client(_json_handler(CHAT_BODY))
    original = client.chat.completions.create
    generic._instrument_client(client)
    assert client.chat.completions.create == original

    aclient = _client(_json_handler(CHAT_BODY), async_client=True)
    aoriginal = aclient.chat.completions.create
    generic._instrument_async_client(aclient)
    assert aclient.chat.completions.create == aoriginal


# ------------------------------------------------- openai client -> api.meta.ai
def test_chat_span_is_meta_with_reasoning_tokens(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    seen = []
    client = _client(_json_handler(CHAT_BODY, seen))
    inst._wrap_client(client)

    reply = client.chat.completions.create(
        model="muse-ember-1.0",
        messages=[{"role": "user", "content": "colour of the sky?"}],
        max_tokens=512,
        temperature=0,
    )

    assert reply.choices[0].message.content == "blue"
    assert seen[0][0] == "/v1/chat/completions"
    name, attrs = _attrs(exporter)
    assert name == "meta.chat.completion"
    assert attrs["gen_ai.system"] == "meta"
    assert attrs["gen_ai.request.model"] == "muse-ember-1.0"
    assert attrs["gen_ai.response.model"] == "muse-ember-1.0"
    assert attrs["gen_ai.request.max_tokens"] == 512
    assert attrs["gen_ai.usage.prompt_tokens"] == 23
    assert attrs["gen_ai.usage.completion_tokens"] == 248
    assert attrs["gen_ai.usage.reasoning.output_tokens"] == 238
    assert attrs["gen_ai.response"] == "blue"


def test_known_muse_model_is_priced(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_json_handler(CHAT_BODY))
    inst._wrap_client(client)
    client.chat.completions.create(
        model="muse-ember-1.0", messages=[{"role": "user", "content": "x"}]
    )
    _, attrs = _attrs(exporter)
    # 23 in x $0.10/1M + 248 out x $0.50/1M (pricing table, models.dev source)
    assert attrs["gen_ai.usage.cost.total"] == pytest.approx(23 * 0.1e-6 + 248 * 0.5e-6)


def test_unpriced_model_records_no_cost(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    body = dict(CHAT_BODY, model="muse-unreleased-9.9")
    client = _client(_json_handler(body))
    inst._wrap_client(client)
    client.chat.completions.create(
        model="muse-unreleased-9.9", messages=[{"role": "user", "content": "x"}]
    )
    _, attrs = _attrs(exporter)
    assert attrs["gen_ai.usage.prompt_tokens"] == 23
    assert not attrs.get("gen_ai.usage.cost.total")


def test_missing_usage_records_no_tokens(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    body = {k: v for k, v in CHAT_BODY.items() if k != "usage"}
    client = _client(_json_handler(body))
    inst._wrap_client(client)
    client.chat.completions.create(
        model="muse-ember-1.0", messages=[{"role": "user", "content": "x"}]
    )
    _, attrs = _attrs(exporter)
    assert "gen_ai.usage.prompt_tokens" not in attrs
    assert not attrs.get("gen_ai.usage.cost.total")


def test_tool_call_is_recorded(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_json_handler(TOOL_BODY))
    inst._wrap_client(client)
    client.chat.completions.create(
        model="muse-ember-1.0",
        messages=[{"role": "user", "content": "weather in Pune"}],
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
    )
    _, attrs = _attrs(exporter)
    prefix = "llm.output_messages.0.message.tool_calls.0.tool_call"
    assert attrs[f"{prefix}.function.name"] == "get_weather"
    assert attrs["gen_ai.usage.prompt_tokens"] == 486


def test_content_capture_off_drops_message_text(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer, capture=False)
    client = _client(_json_handler(CHAT_BODY))
    inst._wrap_client(client)
    client.chat.completions.create(
        model="muse-ember-1.0", messages=[{"role": "user", "content": "secret prompt"}]
    )
    _, attrs = _attrs(exporter)
    assert "gen_ai.response" not in attrs
    assert "gen_ai.request.first_message" not in attrs
    assert not any("secret prompt" in str(v) for v in attrs.values())


def test_streamed_chat_takes_usage_from_the_last_chunk(claims, spans):
    httpx = pytest.importorskip("httpx")
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    sse = "".join(f"data: {json.dumps(e)}\n\n" for e in STREAM_EVENTS) + "data: [DONE]\n\n"

    def handler(request):
        return httpx.Response(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )

    client = _client(handler)
    inst._wrap_client(client)
    stream = client.chat.completions.create(
        model="muse-ember-1.0",
        messages=[{"role": "user", "content": "x"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    text = "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
    assert text == "blue"
    name, attrs = _attrs(exporter)
    assert name == "meta.chat.completion"
    assert attrs["gen_ai.usage.prompt_tokens"] == 23
    assert attrs["gen_ai.usage.completion_tokens"] == 142
    # The shared stream finalizer does not yet emit reasoning or cached-token
    # attributes for any OpenAI-compatible stream; tracked separately.


def test_responses_api_uses_responses_token_names(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    seen = []
    client = _client(_json_handler(RESPONSES_BODY, seen))
    inst._wrap_client(client)
    client.responses.create(model="muse-ember-1.0", input="colour of grass?")
    assert seen[0][0] == "/v1/responses"
    name, attrs = _attrs(exporter)
    assert name == "meta.responses"
    assert attrs["gen_ai.system"] == "meta"
    assert attrs["gen_ai.usage.prompt_tokens"] == 18
    assert attrs["gen_ai.usage.completion_tokens"] == 146


@pytest.mark.asyncio
async def test_async_client_is_traced(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_json_handler(CHAT_BODY), async_client=True)
    inst._wrap_async_client(client)
    await client.chat.completions.create(
        model="muse-ember-1.0", messages=[{"role": "user", "content": "x"}]
    )
    name, attrs = _attrs(exporter)
    assert name == "meta.chat.completion"
    assert attrs["gen_ai.system"] == "meta"
    assert attrs["gen_ai.usage.prompt_tokens"] == 23


def test_error_is_recorded_and_raised(claims, spans):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    exporter, tracer = spans
    inst = _instrumentor(tracer)

    def handler(request):
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": None,
                    "message": 'only `"auto"` is supported for `tool_choice`',
                    "param": "tool_choice",
                    "type": "invalid_request_error",
                }
            },
        )

    client = _client(handler)
    client = client.with_options(max_retries=0)
    inst._wrap_client(client)
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(
            model="muse-ember-1.0", messages=[{"role": "user", "content": "x"}]
        )
    finished = exporter.get_finished_spans()
    assert len(finished) == 1
    assert finished[0].status.status_code.name == "ERROR"


# ------------------------------------------------------------- instrument()
def test_instrument_wraps_only_meta_clients_and_is_idempotent(claims, monkeypatch):
    fake = types.ModuleType("openai")

    class _Completions:
        def create(self, **kwargs):
            return None

    class OpenAI:
        def __init__(self, base_url=None):
            self.base_url = base_url
            self.chat = SimpleNamespace(completions=_Completions())

    class AsyncOpenAI(OpenAI):
        pass

    fake.OpenAI, fake.AsyncOpenAI = OpenAI, AsyncOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake)
    monkeypatch.setitem(sys.modules, "llama_api_client", None)

    inst = MetaInstrumentor()
    inst.instrument(OTelConfig())
    inst.instrument(OTelConfig())  # second call must not stack wrappers

    import wrapt

    init = vars(OpenAI)["__init__"]
    assert isinstance(init, wrapt.FunctionWrapper)
    assert not isinstance(init.__wrapped__, wrapt.FunctionWrapper)

    meta = OpenAI(base_url="https://api.meta.ai/v1")
    other = OpenAI(base_url="https://api.openai.com/v1")
    assert "create" in vars(meta.chat.completions)  # replaced on the instance
    assert "create" not in vars(other.chat.completions)


# ------------------------------------------------------- native llama-api-client
def _llama_response(content="Blue", metrics=True, tool_calls=None):
    return SimpleNamespace(
        id="llama-1",
        completion_message=SimpleNamespace(
            role="assistant",
            content=SimpleNamespace(type="text", text=content),
            stop_reason="tool_calls" if tool_calls else "stop",
            tool_calls=tool_calls,
        ),
        metrics=(
            [
                SimpleNamespace(metric="num_completion_tokens", value=7.0, unit="tokens"),
                SimpleNamespace(metric="num_prompt_tokens", value=21.0, unit="tokens"),
                SimpleNamespace(metric="num_total_tokens", value=28.0, unit="tokens"),
            ]
            if metrics
            else None
        ),
    )


def _llama_client(response):
    class _Completions:
        def create(self, **kwargs):
            return response

    return SimpleNamespace(
        base_url="https://api.llama.com/v1", chat=SimpleNamespace(completions=_Completions())
    )


def test_native_llama_chat(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _llama_client(_llama_response())
    inst._wrap_llama_client(client)
    client.chat.completions.create(
        model="Llama-4-Maverick-17B-128E-Instruct-FP8",
        messages=[{"role": "user", "content": "colour of the sky?"}],
        max_completion_tokens=64,
    )
    name, attrs = _attrs(exporter)
    assert name == "meta.chat.completion"
    assert attrs["gen_ai.system"] == "meta"
    assert attrs["gen_ai.request.max_tokens"] == 64
    assert attrs["gen_ai.usage.prompt_tokens"] == 21
    assert attrs["gen_ai.usage.completion_tokens"] == 7
    assert attrs["gen_ai.response.finish_reasons"] == ("stop",)
    assert attrs["gen_ai.response"] == "Blue"


def test_native_llama_without_metrics_records_no_tokens(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _llama_client(_llama_response(metrics=False))
    inst._wrap_llama_client(client)
    client.chat.completions.create(
        model="Llama-4-Scout", messages=[{"role": "user", "content": "x"}]
    )
    _, attrs = _attrs(exporter)
    assert "gen_ai.usage.prompt_tokens" not in attrs
    assert not attrs.get("gen_ai.usage.cost.total")


def test_native_llama_tool_call(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    call = SimpleNamespace(
        id="call_1", function=SimpleNamespace(name="get_weather", arguments='{"city":"Pune"}')
    )
    client = _llama_client(_llama_response(content=None, tool_calls=[call]))
    inst._wrap_llama_client(client)
    client.chat.completions.create(
        model="Llama-4-Scout", messages=[{"role": "user", "content": "x"}]
    )
    _, attrs = _attrs(exporter)
    assert attrs["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"] == (
        "get_weather"
    )
    assert attrs["gen_ai.response.finish_reasons"] == ("tool_calls",)


def test_native_llama_stream_reads_the_metrics_event(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)

    def chunk(kind, delta=None, metrics=None):
        return SimpleNamespace(
            id="llama-s",
            event=SimpleNamespace(
                event_type=kind,
                delta=delta or SimpleNamespace(type="text", text=""),
                metrics=metrics,
                stop_reason=None,
            ),
        )

    chunks = [
        chunk("start"),
        chunk("progress", SimpleNamespace(type="text", text="Blue")),
        chunk(
            "metrics",
            metrics=[
                SimpleNamespace(metric="num_prompt_tokens", value=21, unit="tokens"),
                SimpleNamespace(metric="num_completion_tokens", value=3, unit="tokens"),
            ],
        ),
        chunk("complete"),
    ]

    class _Completions:
        def create(self, **kwargs):
            return iter(chunks)

    client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    inst._wrap_llama_client(client)
    out = list(
        client.chat.completions.create(
            model="Llama-4-Scout", messages=[{"role": "user", "content": "x"}], stream=True
        )
    )
    assert len(out) == 4
    _, attrs = _attrs(exporter)
    assert attrs["gen_ai.usage.prompt_tokens"] == 21
    assert attrs["gen_ai.usage.completion_tokens"] == 3


def test_native_llama_usage_parsing():
    usage = MetaInstrumentor._llama_usage(
        [
            {"metric": "num_prompt_tokens", "value": 5},
            {"metric": "num_completion_tokens", "value": 2},
        ]
    )
    assert usage == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    assert MetaInstrumentor._llama_usage([{"metric": "latency_ms", "value": 9}]) is None
    assert MetaInstrumentor._llama_usage(None) is None


def test_real_llama_api_client_is_wrapped(claims, spans, monkeypatch):
    llama = pytest.importorskip("llama_api_client")
    httpx = pytest.importorskip("httpx")
    exporter, tracer = spans
    body = {
        "id": "llama-real",
        "completion_message": {
            "role": "assistant",
            "content": {"type": "text", "text": "Blue"},
            "stop_reason": "stop",
        },
        "metrics": [
            {"metric": "num_completion_tokens", "value": 2, "unit": "tokens"},
            {"metric": "num_prompt_tokens", "value": 19, "unit": "tokens"},
            {"metric": "num_total_tokens", "value": 21, "unit": "tokens"},
        ],
    }
    client = llama.LlamaAPIClient(
        api_key="test",
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body))
        ),
    )
    inst = _instrumentor(tracer)
    inst._wrap_llama_client(client)
    reply = client.chat.completions.create(
        model="Llama-4-Maverick-17B-128E-Instruct-FP8",
        messages=[{"role": "user", "content": "colour of the sky?"}],
    )
    assert reply.completion_message.content.text == "Blue"
    _, attrs = _attrs(exporter)
    assert attrs["gen_ai.usage.prompt_tokens"] == 19
    assert attrs["gen_ai.usage.completion_tokens"] == 2
