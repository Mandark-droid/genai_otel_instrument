"""Baseten instrumentation (Model APIs and dedicated deployments).

The tests drive the real ``openai`` client over an httpx mock transport. Most
response bodies follow the shapes in Baseten's documentation (docs.baseten.co,
read 2026-12-12). The ones named ``LIVE_*`` are what the Model APIs returned to
six calls on 2026-12-12 (spec section 9), with ids and text shortened.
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
from genai_otel.cost_calculator import CostCalculator, ProviderPricing
from genai_otel.instrumentors import base as base_module
from genai_otel.instrumentors import openai_instrumentor as openai_module
from genai_otel.instrumentors.base import find_base_url_claim, register_base_url_claim
from genai_otel.instrumentors.baseten_instrumentor import (
    BASETEN_HOSTS,
    BasetenInstrumentor,
    is_dedicated_host,
)

MODEL_APIS = "https://inference.baseten.co/v1"
DEDICATED = "https://model-abc123.api.baseten.co/environments/production/sync/v1"
FLASH = "zai-org/GLM-5.3-Flash"

# ------------------------------------------------------------ documented shapes
USAGE = {
    "prompt_tokens": 21,
    "completion_tokens": 40,
    "total_tokens": 61,
    "prompt_tokens_details": {"cached_tokens": 0},
    "completion_tokens_details": {
        "reasoning_tokens": 30,
        "accepted_prediction_tokens": 0,
        "rejected_prediction_tokens": 0,
    },
}
CHAT_BODY = {
    "id": "chatcmpl-9b1d",
    "object": "chat.completion",
    "created": 1797000000,
    "model": FLASH,
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "blue",
                "reasoning_content": "The sky scatters blue light.",
            },
        }
    ],
    "usage": USAGE,
}
TOOL_BODY = {
    "id": "chatcmpl-9b1e",
    "object": "chat.completion",
    "created": 1797000001,
    "model": FLASH,
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Pune"}'},
                    }
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 180, "completion_tokens": 24, "total_tokens": 204},
}
STREAM_EVENTS = [
    {
        "id": "chatcmpl-s",
        "object": "chat.completion.chunk",
        "created": 1797000002,
        "model": FLASH,
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": "blue"}, "finish_reason": None}
        ],
    },
    {
        "id": "chatcmpl-s",
        "object": "chat.completion.chunk",
        "created": 1797000002,
        "model": FLASH,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    },
    {
        # Sent only with stream_options.include_usage: no choices, the totals.
        "id": "chatcmpl-s",
        "object": "chat.completion.chunk",
        "created": 1797000002,
        "model": FLASH,
        "choices": [],
        "usage": {"prompt_tokens": 21, "completion_tokens": 9, "total_tokens": 30},
    },
]
EMBEDDING_BODY = {
    "object": "list",
    "model": "my-embedder",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}


# ------------------------------------------------------------------ fixtures
@pytest.fixture
def claims():
    """Isolate the process-wide base_url claim registry."""
    saved = dict(base_module._BASE_URL_CLAIMS)
    saved_async = set(base_module._ASYNC_BASE_URL_CLAIMS)
    base_module._BASE_URL_CLAIMS.clear()
    base_module._ASYNC_BASE_URL_CLAIMS.clear()
    for host in BASETEN_HOSTS:
        register_base_url_claim(host, "baseten", covers_async=True)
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
    inst = BasetenInstrumentor()
    inst.config = OTelConfig(enable_content_capture=capture)
    inst.tracer = tracer
    inst._instrumented = True  # what instrument() sets; the wrappers pass through without it
    return inst


def _client(handler, async_client=False, base_url=MODEL_APIS):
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
            seen.append((request.url.host, request.url.path, json.loads(request.content or b"{}")))
        return httpx.Response(200, json=body)

    return handler


def _attrs(exporter):
    finished = exporter.get_finished_spans()
    assert len(finished) == 1, [s.name for s in finished]
    return finished[0].name, dict(finished[0].attributes)


def _chat(client, model=FLASH, **kwargs):
    return client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": "colour of the sky?"}], **kwargs
    )


# ------------------------------------------------------------------ claims
def test_baseten_hosts_are_claimed_for_sync_and_async_clients(claims):
    assert find_base_url_claim(MODEL_APIS) == "baseten"
    assert find_base_url_claim(DEDICATED) == "baseten"
    assert find_base_url_claim(MODEL_APIS, async_client=True) == "baseten"
    assert (
        find_base_url_claim(
            "https://model-abc123.api.baseten.co/deployment/dep9/sync/v1", async_client=True
        )
        == "baseten"
    )
    assert find_base_url_claim("https://api.openai.com/v1") is None
    # The management API and the web app are not inference hosts.
    assert find_base_url_claim("https://api.baseten.co/v1") is None
    assert find_base_url_claim("https://app.baseten.co") is None


def test_is_baseten_client(claims):
    assert BasetenInstrumentor.is_baseten_client(SimpleNamespace(base_url=MODEL_APIS))
    assert BasetenInstrumentor.is_baseten_client(SimpleNamespace(base_url=DEDICATED))
    assert not BasetenInstrumentor.is_baseten_client(
        SimpleNamespace(base_url="https://api.openai.com/v1")
    )
    assert not BasetenInstrumentor.is_baseten_client(SimpleNamespace())


def test_dedicated_host_rule():
    assert is_dedicated_host("model-abc123.api.baseten.co")
    assert is_dedicated_host("MODEL-ABC123.API.BASETEN.CO")
    assert not is_dedicated_host("inference.baseten.co")
    assert not is_dedicated_host("api.baseten.co")
    assert not is_dedicated_host(None)


def test_generic_openai_instrumentor_leaves_baseten_clients_alone(claims, spans):
    exporter, tracer = spans
    generic = openai_module.OpenAIInstrumentor()
    generic.config = OTelConfig()
    generic.tracer = tracer
    generic._instrumented = True
    for base_url in (MODEL_APIS, DEDICATED):
        client = _client(_json_handler(CHAT_BODY), base_url=base_url)
        original = client.chat.completions.create
        generic._instrument_client(client)
        assert client.chat.completions.create == original

        aclient = _client(_json_handler(CHAT_BODY), async_client=True, base_url=base_url)
        aoriginal = aclient.chat.completions.create
        generic._instrument_async_client(aclient)
        assert aclient.chat.completions.create == aoriginal


# ------------------------------------------- openai client -> Model APIs
def test_chat_span_is_baseten_with_reasoning_tokens(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    seen = []
    client = _client(_json_handler(CHAT_BODY, seen))
    inst._wrap_client(client)

    reply = _chat(client, max_tokens=64, temperature=0)

    assert reply.choices[0].message.content == "blue"
    assert seen[0][:2] == ("inference.baseten.co", "/v1/chat/completions")
    name, attrs = _attrs(exporter)
    assert name == "baseten.chat.completion"
    assert attrs["gen_ai.system"] == "baseten"
    assert attrs["gen_ai.request.model"] == FLASH
    assert attrs["gen_ai.response.model"] == FLASH
    assert attrs["gen_ai.request.max_tokens"] == 64
    assert attrs["server.address"] == "inference.baseten.co"
    assert attrs["gen_ai.usage.prompt_tokens"] == 21
    assert attrs["gen_ai.usage.completion_tokens"] == 40
    assert attrs["gen_ai.usage.reasoning.output_tokens"] == 30
    assert attrs["gen_ai.response"] == "blue"


def test_model_api_call_is_priced_at_basetens_rate(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_json_handler(CHAT_BODY))
    inst._wrap_client(client)
    _chat(client)
    _, attrs = _attrs(exporter)
    # Baseten: $0.15 in, $0.50 out per 1M (baseten.co/pricing, 2026-12-12). The model
    # maker's own rate in the shared table is half that ($0.075 / $0.25).
    assert attrs["gen_ai.usage.cost.total"] == pytest.approx(21 * 0.15e-6 + 40 * 0.50e-6)
    assert attrs["gen_ai.usage.cost.pricing_source"] == "table"


def test_cached_prompt_tokens_are_billed_once_at_the_cached_rate(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    usage = dict(USAGE, prompt_tokens=1000, prompt_tokens_details={"cached_tokens": 800})
    client = _client(_json_handler(dict(CHAT_BODY, usage=usage)))
    inst._wrap_client(client)
    _chat(client)
    _, attrs = _attrs(exporter)
    # 800 of the 1,000 prompt tokens came from the cache: 200 at $0.15, 800 at $0.03.
    assert attrs["gen_ai.usage.prompt_tokens"] == 1000
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 800
    assert attrs["gen_ai.usage.cost.prompt"] == pytest.approx(200 * 0.15e-6)
    assert attrs["gen_ai.usage.cost.cache_read"] == pytest.approx(800 * 0.03e-6)
    assert attrs["gen_ai.usage.cost.total"] == pytest.approx(
        200 * 0.15e-6 + 800 * 0.03e-6 + 40 * 0.50e-6
    )


def test_model_without_a_baseten_row_uses_the_shared_table(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    model = "meta-llama/Llama-3.3-70B-Instruct"
    assert "baseten/" + model not in CostCalculator().pricing_data["chat"]
    client = _client(_json_handler(dict(CHAT_BODY, model=model)))
    inst._wrap_client(client)
    _chat(client, model=model)
    _, attrs = _attrs(exporter)
    expected = CostCalculator().calculate_granular_cost(model, USAGE, "chat")["total"]
    assert expected > 0
    assert attrs["gen_ai.usage.cost.total"] == pytest.approx(expected)


def test_unknown_model_records_no_cost(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_json_handler(dict(CHAT_BODY, model="my-org/my-finetune")))
    inst._wrap_client(client)
    _chat(client, model="my-org/my-finetune")
    _, attrs = _attrs(exporter)
    assert attrs["gen_ai.usage.prompt_tokens"] == 21
    assert not attrs.get("gen_ai.usage.cost.total")
    assert attrs["gen_ai.usage.cost.pricing_source"] == "unpriced"


def test_missing_usage_records_no_tokens(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    body = {k: v for k, v in CHAT_BODY.items() if k != "usage"}
    client = _client(_json_handler(body))
    inst._wrap_client(client)
    _chat(client)
    _, attrs = _attrs(exporter)
    assert "gen_ai.usage.prompt_tokens" not in attrs
    assert not attrs.get("gen_ai.usage.cost.total")


def test_tool_call_is_recorded(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_json_handler(TOOL_BODY))
    inst._wrap_client(client)
    _chat(
        client,
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
    )
    _, attrs = _attrs(exporter)
    prefix = "llm.output_messages.0.message.tool_calls.0.tool_call"
    assert attrs[f"{prefix}.function.name"] == "get_weather"
    assert attrs["gen_ai.usage.prompt_tokens"] == 180


def test_content_capture_off_drops_message_text(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer, capture=False)
    client = _client(_json_handler(CHAT_BODY))
    inst._wrap_client(client)
    client.chat.completions.create(
        model=FLASH, messages=[{"role": "user", "content": "secret prompt"}]
    )
    _, attrs = _attrs(exporter)
    assert "gen_ai.response" not in attrs
    assert not any("secret prompt" in str(v) for v in attrs.values())
    assert not any("scatters blue light" in str(v) for v in attrs.values())


def test_streamed_chat_takes_usage_from_the_usage_chunk(claims, spans):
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
    stream = _chat(client, stream=True, stream_options={"include_usage": True})
    text = "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
    assert text == "blue"
    name, attrs = _attrs(exporter)
    assert name == "baseten.chat.completion"
    assert attrs["gen_ai.system"] == "baseten"
    assert attrs["gen_ai.usage.prompt_tokens"] == 21
    assert attrs["gen_ai.usage.completion_tokens"] == 9
    assert attrs["gen_ai.usage.cost.total"] == pytest.approx(21 * 0.15e-6 + 9 * 0.50e-6)


@pytest.mark.asyncio
async def test_async_client_is_traced(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_json_handler(CHAT_BODY), async_client=True)
    inst._wrap_async_client(client)
    await client.chat.completions.create(model=FLASH, messages=[{"role": "user", "content": "x"}])
    name, attrs = _attrs(exporter)
    assert name == "baseten.chat.completion"
    assert attrs["gen_ai.system"] == "baseten"
    assert attrs["gen_ai.usage.prompt_tokens"] == 21


def test_error_is_recorded_and_raised(claims, spans):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    exporter, tracer = spans
    inst = _instrumentor(tracer)

    def handler(request):
        return httpx.Response(404, json={"error": "Model not found"})

    client = _client(handler).with_options(max_retries=0)
    inst._wrap_client(client)
    with pytest.raises(openai.NotFoundError):
        _chat(client, model="no-such/model")
    finished = exporter.get_finished_spans()
    assert len(finished) == 1
    assert finished[0].status.status_code.name == "ERROR"
    assert dict(finished[0].attributes)["gen_ai.system"] == "baseten"


# ------------------------------------- openai client -> dedicated deployment
def test_dedicated_deployment_records_tokens_but_no_cost(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    seen = []
    # A model id the table prices: on a dedicated deployment it must still be unpriced.
    client = _client(_json_handler(CHAT_BODY, seen), base_url=DEDICATED)
    inst._wrap_client(client)
    _chat(client)
    assert seen[0][:2] == (
        "model-abc123.api.baseten.co",
        "/environments/production/sync/v1/chat/completions",
    )
    name, attrs = _attrs(exporter)
    assert name == "baseten.chat.completion"
    assert attrs["gen_ai.system"] == "baseten"
    assert attrs["server.address"] == "model-abc123.api.baseten.co"
    assert attrs["gen_ai.usage.prompt_tokens"] == 21
    assert attrs["gen_ai.usage.completion_tokens"] == 40
    assert attrs["gen_ai.usage.cost.pricing_source"] == "unpriced"
    assert not [
        k for k in attrs if k.startswith("gen_ai.usage.cost.") and "pricing_source" not in k
    ]


def test_dedicated_deployment_stream_records_no_cost(claims, spans):
    httpx = pytest.importorskip("httpx")
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    sse = "".join(f"data: {json.dumps(e)}\n\n" for e in STREAM_EVENTS) + "data: [DONE]\n\n"

    def handler(request):
        return httpx.Response(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )

    client = _client(handler, base_url=DEDICATED)
    inst._wrap_client(client)
    for _ in _chat(client, stream=True, stream_options={"include_usage": True}):
        pass
    _, attrs = _attrs(exporter)
    assert attrs["gen_ai.usage.prompt_tokens"] == 21
    assert attrs["gen_ai.usage.cost.pricing_source"] == "unpriced"
    assert "gen_ai.usage.cost.total" not in attrs


def test_embeddings_on_a_dedicated_deployment(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_json_handler(EMBEDDING_BODY), base_url=DEDICATED)
    inst._wrap_client(client)
    client.embeddings.create(model="my-embedder", input="hello")
    name, attrs = _attrs(exporter)
    assert name.startswith("baseten.")
    assert attrs["gen_ai.system"] == "baseten"
    assert attrs["gen_ai.usage.prompt_tokens"] == 5
    assert "gen_ai.usage.cost.total" not in attrs


# ------------------------------------------------------------- instrument()
def test_instrument_wraps_only_baseten_clients_and_is_idempotent(claims, monkeypatch):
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

    inst = BasetenInstrumentor()
    inst.instrument(OTelConfig())
    inst.instrument(OTelConfig())  # second call must not stack wrappers

    import wrapt

    init = vars(OpenAI)["__init__"]
    assert isinstance(init, wrapt.FunctionWrapper)
    assert not isinstance(init.__wrapped__, wrapt.FunctionWrapper)

    hosted = OpenAI(base_url=MODEL_APIS)
    dedicated = OpenAI(base_url=DEDICATED)
    other = OpenAI(base_url="https://api.openai.com/v1")
    assert "create" in vars(hosted.chat.completions)  # replaced on the instance
    assert "create" in vars(dedicated.chat.completions)
    assert "create" not in vars(other.chat.completions)


def test_baseten_is_a_default_instrumentor():
    from genai_otel.auto_instrument import INSTRUMENTORS
    from genai_otel.config import DEFAULT_INSTRUMENTORS

    assert INSTRUMENTORS["baseten"] is BasetenInstrumentor
    assert "baseten" in DEFAULT_INSTRUMENTORS


# ------------------------------------------------------- provider price view
def test_provider_pricing_prefers_the_hosts_row_and_falls_back():
    calc = CostCalculator()
    view = ProviderPricing(calc, "baseten", cached_in_prompt=True)
    assert view.scoped_model(FLASH) == "baseten/" + FLASH
    assert view.scoped_model(FLASH.lower()) == "baseten/" + FLASH.lower()
    assert view.scoped_model("gpt-4o") == "gpt-4o"
    assert view.scoped_model("my-org/my-finetune") == "my-org/my-finetune"
    assert view.scoped_model(None) is None
    assert view.pricing_source(FLASH) == "table"
    assert view.pricing_source("my-org/my-finetune") == "unpriced"
    assert view.price_checked(FLASH) == "2026-12-12"
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    assert view.calculate_cost(FLASH, usage, "chat") == pytest.approx(0.15 + 0.50)
    # The shared table still answers for the same id on any other host.
    assert calc.calculate_cost(FLASH, usage, "chat") == pytest.approx(0.075 + 0.25)


def test_provider_pricing_without_a_cache_rate_bills_cached_tokens_as_input():
    view = ProviderPricing(CostCalculator(), "baseten", cached_in_prompt=True)
    usage = {"prompt_tokens": 1000, "completion_tokens": 0, "cache_read_input_tokens": 800}
    # gpt-oss-120b has no cached-input price on Baseten: all 1,000 at $0.10 per 1M.
    costs = view.calculate_granular_cost("openai/gpt-oss-120b", usage, "chat")
    assert costs["total"] == pytest.approx(1000 * 0.10e-6)


def test_every_baseten_row_has_both_prices_and_a_check_date():
    calc = CostCalculator()
    rows = {k: v for k, v in calc.pricing_data["chat"].items() if k.startswith("baseten/")}
    assert len(rows) == 19
    for key, row in rows.items():
        assert row["promptPrice"] > 0 and row["completionPrice"] > 0, key
        assert row.get("cacheReadPrice", 1) > 0, key
        assert calc.price_checked(key, "chat") == "2026-12-12", key


# ------------------------------------------------ what the live service returned
LIVE_USAGE = {
    "completion_tokens": 7,
    "prompt_tokens": 20,
    "total_tokens": 27,
    "completion_tokens_details": {
        "accepted_prediction_tokens": 4,
        "audio_tokens": 0,
        "reasoning_tokens": 4,
        "rejected_prediction_tokens": 5,
        "text_tokens": None,
    },
    "prompt_tokens_details": {
        "audio_tokens": 0,
        "cache_write_tokens": None,
        "cached_tokens": 0,
        "image_tokens": 0,
        "text_tokens": None,
    },
}


def _live_chunk(delta, finish_reason=None, usage=None, choices=True):
    return {
        "id": "chatcmpl-live",
        "object": "chat.completion.chunk",
        "created": 1797080225,
        "model": FLASH,
        "choices": (
            [{"index": 0, "delta": delta, "finish_reason": finish_reason, "logprobs": None}]
            if choices
            else []
        ),
        "usage": usage,
    }


# The live stream carries a running usage on EVERY chunk, reasoning before the
# answer, and a last chunk with no choices and the final totals.
LIVE_STREAM_EVENTS = [
    _live_chunk(
        {"role": "assistant", "content": "", "reasoning_content": "Reply"},
        usage={"completion_tokens": 1, "prompt_tokens": 20, "total_tokens": 21},
    ),
    _live_chunk(
        {"content": "", "reasoning_content": ' "blue".'},
        usage={"completion_tokens": 4, "prompt_tokens": 20, "total_tokens": 24},
    ),
    _live_chunk({"content": "blue"}, usage=LIVE_USAGE),
    _live_chunk({"content": None}, finish_reason="stop", usage=LIVE_USAGE),
    _live_chunk({}, usage=LIVE_USAGE, choices=False),
]


def _sse_handler(events):
    httpx = pytest.importorskip("httpx")
    sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"

    def handler(request):
        return httpx.Response(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )

    return handler


def test_live_chat_shape_is_priced_at_basetens_rate(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    body = dict(CHAT_BODY, usage=LIVE_USAGE, metadata=None, moderation=None, service_tier=None)
    client = _client(_json_handler(body))
    inst._wrap_client(client)
    _chat(client)
    _, attrs = _attrs(exporter)
    assert attrs["gen_ai.usage.prompt_tokens"] == 20
    assert attrs["gen_ai.usage.completion_tokens"] == 7
    assert attrs["gen_ai.usage.reasoning.output_tokens"] == 4
    # The amount the live call recorded: 20 in at $0.15, 7 out at $0.50 per 1M.
    assert attrs["gen_ai.usage.cost.total"] == pytest.approx(6.5e-06)


def test_live_stream_with_usage_on_every_chunk_counts_tokens_once(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_sse_handler(LIVE_STREAM_EVENTS))
    inst._wrap_client(client)
    for _ in _chat(client, stream=True, stream_options={"include_usage": True}):
        pass
    _, attrs = _attrs(exporter)
    assert attrs["gen_ai.usage.prompt_tokens"] == 20
    assert attrs["gen_ai.usage.completion_tokens"] == 7
    assert attrs["gen_ai.usage.total_tokens"] == 27
    assert attrs["gen_ai.usage.cost.total"] == pytest.approx(6.5e-06)


def test_tool_call_answer_sets_no_empty_content_attribute(claims, spans, caplog):
    """Live: a tool-call answer has content None, which the SDK rejected with a warning."""
    exporter, tracer = spans
    inst = _instrumentor(tracer, capture=True)
    client = _client(_json_handler(TOOL_BODY))
    inst._wrap_client(client)
    with caplog.at_level("WARNING"):
        _chat(client)
    assert not [r for r in caplog.records if "Invalid type NoneType" in r.getMessage()]
    span = exporter.get_finished_spans()[0]
    completion = [e for e in span.events if e.name == "gen_ai.completion.0"]
    assert len(completion) == 1
    attributes = dict(completion[0].attributes)
    assert "gen_ai.completion.content" not in attributes
    assert attributes["gen_ai.completion.role"] == "assistant"
    assert '"name": "' in attributes["gen_ai.completion.tool_calls"]


def test_live_unknown_model_error_body_is_a_plain_string(claims, spans):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    exporter, tracer = spans
    inst = _instrumentor(tracer)

    def handler(request):
        return httpx.Response(404, json="please check the model you provided")

    client = _client(handler).with_options(max_retries=0)
    inst._wrap_client(client)
    with pytest.raises(openai.NotFoundError):
        _chat(client, model="zz-review/no-such-model")
    finished = exporter.get_finished_spans()
    assert len(finished) == 1
    assert finished[0].status.status_code.name == "ERROR"


# --------------------------------------------------------- async clients
@pytest.mark.asyncio
async def test_async_span_carries_the_host_and_the_provider_name(claims, spans):
    """Live: the async span had no server.address and no gen_ai.provider.name."""
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_json_handler(CHAT_BODY), async_client=True)
    inst._wrap_async_client(client)
    await client.chat.completions.create(model=FLASH, messages=[{"role": "user", "content": "x"}])
    _, attrs = _attrs(exporter)
    assert attrs["server.address"] == "inference.baseten.co"
    assert attrs["server.port"] == 443
    assert attrs["gen_ai.provider.name"] == "baseten"
    assert attrs["gen_ai.usage.cost.total"] == pytest.approx(21 * 0.15e-6 + 40 * 0.50e-6)


@pytest.mark.asyncio
async def test_async_dedicated_deployment_records_tokens_but_no_cost(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    # A model id the table prices: on a dedicated deployment it must still be unpriced.
    client = _client(_json_handler(CHAT_BODY), async_client=True, base_url=DEDICATED)
    inst._wrap_async_client(client)
    await client.chat.completions.create(model=FLASH, messages=[{"role": "user", "content": "x"}])
    _, attrs = _attrs(exporter)
    assert attrs["server.address"] == "model-abc123.api.baseten.co"
    assert attrs["gen_ai.usage.prompt_tokens"] == 21
    assert attrs["gen_ai.usage.cost.pricing_source"] == "unpriced"
    assert not [
        k for k in attrs if k.startswith("gen_ai.usage.cost.") and "pricing_source" not in k
    ]


@pytest.mark.asyncio
async def test_async_dedicated_deployment_stream_records_no_cost(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_sse_handler(STREAM_EVENTS), async_client=True, base_url=DEDICATED)
    inst._wrap_async_client(client)
    stream = await client.chat.completions.create(
        model=FLASH,
        messages=[{"role": "user", "content": "x"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    async for _ in stream:
        pass
    _, attrs = _attrs(exporter)
    assert attrs["gen_ai.usage.prompt_tokens"] == 21
    assert attrs["gen_ai.usage.cost.pricing_source"] == "unpriced"
    assert "gen_ai.usage.cost.total" not in attrs


@pytest.mark.asyncio
async def test_async_embeddings_on_a_dedicated_deployment_record_no_cost(claims, spans):
    exporter, tracer = spans
    inst = _instrumentor(tracer)
    client = _client(_json_handler(EMBEDDING_BODY), async_client=True, base_url=DEDICATED)
    inst._wrap_async_client(client)
    await client.embeddings.create(model="my-embedder", input="hello")
    _, attrs = _attrs(exporter)
    assert attrs["server.address"] == "model-abc123.api.baseten.co"
    assert "gen_ai.usage.cost.total" not in attrs
