"""Cached prompt tokens are billed once.

One rule, in one place (``CostCalculator._calculate_chat_cost_granular``):
``prompt_tokens`` is the whole input, cached part included, unless the usage
carries ``prompt_tokens_excludes_cache``. OpenAI, every OpenAI-compatible host,
Gemini, vLLM and CrewAI report the first shape; Anthropic and CometAPI's
Anthropic-style route report the second and say so.

Before 1.49.1 the formula billed ``prompt_tokens`` in full and added the cached
tokens again at the cache-read price, so the first shape was overstated.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from opentelemetry.sdk.trace import Span, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from genai_otel.config import OTelConfig
from genai_otel.cost_calculator import CostCalculator, ProviderPricing
from genai_otel.cost_enriching_exporter import CostEnrichingSpanExporter
from genai_otel.cost_enrichment_processor import CostEnrichmentSpanProcessor
from genai_otel.instrumentors import base as base_module
from genai_otel.instrumentors import openai_instrumentor as openai_module
from genai_otel.instrumentors._gemini_usage import gemini_usage
from genai_otel.instrumentors.openai_instrumentor import OpenAIInstrumentor

# Per 1K tokens, as the table stores them: $1.00 in, $0.10 cached in, $1.25 cache
# write, $2.00 out per 1M.
ROW = {
    "promptPrice": 0.001,
    "completionPrice": 0.002,
    "cacheReadPrice": 0.0001,
    "cacheWritePrice": 0.00125,
}
MODEL = "zz-cached-model"
PLAIN_MODEL = "zz-no-cache-price"


@pytest.fixture
def calculator():
    calc = CostCalculator()
    calc.pricing_data["chat"][MODEL] = dict(ROW)
    calc.pricing_data["chat"][PLAIN_MODEL] = {"promptPrice": 0.001, "completionPrice": 0.002}
    return calc


# ------------------------------------------------------------ the calculator
def test_cached_tokens_inside_prompt_tokens_are_billed_once(calculator):
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "cache_read_input_tokens": 800}
    costs = calculator.calculate_granular_cost(MODEL, usage, "chat")
    assert costs["prompt"] == pytest.approx(200 * 1.00e-6)
    assert costs["cache_read"] == pytest.approx(800 * 0.10e-6)
    assert costs["completion"] == pytest.approx(100 * 2.00e-6)
    assert costs["total"] == pytest.approx(200 * 1.00e-6 + 800 * 0.10e-6 + 100 * 2.00e-6)
    assert calculator.calculate_cost(MODEL, usage, "chat") == pytest.approx(costs["total"])


def test_usage_that_excludes_cache_from_prompt_tokens_is_billed_as_before(calculator):
    """Anthropic's shape: input_tokens is only the uncached part."""
    usage = {
        "prompt_tokens": 200,
        "completion_tokens": 100,
        "cache_read_input_tokens": 800,
        "cache_creation_input_tokens": 50,
        "prompt_tokens_excludes_cache": True,
    }
    costs = calculator.calculate_granular_cost(MODEL, usage, "chat")
    assert costs["prompt"] == pytest.approx(200 * 1.00e-6)
    assert costs["cache_read"] == pytest.approx(800 * 0.10e-6)
    assert costs["cache_write"] == pytest.approx(50 * 1.25e-6)
    assert costs["total"] == pytest.approx(
        200 * 1.00e-6 + 800 * 0.10e-6 + 50 * 1.25e-6 + 100 * 2.00e-6
    )


def test_cache_writes_inside_prompt_tokens_are_billed_once(calculator):
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 0,
        "cache_read_input_tokens": 600,
        "cache_creation_input_tokens": 300,
    }
    costs = calculator.calculate_granular_cost(MODEL, usage, "chat")
    assert costs["prompt"] == pytest.approx(100 * 1.00e-6)
    assert costs["cache_read"] == pytest.approx(600 * 0.10e-6)
    assert costs["cache_write"] == pytest.approx(300 * 1.25e-6)


def test_cached_tokens_without_a_cache_price_stay_at_the_input_price(calculator):
    usage = {"prompt_tokens": 1000, "completion_tokens": 0, "cache_read_input_tokens": 800}
    costs = calculator.calculate_granular_cost(PLAIN_MODEL, usage, "chat")
    assert costs["prompt"] == pytest.approx(1000 * 1.00e-6)
    assert costs["cache_read"] == 0.0
    assert costs["total"] == pytest.approx(1000 * 1.00e-6)


def test_more_cached_tokens_than_prompt_tokens_cannot_be_inside_them(calculator):
    """An unmarked usage whose cache counts exceed prompt_tokens is the excluded shape."""
    usage = {"prompt_tokens": 200, "completion_tokens": 0, "cache_read_input_tokens": 800}
    costs = calculator.calculate_granular_cost(MODEL, usage, "chat")
    assert costs["prompt"] == pytest.approx(200 * 1.00e-6)
    assert costs["cache_read"] == pytest.approx(800 * 0.10e-6)


def test_none_and_missing_counts_do_not_raise(calculator):
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": None,
        "cache_read_input_tokens": None,
        "cache_creation_input_tokens": None,
    }
    costs = calculator.calculate_granular_cost(MODEL, usage, "chat")
    assert costs["total"] == pytest.approx(10 * 1.00e-6)


def test_a_negative_cache_count_is_ignored(calculator):
    usage = {"prompt_tokens": 100, "completion_tokens": 0, "cache_read_input_tokens": -5}
    costs = calculator.calculate_granular_cost(MODEL, usage, "chat")
    assert costs["prompt"] == pytest.approx(100 * 1.00e-6)
    assert costs["cache_read"] == 0.0


def test_provider_pricing_does_not_subtract_a_second_time(calculator):
    calculator.pricing_data["chat"]["zzhost/" + MODEL] = dict(ROW)
    usage = {"prompt_tokens": 1000, "completion_tokens": 0, "cache_read_input_tokens": 800}
    for view in (
        ProviderPricing(calculator, "zzhost"),
        ProviderPricing(calculator, "zzhost", cached_in_prompt=True),
    ):
        costs = view.calculate_granular_cost(MODEL, usage, "chat")
        assert costs["prompt"] == pytest.approx(200 * 1.00e-6)
        assert costs["cache_read"] == pytest.approx(800 * 0.10e-6)
        assert view.calculate_cost(MODEL, usage, "chat") == pytest.approx(costs["total"])


# ------------------------------------------------- shapes the instrumentors send
def test_gemini_usage_counts_cached_content_inside_the_prompt(calculator):
    usage = gemini_usage(
        SimpleNamespace(
            prompt_token_count=1000,
            candidates_token_count=50,
            cached_content_token_count=800,
            total_token_count=1050,
        )
    )
    assert usage["prompt_tokens"] == 1000
    assert usage.get("prompt_tokens_excludes_cache") is not True
    costs = calculator.calculate_granular_cost(MODEL, usage, "chat")
    assert costs["prompt"] == pytest.approx(200 * 1.00e-6)
    assert costs["cache_read"] == pytest.approx(800 * 0.10e-6)


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    monkeypatch.setattr(openai_module.trace, "get_tracer", lambda *a, **k: tracer)
    yield exporter, tracer


@pytest.fixture
def no_claims():
    saved = dict(base_module._BASE_URL_CLAIMS)
    saved_async = set(base_module._ASYNC_BASE_URL_CLAIMS)
    base_module._BASE_URL_CLAIMS.clear()
    base_module._ASYNC_BASE_URL_CLAIMS.clear()
    yield
    base_module._BASE_URL_CLAIMS.update(saved)
    base_module._ASYNC_BASE_URL_CLAIMS.update(saved_async)


def _openai_body(model, cached):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1797000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"},
            }
        ],
        "usage": {
            "prompt_tokens": 2000,
            "completion_tokens": 100,
            "total_tokens": 2100,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    }


def test_openai_chat_span_bills_cached_prompt_tokens_once(spans, no_claims):
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    exporter, tracer = spans
    inst = OpenAIInstrumentor()
    inst.config = OTelConfig(enable_content_capture=False)
    inst.tracer = tracer
    inst._instrumented = True
    row = CostCalculator().pricing_data["chat"]["gpt-5"]
    assert "cacheReadPrice" in row

    def handler(request):
        return httpx.Response(200, json=_openai_body("gpt-5", cached=1500))

    client = openai.OpenAI(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    inst._wrap_client(client)
    client.chat.completions.create(model="gpt-5", messages=[{"role": "user", "content": "x"}])
    attrs = dict(exporter.get_finished_spans()[0].attributes)
    assert attrs["gen_ai.usage.prompt_tokens"] == 2000
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 1500
    assert attrs["gen_ai.usage.cost.prompt"] == pytest.approx(500 / 1000 * row["promptPrice"])
    assert attrs["gen_ai.usage.cost.cache_read"] == pytest.approx(
        1500 / 1000 * row["cacheReadPrice"]
    )
    assert attrs["gen_ai.usage.cost.total"] == pytest.approx(
        500 / 1000 * row["promptPrice"]
        + 1500 / 1000 * row["cacheReadPrice"]
        + 100 / 1000 * row["completionPrice"]
    )


def test_openai_streamed_chat_bills_cached_prompt_tokens_once(spans, no_claims):
    import json

    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    exporter, tracer = spans
    inst = OpenAIInstrumentor()
    inst.config = OTelConfig(enable_content_capture=False)
    inst.tracer = tracer
    inst._instrumented = True
    row = CostCalculator().pricing_data["chat"]["gpt-5"]
    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1797000000, "model": "gpt-5"}
    events = [
        dict(chunk, choices=[{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]),
        dict(chunk, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
        dict(chunk, choices=[], usage=_openai_body("gpt-5", cached=1500)["usage"]),
    ]
    sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"

    def handler(request):
        return httpx.Response(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )

    client = openai.OpenAI(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    inst._wrap_client(client)
    for _ in client.chat.completions.create(
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        stream=True,
        stream_options={"include_usage": True},
    ):
        pass
    attrs = dict(exporter.get_finished_spans()[0].attributes)
    assert attrs["gen_ai.usage.prompt_tokens"] == 2000
    assert attrs["gen_ai.usage.cost.total"] == pytest.approx(
        500 / 1000 * row["promptPrice"]
        + 1500 / 1000 * row["cacheReadPrice"]
        + 100 / 1000 * row["completionPrice"]
    )


# ------------------------------------------- spans priced after the fact
ENRICH_ATTRS = {
    "gen_ai.request.model": MODEL,
    "gen_ai.usage.input_tokens": 1000,
    "gen_ai.usage.output_tokens": 100,
    "gen_ai.usage.cache_read.input_tokens": 800,
    "gen_ai.operation.name": "chat",
}
EXPECTED_ENRICHED = 200 * 1.00e-6 + 800 * 0.10e-6 + 100 * 2.00e-6


def _processor_total(calculator, attributes):
    """What the processor asked the calculator, priced: the processor only logs it."""
    totals = []
    real = calculator.calculate_granular_cost

    def recording(model, usage, call_type):
        costs = real(model, usage, call_type)
        totals.append(costs["total"])
        return costs

    calculator.calculate_granular_cost = recording
    span = MagicMock(spec=Span)
    span.name = "llm"
    span.attributes = attributes
    CostEnrichmentSpanProcessor(cost_calculator=calculator).on_end(span)
    assert len(totals) == 1
    return totals[0]


def test_enrichment_processor_bills_cached_tokens_once(calculator):
    assert _processor_total(calculator, dict(ENRICH_ATTRS)) == pytest.approx(EXPECTED_ENRICHED)


def test_enrichment_processor_keeps_unpriced_cached_tokens_at_the_input_price(calculator):
    """They used to be dropped from the bill when the row had no cache-read price."""
    attributes = dict(ENRICH_ATTRS, **{"gen_ai.request.model": PLAIN_MODEL})
    assert _processor_total(calculator, attributes) == pytest.approx(1000 * 1.00e-6 + 100 * 2.00e-6)


def test_enriching_exporter_bills_cached_tokens_once(calculator):
    wrapped = MagicMock()
    exporter = CostEnrichingSpanExporter(wrapped, cost_calculator=calculator)
    span = MagicMock()
    span.name = "llm"
    span.attributes = dict(ENRICH_ATTRS)
    enriched = exporter._enrich_span(span)
    assert dict(enriched.attributes)["gen_ai.usage.cost.total"] == pytest.approx(EXPECTED_ENRICHED)
