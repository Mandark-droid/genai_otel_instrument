"""The whole conversation of a model call reaches the span, whichever way it is written.

The reported case: the system prompt and the answer were there, the
user's message, the tool calls and the tool results were not. The client libraries are
the real ones; only the HTTP answer is made up.
"""

import asyncio
import inspect
import json
from types import SimpleNamespace as Obj
from unittest.mock import MagicMock

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from genai_otel.config import OTelConfig
from genai_otel.instrumentors.anthropic_instrumentor import AnthropicInstrumentor
from genai_otel.instrumentors.aws_bedrock_instrumentor import AWSBedrockInstrumentor
from genai_otel.instrumentors.groq_instrumentor import GroqInstrumentor
from genai_otel.instrumentors.message_content import StreamedAnswer, read_answers, read_messages
from genai_otel.instrumentors.mistralai_instrumentor import MistralAIInstrumentor
from genai_otel.instrumentors.ollama_instrumentor import OllamaInstrumentor
from genai_otel.instrumentors.openai_instrumentor import OpenAIInstrumentor

httpx = pytest.importorskip("httpx")

CALL = {"id": "c1", "name": "get_weather", "arguments": '{"city": "Pune"}'}
OPENAI_CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Pune"}'},
}
USAGE = {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter, provider.get_tracer("test")


def _make(cls, tracer, **config):
    instrumentor = cls()
    config.setdefault("enable_content_capture", True)
    config.setdefault("content_max_length", 0)
    instrumentor.config = OTelConfig(service_name="t", **config)
    instrumentor.tracer = tracer
    instrumentor._instrumented = True
    return instrumentor


def _events(exporter, kind):
    """The events of the only span, as (role, content, tool_calls, tool_call_id, reasoning)."""
    (span,) = exporter.get_finished_spans()
    found = []
    for event in span.events:
        if event.name.startswith(kind):
            get = lambda key, a=event.attributes: a.get(f"{kind}.{key}")  # noqa: E731
            calls = get("tool_calls")
            found.append(
                (
                    get("role"),
                    get("content"),
                    json.loads(calls) if calls else None,
                    get("tool_call_id"),
                    get("reasoning"),
                )
            )
    return found


def _sse(events, named=False, http=httpx):
    lines = []
    for event in events:
        if named:
            lines.append(f"event: {event['type']}")
        lines.append(f"data: {json.dumps(event)}\n")
    if not named:
        lines.append("data: [DONE]\n")
    return http.Response(
        200, headers={"content-type": "text/event-stream"}, text="\n".join(lines) + "\n"
    )


def _openai(instrumentor, handler, use_async=False):
    openai = pytest.importorskip("openai")
    transport = httpx.MockTransport(handler)
    if use_async:
        client = openai.AsyncOpenAI(
            api_key="k", http_client=httpx.AsyncClient(transport=transport), max_retries=0
        )
    else:
        client = openai.OpenAI(
            api_key="k", http_client=httpx.Client(transport=transport), max_retries=0
        )
    instrumentor._instrument_client(client)
    return client


def _chat_body(**message):
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o",
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}
        ],
        "usage": USAGE,
    }


def _chunks(*deltas):
    chunks = [
        {
            "id": "x",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        for delta in deltas
    ]
    chunks.append({**chunks[0], "choices": [], "usage": USAGE})
    return chunks


# --- reading -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message, expected",
    [
        ({"role": "user", "content": "q"}, {"role": "user", "content": "q"}),
        (Obj(role="user", content="q"), {"role": "user", "content": "q"}),
        ("q", {"role": "user", "content": "q"}),
        (
            Obj(role="assistant", content=None, tool_calls=[OPENAI_CALL]),
            {"role": "assistant", "tool_calls": [CALL]},
        ),
        (
            {"role": "tool", "tool_call_id": "c1", "content": "31 C", "name": "get_weather"},
            {"role": "tool", "content": "31 C", "tool_call_id": "c1", "name": "get_weather"},
        ),
        (
            {"role": "assistant", "content": "a", "reasoning_content": "think"},
            {"role": "assistant", "content": "a", "reasoning": "think"},
        ),
        (
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url"}]},
            {"role": "user", "content": "a\n[image_url]"},
        ),
        (
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hm", "signature": "s"},
                    {"type": "redacted_thinking", "data": "zz"},
                    {"type": "text", "text": "a"},
                    {
                        "type": "tool_use",
                        "id": "c1",
                        "name": "get_weather",
                        "input": {"city": "Pune"},
                    },
                ],
            },
            {
                "role": "assistant",
                "content": "a",
                "reasoning": "hm\n[redacted]",
                "tool_calls": [CALL],
            },
        ),
        (
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "c1", "name": "f"}}]},
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "f"}]},
        ),
        (
            {"type": "function_call_output", "call_id": "c1", "output": "31 C"},
            {"role": "tool", "content": "31 C", "tool_call_id": "c1"},
        ),
        (
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "f", "arguments": "{}"}]},
        ),
        (
            {"type": "item_reference", "id": "i"},
            {"role": "assistant", "content": "[item_reference]"},
        ),
        ({"content": "no role"}, {"role": "unknown", "content": "no role"}),
        (7, {"role": "unknown"}),
    ],
)
def test_reads_one_message(message, expected):
    assert read_messages([message]) == [expected]


def test_several_tool_results_in_one_message_are_several_messages():
    content = [
        {"type": "tool_result", "tool_use_id": "c1", "content": "one"},
        {"type": "tool_result", "tool_use_id": "c2", "content": [{"type": "text", "text": "two"}]},
        {"type": "text", "text": "and now?"},
    ]
    assert read_messages([{"role": "user", "content": content}]) == [
        {"role": "tool", "content": "one", "tool_call_id": "c1"},
        {"role": "tool", "content": "two", "tool_call_id": "c2"},
        {"role": "user", "content": "and now?"},
    ]


def test_a_message_that_cannot_be_read_leaves_no_hole():
    class Broken:
        @property
        def role(self):
            raise RuntimeError("no")

    messages = read_messages([Broken(), {"role": "user", "content": "q"}])
    assert messages == [
        {"role": "unknown", "content": "[Broken]"},
        {"role": "user", "content": "q"},
    ]


@pytest.mark.parametrize("nothing", [None, 5, {}, MagicMock(), Obj(), "text", b"bytes"])
def test_no_answer_is_made_up(nothing):
    assert read_answers(nothing) == []


# --- OpenAI --------------------------------------------------------------------------


@pytest.mark.parametrize("use_async", [False, True])
def test_openai_agent_history(spans, use_async):
    """The common agent loop: the answer object goes back into the history as it is."""
    pytest.importorskip("openai")
    from openai.types.chat import ChatCompletionMessage

    exporter, tracer = spans
    body = _chat_body(content="Hot.", reasoning_content="31 is hot")
    client = _openai(
        _make(OpenAIInstrumentor, tracer), lambda _r: httpx.Response(200, json=body), use_async
    )
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Pune?"},
        ChatCompletionMessage.model_validate(
            {"role": "assistant", "content": None, "tool_calls": [OPENAI_CALL]}
        ),
        {"role": "tool", "tool_call_id": "c1", "content": "31 C"},
    ]
    call = client.chat.completions.create(model="gpt-4o", messages=messages)
    if use_async:
        call = asyncio.run(_await(call))
    assert call.choices[0].message.content == "Hot."
    assert _events(exporter, "gen_ai.prompt") == [
        ("system", "Be brief.", None, None, None),
        ("user", "Weather in Pune?", None, None, None),
        ("assistant", None, [CALL], None, None),
        ("tool", "31 C", None, "c1", None),
    ]
    assert _events(exporter, "gen_ai.completion") == [
        ("assistant", "Hot.", None, None, "31 is hot")
    ]


async def _await(awaitable):
    return await awaitable


STREAM = _chunks(
    {"role": "assistant", "content": "", "reasoning_content": "thi"},
    {"reasoning_content": "nk"},
    {"content": "Let me "},
    {"content": "look."},
    {"tool_calls": [{"index": 0, **OPENAI_CALL, "function": {"name": "get_weather"}}]},
    {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": '}}]},
    {"tool_calls": [{"index": 0, "function": {"arguments": '"Pune"}'}}]},
)


@pytest.mark.parametrize("use_async", [False, True])
def test_openai_stream(spans, use_async):
    exporter, tracer = spans
    client = _openai(_make(OpenAIInstrumentor, tracer), lambda _r: _sse(STREAM), use_async)
    kwargs = {"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": "q"}]}
    if use_async:

        async def read():
            return [c async for c in await client.chat.completions.create(**kwargs)]

        chunks = asyncio.run(read())
    else:
        chunks = list(client.chat.completions.create(**kwargs))
    assert len(chunks) == len(STREAM)
    assert _events(exporter, "gen_ai.prompt") == [("user", "q", None, None, None)]
    assert _events(exporter, "gen_ai.completion") == [
        ("assistant", "Let me look.", [CALL], None, "think")
    ]
    (span,) = exporter.get_finished_spans()
    assert span.attributes["gen_ai.response"] == "Let me look."
    assert span.attributes["gen_ai.usage.total_tokens"] == 14


def test_a_stream_left_early_keeps_what_arrived(spans):
    exporter, tracer = spans
    client = _openai(_make(OpenAIInstrumentor, tracer), lambda _r: _sse(STREAM))
    stream = client.chat.completions.create(
        model="gpt-4o", stream=True, messages=[{"role": "user", "content": "q"}]
    )
    for chunk in stream:
        if chunk.choices[0].delta.content:
            break
    stream.close()
    assert _events(exporter, "gen_ai.completion") == [("assistant", "Let me ", None, None, "think")]


@pytest.mark.parametrize("stream", [False, True])
def test_nothing_is_recorded_with_content_capture_off(spans, stream):
    exporter, tracer = spans
    body = _chat_body(content="SECRET", reasoning_content="SECRET")
    client = _openai(
        _make(OpenAIInstrumentor, tracer, enable_content_capture=False),
        lambda _r: (
            _sse(_chunks({"content": "SECRET"})) if stream else httpx.Response(200, json=body)
        ),
    )
    answer = client.chat.completions.create(
        model="gpt-4o", stream=stream, messages=[{"role": "user", "content": "SECRET"}]
    )
    if stream:
        list(answer)
    (span,) = exporter.get_finished_spans()
    assert not span.events
    assert "SECRET" not in str(dict(span.attributes))


def test_the_limit_cuts_each_text_and_leaves_the_calls_readable(spans):
    exporter, tracer = spans
    body = _chat_body(
        content="0123456789", reasoning_content="0123456789", tool_calls=[OPENAI_CALL]
    )
    client = _openai(
        _make(OpenAIInstrumentor, tracer, content_max_length=5),
        lambda _r: httpx.Response(200, json=body),
    )
    client.chat.completions.create(
        model="gpt-4o", messages=[{"role": "user", "content": "0123456789"}]
    )
    assert _events(exporter, "gen_ai.prompt") == [("user", "01234", None, None, None)]
    assert _events(exporter, "gen_ai.completion") == [
        ("assistant", "01234", [{**CALL, "arguments": '{"cit'}], None, "01234")
    ]


RESPONSE = {
    "id": "r",
    "object": "response",
    "created_at": 1,
    "model": "gpt-5",
    "status": "completed",
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "output": [
        {
            "type": "reasoning",
            "id": "rs",
            "summary": [{"type": "summary_text", "text": "look first"}],
        },
        {
            "type": "message",
            "id": "m",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "One moment.", "annotations": []}],
        },
        {
            "type": "function_call",
            "id": "fc",
            "call_id": "c1",
            "name": "get_weather",
            "arguments": '{"city": "Pune"}',
        },
    ],
    "usage": {
        "input_tokens": 9,
        "output_tokens": 5,
        "total_tokens": 14,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}


@pytest.mark.parametrize("stream", [False, True])
def test_openai_responses(spans, stream):
    exporter, tracer = spans
    events = [
        {"type": "response.output_text.delta", "sequence_number": 1, "delta": "One"},
        {"type": "response.completed", "sequence_number": 2, "response": RESPONSE},
    ]
    client = _openai(
        _make(OpenAIInstrumentor, tracer),
        lambda _r: _sse(events, named=True) if stream else httpx.Response(200, json=RESPONSE),
    )
    answer = client.responses.create(
        model="gpt-5",
        stream=stream,
        instructions="Be brief.",
        input=[
            {"role": "user", "content": "Pune and Delhi?"},
            {"type": "function_call", "call_id": "c0", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c0", "output": "20 C"},
        ],
    )
    if stream:
        list(answer)
    assert _events(exporter, "gen_ai.prompt") == [
        ("system", "Be brief.", None, None, None),
        ("user", "Pune and Delhi?", None, None, None),
        ("assistant", None, [{"id": "c0", "name": "f", "arguments": "{}"}], None, None),
        ("tool", "20 C", None, "c0", None),
    ]
    assert _events(exporter, "gen_ai.completion") == [
        ("assistant", "One moment.", [CALL], None, "look first")
    ]


# --- Anthropic -----------------------------------------------------------------------

MESSAGE = {
    "id": "m",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-6",
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 9, "output_tokens": 5},
    "content": [
        {"type": "thinking", "thinking": "look first", "signature": "s"},
        {"type": "text", "text": "One "},
        {"type": "text", "text": "moment."},
        {"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"city": "Pune"}},
    ],
}


def _block(index, start, *deltas):
    yield {"type": "content_block_start", "index": index, "content_block": start}
    for delta in deltas:
        yield {"type": "content_block_delta", "index": index, "delta": delta}
    yield {"type": "content_block_stop", "index": index}


ANTHROPIC_STREAM = [
    {"type": "message_start", "message": {**MESSAGE, "content": [], "stop_reason": None}},
    *_block(
        0,
        {"type": "thinking", "thinking": "", "signature": ""},
        {"type": "thinking_delta", "thinking": "look "},
        {"type": "thinking_delta", "thinking": "first"},
        {"type": "signature_delta", "signature": "s"},
    ),
    *_block(
        1,
        {"type": "text", "text": ""},
        {"type": "text_delta", "text": "One "},
        {"type": "text_delta", "text": "moment."},
    ),
    *_block(
        2,
        {"type": "tool_use", "id": "c1", "name": "get_weather", "input": {}},
        {"type": "input_json_delta", "partial_json": '{"city": '},
        {"type": "input_json_delta", "partial_json": '"Pune"}'},
    ),
    {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 5},
    },
    {"type": "message_stop"},
]


@pytest.mark.parametrize(
    "way", ["create", "create_stream", "stream", "stream_text", "final_message", "async_final"]
)
def test_anthropic(spans, way):
    anthropic = pytest.importorskip("anthropic")
    try:  # the newest SDK brings its own copy of httpx
        import httpx2 as http
    except ImportError:
        http = httpx
    if not issubclass(anthropic.DefaultHttpxClient, http.Client):
        http = httpx
    exporter, tracer = spans
    instrumentor = _make(AnthropicInstrumentor, tracer)

    def handler(_request):
        if way == "create":
            return http.Response(200, json=MESSAGE)
        return _sse(ANTHROPIC_STREAM, named=True, http=http)

    transport = http.MockTransport(handler)
    options = {"api_key": "k", "max_retries": 0}
    if "open_telemetry" in inspect.signature(anthropic.Anthropic.__init__).parameters:
        options["open_telemetry"] = {"traces": {"enabled": False}}  # ours, not the SDK's own
    if way == "async_final":
        client = anthropic.AsyncAnthropic(
            http_client=http.AsyncClient(transport=transport), **options
        )
    else:
        client = anthropic.Anthropic(http_client=http.Client(transport=transport), **options)
    instrumentor._instrument_client(client)
    kwargs = {
        "model": "claude-opus-5-6",
        "max_tokens": 50,
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [
            {"role": "user", "content": "Pune?"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c0", "name": "f"}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c0"}]},
        ],
    }
    if way == "create":
        client.messages.create(**kwargs)
    elif way == "create_stream":
        list(client.messages.create(stream=True, **kwargs))
    elif way == "async_final":

        async def read():
            async with client.messages.stream(**kwargs) as stream:
                await stream.get_final_message()

        asyncio.run(read())
    else:
        with client.messages.stream(**kwargs) as stream:
            if way == "stream":
                list(stream)
            elif way == "stream_text":
                assert "".join(stream.text_stream) == "One moment."
            else:
                stream.get_final_message()

    assert _events(exporter, "gen_ai.prompt") == [
        ("system", "Be brief.", None, None, None),
        ("user", "Pune?", None, None, None),
        ("assistant", None, [{"id": "c0", "name": "f"}], None, None),
        ("tool", "", None, "c0", None),
    ]
    assert _events(exporter, "gen_ai.completion") == [
        ("assistant", "One moment.", [CALL], None, "look first")
    ]


# --- the other providers -------------------------------------------------------------

HISTORY = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "q"},
]
HISTORY_EVENTS = [("system", "Be brief.", None, None, None), ("user", "q", None, None, None)]


def _reply(**message):
    usage = Obj(prompt_tokens=9, completion_tokens=5, total_tokens=14)
    return Obj(model="m", usage=usage, choices=[Obj(finish_reason="stop", message=Obj(**message))])


def test_groq_records_the_whole_history(spans):
    """It recorded the first message and nothing else."""
    exporter, tracer = spans
    client = MagicMock()
    client.chat.completions.create = lambda **_k: _reply(content="a", reasoning="r")
    _make(GroqInstrumentor, tracer)._instrument_client(client)
    client.chat.completions.create(model="m", messages=HISTORY)
    assert _events(exporter, "gen_ai.prompt") == HISTORY_EVENTS
    assert _events(exporter, "gen_ai.completion") == [("assistant", "a", None, None, "r")]


@pytest.mark.parametrize("stream", [False, True])
def test_mistral(spans, stream):
    exporter, tracer = spans
    instrumentor = _make(MistralAIInstrumentor, tracer)
    if stream:
        thinking = [{"type": "thinking", "thinking": [{"type": "text", "text": "r"}]}]
        chunks = [
            Obj(data=Obj(usage=None, choices=[Obj(index=0, delta=Obj(content=thinking))])),
            Obj(data=Obj(usage=None, choices=[Obj(index=0, delta=Obj(content="a"))])),
        ]
        kwargs = {"model": "m", "messages": HISTORY}
        list(instrumentor._wrap_chat_stream(lambda **_k: iter(chunks), None, (), kwargs))
    else:
        reply = _reply(
            content=[
                {"type": "thinking", "thinking": [{"text": "r"}]},
                {"type": "text", "text": "a"},
            ]
        )
        instrumentor._wrap_chat_complete(
            lambda **_k: reply, None, (), {"model": "m", "messages": HISTORY}
        )
    assert _events(exporter, "gen_ai.prompt") == HISTORY_EVENTS
    assert _events(exporter, "gen_ai.completion") == [("assistant", "a", None, None, "r")]


def test_ollama_stream(spans):
    exporter, tracer = spans
    instrumentor = _make(OllamaInstrumentor, tracer)
    call = {"function": {"name": "get_weather", "arguments": {"city": "Pune"}}}
    chunks = [
        {"message": {"role": "assistant", "thinking": "r"}},
        {"message": {"role": "assistant", "content": "a"}},
        {"message": {"role": "assistant", "content": "b", "tool_calls": [call]}, "done": True},
    ]
    chat = instrumentor.create_span_wrapper(
        span_name="ollama.chat", extract_attributes=lambda *_a: {"gen_ai.request.model": "m"}
    )(lambda *_a, **_k: iter(chunks))
    list(chat(model="m", stream=True, messages=HISTORY))
    assert _events(exporter, "gen_ai.prompt") == HISTORY_EVENTS
    assert _events(exporter, "gen_ai.completion") == [
        ("assistant", "ab", [{"name": "get_weather", "arguments": '{"city": "Pune"}'}], None, "r")
    ]


def test_bedrock_converse(spans):
    exporter, tracer = spans
    instrumentor = _make(AWSBedrockInstrumentor, tracer)
    blocks = [
        {"reasoningContent": {"reasoningText": {"text": "r"}}},
        {"text": "a"},
        {"toolUse": {"toolUseId": "c1", "name": "get_weather", "input": {"city": "Pune"}}},
    ]
    with tracer.start_as_current_span("s") as span:
        instrumentor._add_content_events(
            span,
            {"output": {"message": {"role": "assistant", "content": blocks}}},
            {
                "system": [{"text": "Be brief."}],
                "messages": [
                    {"role": "user", "content": [{"text": "q"}]},
                    {
                        "role": "user",
                        "content": [
                            {"toolResult": {"toolUseId": "c0", "content": [{"json": {"t": 1}}]}}
                        ],
                    },
                ],
            },
        )
    assert _events(exporter, "gen_ai.prompt") == [
        *HISTORY_EVENTS,
        ("tool", '{"t": 1}', None, "c0", None),
    ]
    assert _events(exporter, "gen_ai.completion") == [("assistant", "a", [CALL], None, "r")]


def test_bedrock_converse_stream():
    answer = StreamedAnswer(None)
    for chunk in (
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"delta": {"reasoningContent": {"text": "r"}}}},
        {"contentBlockDelta": {"delta": {"text": "a"}, "contentBlockIndex": 1}},
        {
            "contentBlockStart": {
                "start": {"toolUse": {"toolUseId": "c1", "name": "get_weather"}},
                "contentBlockIndex": 2,
            }
        },
        {
            "contentBlockDelta": {
                "delta": {"toolUse": {"input": '{"city": "Pune"}'}},
                "contentBlockIndex": 2,
            }
        },
        {"messageStop": {"stopReason": "tool_use"}},
    ):
        answer.add(chunk)
    assert answer.answers() == [
        {"role": "assistant", "content": "a", "reasoning": "r", "tool_calls": [CALL]}
    ]


def test_bedrock_invoke_model_body(spans):
    exporter, tracer = spans
    body = {"system": "Be brief.", "messages": [{"role": "user", "content": "q"}]}
    result = {"body": json.dumps({"content": [{"type": "text", "text": "a"}]})}
    with tracer.start_as_current_span("s") as span:
        _make(AWSBedrockInstrumentor, tracer)._add_content_events(
            span, result, {"body": json.dumps(body)}
        )
    assert _events(exporter, "gen_ai.prompt") == HISTORY_EVENTS
    assert _events(exporter, "gen_ai.completion") == [("assistant", "a", None, None, None)]


# --- streams in general --------------------------------------------------------------


def test_a_stream_holds_no_more_than_the_limit():
    answer = StreamedAnswer(OTelConfig(service_name="t", content_max_length=10))
    for _ in range(1000):
        answer.add({"choices": [{"index": 0, "delta": {"content": "abc"}}]})
    assert answer.answers() == [{"role": "assistant", "content": "abcabcabca"}]
    assert len(answer._messages[0].content.pieces) == 4


@pytest.mark.parametrize("chunk", [b"audio", 7, None, {"delta": 1}, "text", MagicMock()])
def test_a_stream_of_something_else_is_left_alone(chunk):
    answer = StreamedAnswer(None)
    answer.add(chunk)
    answer.add(chunk)
    assert answer.answers() == []
