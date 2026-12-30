"""The messages of a model call, read once and written one way.

Seven instrumentors each had their own copy of "one event per message", and the
copies shared their gaps. A message passed as an object (the usual
``history.append(response.choices[0].message)``) was skipped, which left a hole in
the numbering. The tool calls in the history, the id a tool result answers, the
model's reasoning and the text of a streamed answer were never recorded.

This module reads the message shapes of the providers (OpenAI Chat Completions and
Responses, Anthropic, Mistral, Ollama, Bedrock Converse), as dicts or as objects,
into one plain form::

    {"role", "content", "tool_calls", "tool_call_id", "name", "reasoning"}

and writes that form as ``gen_ai.prompt.{n}`` and ``gen_ai.completion.{n}`` events.
A key without a value is left out. Nothing here runs unless content capture is on.
"""

import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# How much of one text a stream may hold in memory when ``content_max_length`` sets no limit.
_STREAM_TEXT_LIMIT = 1_000_000

_TEXT_TYPES = frozenset({"text", "input_text", "output_text", "refusal"})
_CALL_TYPES = frozenset({"tool_use", "server_tool_use", "mcp_tool_use"})
_REDACTED = "[redacted]"


def cap_content(config, text):
    """Bound captured content to ``config.content_max_length`` (0/None/unset = unlimited)."""
    if text is None:
        return None
    text = str(text)
    limit = getattr(config, "content_max_length", 0) if config else 0
    if isinstance(limit, int) and limit > 0:
        return text[:limit]
    return text


def _get(value: Any, key: str) -> Any:
    """A field of a dict or of an object, or None."""
    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)


def _string(value: Any) -> Optional[str]:
    """``value`` when it is a non-empty string. An enum with a string value counts."""
    value = getattr(value, "value", value) if not isinstance(value, str) else value
    return value if isinstance(value, str) and value else None


def _json_text(value: Any) -> str:
    """Tool arguments or results as text: a string as it is, anything else as JSON."""
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str, ensure_ascii=False)


def _call(call_id: Any, name: Any, arguments: Any) -> Dict[str, str]:
    call = {}
    if _string(call_id):
        call["id"] = _string(call_id)
    if _string(name):
        call["name"] = _string(name)
    if arguments is not None:
        call["arguments"] = _json_text(arguments)
    return call


def read_tool_calls(calls: Any) -> List[Dict[str, str]]:
    """``tool_calls`` as OpenAI, Mistral and Ollama write them."""
    if not isinstance(calls, (list, tuple)):
        return []
    found = []
    for entry in calls:
        function = _get(entry, "function") or _get(entry, "custom") or entry
        arguments = _get(function, "arguments")
        if arguments is None:
            arguments = _get(function, "input")
        call = _call(_get(entry, "id"), _get(function, "name"), arguments)
        if call:
            found.append(call)
    return found


def _reasoning_text(value: Any) -> Optional[str]:
    """Reasoning given as a string, or as a list of parts with a text each."""
    if isinstance(value, (list, tuple)):
        texts = [part if isinstance(part, str) else _string(_get(part, "text")) for part in value]
        return "\n".join(text for text in texts if text) or None
    return _string(value)


class _Parts:
    """What a list of content parts holds, sorted by kind."""

    def __init__(self) -> None:
        self.texts: List[str] = []
        self.reasoning: List[str] = []
        self.calls: List[Dict[str, str]] = []
        self.results: List[Dict[str, Any]] = []


def _read_part(part: Any, found: _Parts) -> None:
    if isinstance(part, str):
        found.texts.append(part)
        return
    kind = _string(_get(part, "type"))
    text = _get(part, "text")
    if kind in _TEXT_TYPES or (kind is None and isinstance(text, str)):
        found.texts.append(text if isinstance(text, str) else _string(_get(part, "refusal")) or "")
    elif kind == "thinking":
        thought = _reasoning_text(_get(part, "thinking"))
        if thought:
            found.reasoning.append(thought)
    elif kind == "redacted_thinking":
        found.reasoning.append(_REDACTED)
    elif kind in _CALL_TYPES:
        found.calls.append(_call(_get(part, "id"), _get(part, "name"), _get(part, "input")))
    elif kind and (kind == "tool_result" or kind.endswith("_tool_result")):
        found.results.append(_tool_message(_get(part, "tool_use_id"), _get(part, "content")))
    elif kind is None and isinstance(part, dict):
        _read_converse_block(part, found)
    else:
        # An image, a document, audio: say that it was there. Its bytes are not text.
        found.texts.append(f"[{kind or 'content'}]")


def _read_converse_block(block: Dict[str, Any], found: _Parts) -> None:
    """A Bedrock Converse block: one key names the kind."""
    if isinstance(block.get("toolUse"), dict):
        use = block["toolUse"]
        found.calls.append(_call(use.get("toolUseId"), use.get("name"), use.get("input")))
    elif isinstance(block.get("toolResult"), dict):
        result = block["toolResult"]
        found.results.append(_tool_message(result.get("toolUseId"), result.get("content")))
    elif isinstance(block.get("reasoningContent"), dict):
        thought = _string(_get(block["reasoningContent"].get("reasoningText"), "text"))
        found.reasoning.append(thought or _REDACTED)
    elif "json" in block:
        found.texts.append(_json_text(block["json"]))
    elif block:
        found.texts.append(f"[{next(iter(block))}]")


def _read_parts(content: Any) -> _Parts:
    found = _Parts()
    for part in content:
        _read_part(part, found)
    return found


def content_text(content: Any) -> Optional[str]:
    """The text of a content value: a string, or a list of typed parts."""
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "\n".join(_read_parts(content).texts)
    text = _get(content, "text")
    if isinstance(text, str):  # one part, not in a list (Llama API)
        return text
    if isinstance(content, (dict, int, float)):
        return _json_text(content)
    return None


def _message(role: str, content: Optional[str], **extra: Any) -> Dict[str, Any]:
    message: Dict[str, Any] = {"role": role}
    if content is not None:
        message["content"] = content
    message.update({key: value for key, value in extra.items() if value})
    return message


def _tool_message(call_id: Any, content: Any, name: Any = None) -> Dict[str, Any]:
    return _message(
        "tool", content_text(content) or "", tool_call_id=_string(call_id), name=_string(name)
    )


def _read_responses_item(item: Any, kind: str) -> Dict[str, Any]:
    """An item of a Responses ``input`` that is not a message."""
    if kind.endswith("_call_output"):
        return _tool_message(_get(item, "call_id"), _get(item, "output"))
    if kind in ("function_call", "custom_tool_call"):
        arguments = _get(item, "arguments")
        if arguments is None:
            arguments = _get(item, "input")
        call = _call(_get(item, "call_id") or _get(item, "id"), _get(item, "name"), arguments)
        return _message("assistant", None, tool_calls=[call])
    if kind == "reasoning":
        thought = _reasoning_text(_get(item, "summary")) or _reasoning_text(_get(item, "content"))
        return _message("assistant", None, reasoning=thought or _REDACTED)
    return _message("assistant", f"[{kind}]")


def _read_message(message: Any) -> List[Dict[str, Any]]:
    """One message of a request. An Anthropic message with several tool results is several."""
    if isinstance(message, str):
        return [_message("user", message)]

    role = _string(_get(message, "role"))
    kind = _string(_get(message, "type"))
    if role is None and kind and kind != "message":
        return [_read_responses_item(message, kind)]

    content = _get(message, "content")
    calls = read_tool_calls(_get(message, "tool_calls"))
    reasoning = _reasoning_text(_get(message, "reasoning_content")) or _reasoning_text(
        _get(message, "reasoning") or _get(message, "thinking")
    )
    results: List[Dict[str, Any]] = []
    if isinstance(content, (list, tuple)):
        parts = _read_parts(content)
        content = "\n".join(parts.texts) if parts.texts else None
        calls += parts.calls
        reasoning = reasoning or "\n".join(parts.reasoning)
        results = parts.results
    elif content is not None:
        content = content_text(content)
    if results and content is None and not calls and not reasoning:
        return results
    return results + [
        _message(
            role or "unknown",
            content,
            tool_calls=calls,
            tool_call_id=_string(_get(message, "tool_call_id")),
            name=_string(_get(message, "name")) or _string(_get(message, "tool_name")),
            reasoning=reasoning,
        )
    ]


def read_messages(messages: Any) -> List[Dict[str, Any]]:
    """The messages of a request, in order. None is left out, so the numbers have no hole."""
    if isinstance(messages, str):
        messages = [messages]
    if not isinstance(messages, (list, tuple)):
        return []
    found: List[Dict[str, Any]] = []
    for message in messages:
        try:
            found.extend(_read_message(message))
        except Exception as e:  # noqa: BLE001 - one odd message must not hide the others
            logger.debug("Could not read a message: %s", e)
            found.append(_message("unknown", f"[{type(message).__name__}]"))
    return found


def _read_answer(message: Any) -> Dict[str, Any]:
    """The assistant's message of a response, or a whole Anthropic answer."""
    answer = _read_message(message)[-1]
    content = _get(message, "content")
    if isinstance(content, (list, tuple)):
        # Answer blocks are pieces of one text (Anthropic splits at each citation).
        texts = _read_parts(content).texts
        if texts:
            answer["content"] = "".join(texts)
    answer["role"] = "assistant"
    return answer


def _read_responses_output(items: Any) -> List[Dict[str, Any]]:
    """The answers of a Responses call: its messages, its tool calls and its reasoning."""
    answers: List[Dict[str, Any]] = []
    calls: List[Dict[str, str]] = []
    reasoning: List[str] = []
    for item in items:
        kind = _string(_get(item, "type"))
        if kind == "message":
            answer = _read_answer(item)
            if answer.get("content"):
                answers.append(answer)
        elif kind in ("function_call", "custom_tool_call"):
            calls += _read_responses_item(item, kind)["tool_calls"]
        elif kind == "reasoning":
            thought = _reasoning_text(_get(item, "summary")) or _reasoning_text(
                _get(item, "content")
            )
            if thought:
                reasoning.append(thought)
    if calls or reasoning:
        if not answers:
            answers.append({"role": "assistant"})
        if calls:
            answers[0]["tool_calls"] = calls
        if reasoning:
            answers[0]["reasoning"] = "\n".join(reasoning)
    return answers


def read_answers(result: Any) -> List[Dict[str, Any]]:
    """The answers in a finished response, whichever provider's shape it has."""
    choices = _get(result, "choices")
    if isinstance(choices, (list, tuple)):
        answers = []
        for choice in choices:
            message = _get(choice, "message")
            if message is not None:
                answers.append(_read_answer(message))
            else:
                answers.append(_message("assistant", _string(_get(choice, "text"))))
        return answers
    output = _get(result, "output")
    if isinstance(output, (list, tuple)):
        return _read_responses_output(output)
    if isinstance(output, dict) and output.get("message"):  # Bedrock Converse
        return [_read_answer(output["message"])]
    content = _get(result, "content")
    if isinstance(content, (list, tuple)) and content:  # Anthropic
        return [_read_answer(result)]
    message = _get(result, "message")  # Ollama chat
    if message is None:
        message = _get(result, "completion_message")  # Llama API
    if message is not None and not isinstance(message, str):
        answer = _read_answer(message)
        if len(answer) > 1:
            return [answer]
    response = _string(_get(result, "response"))  # Ollama generate
    if response:
        thought = _string(_get(result, "thinking"))
        return [_message("assistant", response, reasoning=thought)]
    return []


def _event_attributes(kind: str, message: Dict[str, Any], config) -> Dict[str, str]:
    attributes = {f"{kind}.role": message["role"]}
    for key in ("content", "tool_call_id", "name", "reasoning"):
        value = message.get(key)
        if value is not None:
            attributes[f"{kind}.{key}"] = cap_content(config, value)
    if message.get("tool_calls"):
        # Each argument text is capped, not the list: the list stays readable JSON.
        calls = [
            (
                {**call, "arguments": cap_content(config, call["arguments"])}
                if "arguments" in call
                else call
            )
            for call in message["tool_calls"]
        ]
        attributes[f"{kind}.tool_calls"] = json.dumps(calls, ensure_ascii=False)
    return attributes


def record_prompts(span, messages: List[Dict[str, Any]], config) -> None:
    """Write one ``gen_ai.prompt.{n}`` event per message."""
    for idx, message in enumerate(messages):
        span.add_event(
            f"gen_ai.prompt.{idx}", attributes=_event_attributes("gen_ai.prompt", message, config)
        )


def record_answers(span, answers: List[Dict[str, Any]], config) -> None:
    """Write one ``gen_ai.completion.{n}`` event per answer, and the first as ``gen_ai.response``."""
    for idx, answer in enumerate(answers):
        span.add_event(
            f"gen_ai.completion.{idx}",
            attributes=_event_attributes("gen_ai.completion", answer, config),
        )
    if answers and answers[0].get("content"):
        span.set_attribute("gen_ai.response", cap_content(config, answers[0]["content"]))


class _Text:
    """Text that arrives in pieces, held up to a limit."""

    __slots__ = ("pieces", "room")

    def __init__(self, limit: int):
        self.pieces: List[str] = []
        self.room = limit

    def add(self, piece: Any) -> None:
        if self.room > 0 and isinstance(piece, str) and piece:
            self.pieces.append(piece[: self.room])
            self.room -= len(piece)

    def __str__(self) -> str:
        return "".join(self.pieces)


class _StreamedMessage:
    __slots__ = ("limit", "content", "reasoning", "calls")

    def __init__(self, limit: int):
        self.limit = limit
        self.content = _Text(limit)
        self.reasoning = _Text(limit)
        self.calls: Dict[Any, Dict[str, Any]] = {}

    def call(self, key: Any, call_id: Any = None, name: Any = None, arguments: Any = None) -> None:
        call = self.calls.get(key)
        if call is None:
            call = self.calls[key] = {"id": None, "name": None, "arguments": _Text(self.limit)}
        call["id"] = call["id"] or _string(call_id)
        call["name"] = call["name"] or _string(name)
        if arguments:
            call["arguments"].add(_json_text(arguments))

    def as_message(self) -> Optional[Dict[str, Any]]:
        calls = [
            _call(call["id"], call["name"], str(call["arguments"])) for call in self.calls.values()
        ]
        content, reasoning = str(self.content), str(self.reasoning)
        if not (content or reasoning or calls):
            return None
        return _message("assistant", content or None, reasoning=reasoning, tool_calls=calls)


class StreamedAnswer:
    """Puts a streamed answer together from its chunks, as they pass to the caller.

    What a chunk looks like is decided once, on the first one: this runs for every
    chunk of every stream. The text is held up to ``content_max_length``, or up to a
    million characters when that sets no limit.
    """

    __slots__ = ("_limit", "_messages", "_read", "_finished")

    def __init__(self, config):
        limit = getattr(config, "content_max_length", 0) if config else 0
        self._limit = limit if isinstance(limit, int) and limit > 0 else _STREAM_TEXT_LIMIT
        self._messages: Dict[int, _StreamedMessage] = {}
        self._read: Any = None
        self._finished: Any = None

    def add(self, chunk: Any) -> None:
        read = self._read
        if read is None:
            read = self._read = self._reader(chunk)
        read(chunk)

    def add_finished(self, response: Any) -> None:
        """Take the answer from the finished response the SDK put together itself."""
        if response is not None:
            self._finished = response

    def answers(self) -> List[Dict[str, Any]]:
        """What arrived, also of a stream that broke off."""
        if self._finished is not None:
            answers = read_answers(self._finished)
            if answers:
                return answers
        messages = (self._messages[idx].as_message() for idx in sorted(self._messages))
        return [message for message in messages if message]

    def _at(self, idx: Any = 0) -> _StreamedMessage:
        idx = idx if isinstance(idx, int) else 0
        message = self._messages.get(idx)
        if message is None:
            message = self._messages[idx] = _StreamedMessage(self._limit)
        return message

    def _reader(self, chunk: Any):
        if isinstance(_get(chunk, "choices"), (list, tuple)):
            return self._add_chat
        if isinstance(_get(_get(chunk, "data"), "choices"), (list, tuple)):  # Mistral
            return lambda event: self._add_chat(_get(event, "data"))
        if isinstance(_get(chunk, "type"), str):
            return self._add_event
        if _get(chunk, "message") is not None or isinstance(_get(chunk, "response"), str):
            return self._add_ollama
        if isinstance(chunk, dict):
            return self._add_converse
        return lambda _chunk: None

    def _add_content(self, message: _StreamedMessage, content: Any) -> None:
        if isinstance(content, (list, tuple)):  # Mistral sends thinking as a content part
            parts = _read_parts(content)
            for text in parts.texts:
                message.content.add(text)
            for thought in parts.reasoning:
                message.reasoning.add(thought)
        else:
            message.content.add(content)

    def _add_chat(self, chunk: Any) -> None:
        for choice in _get(chunk, "choices") or ():
            message = self._at(_get(choice, "index"))
            delta = _get(choice, "delta")
            if delta is None:
                message.content.add(_get(choice, "text"))
                continue
            self._add_content(message, _get(delta, "content"))
            message.reasoning.add(_get(delta, "reasoning_content") or _get(delta, "reasoning"))
            calls = _get(delta, "tool_calls")
            if isinstance(calls, (list, tuple)):
                for position, call in enumerate(calls):
                    index = _get(call, "index")
                    function = _get(call, "function") or _get(call, "custom")
                    arguments = _get(function, "arguments") or _get(function, "input")
                    message.call(
                        index if isinstance(index, int) else position,
                        _get(call, "id"),
                        _get(function, "name"),
                        arguments,
                    )

    def _add_event(self, event: Any) -> None:
        """An event of an Anthropic or a Responses stream."""
        kind = _get(event, "type")
        if kind == "content_block_delta":
            delta = _get(event, "delta")
            self._at().content.add(_get(delta, "text"))
            self._at().reasoning.add(_get(delta, "thinking"))
            partial = _get(delta, "partial_json")
            if isinstance(partial, str):
                self._at().call(_get(event, "index"), arguments=partial)
        elif kind == "content_block_start":
            block = _get(event, "content_block")
            block_type = _get(block, "type")
            if block_type in _CALL_TYPES:
                self._at().call(_get(event, "index"), _get(block, "id"), _get(block, "name"))
            elif block_type == "redacted_thinking":
                self._at().reasoning.add(_REDACTED)
        elif kind == "response.output_text.delta":
            self._at().content.add(_get(event, "delta"))
        elif kind == "response.reasoning_summary_text.delta":
            self._at().reasoning.add(_get(event, "delta"))
        elif kind in ("response.completed", "response.incomplete", "response.failed"):
            self._finished = _get(event, "response")

    def _add_ollama(self, chunk: Any) -> None:
        answer = self._at()
        message = _get(chunk, "message")
        if message is None:
            answer.content.add(_get(chunk, "response"))
            answer.reasoning.add(_get(chunk, "thinking"))
            return
        answer.content.add(_get(message, "content"))
        answer.reasoning.add(_get(message, "thinking"))
        for call in read_tool_calls(_get(message, "tool_calls")):  # each one arrives whole
            answer.call(len(answer.calls), call.get("id"), call.get("name"), call.get("arguments"))

    def _add_converse(self, chunk: Any) -> None:
        """An event of a Bedrock ConverseStream."""
        if not isinstance(chunk, dict):
            return
        if "contentBlockDelta" in chunk:
            event = chunk["contentBlockDelta"]
            delta = event.get("delta") or {}
            self._at().content.add(delta.get("text"))
            self._at().reasoning.add(_get(delta.get("reasoningContent"), "text"))
            if "toolUse" in delta:
                index = event.get("contentBlockIndex")
                self._at().call(index, arguments=delta["toolUse"].get("input"))
        elif "contentBlockStart" in chunk:
            event = chunk["contentBlockStart"]
            use = (event.get("start") or {}).get("toolUse")
            if use:
                index = event.get("contentBlockIndex")
                self._at().call(index, use.get("toolUseId"), use.get("name"))


class MessageContentMixin:
    """Content events for an instrumentor whose request carries ``messages``.

    The base wrapper calls ``_add_content_events`` for a finished response, and for a
    stream ``_add_prompt_events`` when it starts and ``record_answers`` when it ends;
    all of them only with content capture on.
    """

    def _add_prompt_events(self, span, request_kwargs: dict) -> None:
        """Record what was sent."""
        messages = read_messages(request_kwargs.get("messages"))
        if not messages and isinstance(request_kwargs.get("prompt"), str):
            messages = [_message("user", request_kwargs["prompt"])]
        record_prompts(span, messages, getattr(self, "config", None))

    def _add_content_events(self, span, result, request_kwargs: dict) -> None:
        """Record what was sent and what came back."""
        self._add_prompt_events(span, request_kwargs)
        record_answers(span, read_answers(result), getattr(self, "config", None))
