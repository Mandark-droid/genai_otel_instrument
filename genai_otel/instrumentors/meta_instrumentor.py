"""OpenTelemetry instrumentor for Meta's model APIs.

Meta serves its models through two APIs, and both are traced as
``gen_ai.system = "meta"``:

* **Meta API** (``https://api.meta.ai/v1``): the Muse models (``muse-ember-1.0``,
  ``muse-spark-1.3``, ...). OpenAI-compatible, called with the ``openai`` client.
* **Llama API** (``https://api.llama.com``): Llama models, called with Meta's own
  ``llama-api-client`` package, or with the ``openai`` client through its
  OpenAI-compatible ``/compat/v1`` path.

An ``openai`` client pointed at either host is claimed, so the generic OpenAI
instrumentor leaves it alone (one span per call, not two, and no longer
``gen_ai.system = "openai"``). Everything the OpenAI instrumentor does for such a
client is inherited: chat completions, the Responses API, streaming with
``stream_options.include_usage``, tool calls, reasoning and cached-token counts.
Verified against the live Meta API on 2026-12-06 (see
``docs/specs/meta-api-support.md`` section 12).

The native ``llama-api-client`` answers in its own shape: the reply is in
``completion_message``, the stop reason is ``stop_reason`` and token counts come as
a ``metrics`` list (``num_prompt_tokens``, ``num_completion_tokens``,
``num_total_tokens``). That shape is read from the package source (0.6.0); it has
not been exercised against the live Llama API. A response without those metrics
records no token counts and no cost, never zeros.

Plain ``urllib`` calls are not visible to any instrumentor; call the API through
the ``openai`` client instead.
"""

import json
import logging
from typing import Any, Dict, Optional

from ..config import OTelConfig
from .base import find_base_url_claim, register_base_url_claim
from .openai_instrumentor import OpenAIInstrumentor, _cap_content

logger = logging.getLogger(__name__)

#: Hosts whose clients this instrumentor owns.
META_HOSTS = ("api.meta.ai", "api.llama.com")
_CLAIM_NAME = "meta"

# Token metrics in a native Llama API response, mapped to the canonical usage keys.
_LLAMA_METRIC_KEYS = {
    "num_prompt_tokens": "prompt_tokens",
    "num_completion_tokens": "completion_tokens",
    "num_total_tokens": "total_tokens",
}


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a model object or a dict."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _content_text(content: Any) -> Optional[str]:
    """Text of a Llama API message content: a string, a text item, or a list of items."""
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = [_content_text(item) for item in content]
        texts = [p for p in parts if p]
        return "".join(texts) if texts else None
    text = _get(content, "text")
    return text if isinstance(text, str) else None


class MetaInstrumentor(OpenAIInstrumentor):
    """Instrumentor for the Meta API (Muse) and the Llama API."""

    GEN_AI_SYSTEM = "meta"
    SPAN_PREFIX = "meta"
    MEDIA_PROVIDER = "meta"
    # Neither API serves the Decisions protocol. Speech (muse-voice-transcribe-1.0)
    # is listed by /v1/models but not verified, so audio stays unwrapped for now.
    WRAP_DECISIONS = False
    WRAP_AUDIO = False

    def __init__(self):
        """Initialize the instrumentor."""
        super().__init__()
        self._llama_api_available = False
        try:
            import llama_api_client  # noqa: F401

            self._llama_api_available = True
        except ImportError:
            logger.debug("llama-api-client not installed; native Llama API calls not traced")

    # ------------------------------------------------------------------ setup
    def instrument(self, config: OTelConfig):
        """Claim Meta hosts on ``openai`` clients and wrap ``llama-api-client``."""
        self.config = config
        if not (self._openai_available or self._llama_api_available):
            logger.debug("Skipping Meta instrumentation - neither openai nor llama-api-client")
            return
        try:
            import wrapt

            for host in META_HOSTS:
                register_base_url_claim(host, _CLAIM_NAME, covers_async=True)

            if self._openai_available:
                import openai

                self._wrap_inits(
                    wrapt,
                    openai,
                    (("OpenAI", self._wrap_client), ("AsyncOpenAI", self._wrap_async_client)),
                    "_genai_otel_meta_instrumented",
                    self.is_meta_client,
                )

            if self._llama_api_available:
                import llama_api_client

                self._wrap_inits(
                    wrapt,
                    llama_api_client,
                    (
                        ("LlamaAPIClient", self._wrap_llama_client),
                        ("AsyncLlamaAPIClient", self._wrap_async_llama_client),
                    ),
                    "_genai_otel_meta_instrumented",
                    lambda client: True,
                )

            self._instrumented = True
            logger.info("Meta instrumentation enabled")
        except Exception as e:
            logger.error("Failed to instrument Meta: %s", e, exc_info=True)
            if config.fail_on_error:
                raise

    @staticmethod
    def _wrap_inits(wrapt, module, classes, marker, accept) -> None:
        """Wrap each class's ``__init__`` once, instrumenting accepted instances."""
        if getattr(module, marker, False) is True:
            return
        for class_name, wrap_instance in classes:
            cls = getattr(module, class_name, None)
            if cls is None:
                continue

            def wrapped_init(
                wrapped, instance, args, kwargs, _wrap=wrap_instance, _name=class_name
            ):
                result = wrapped(*args, **kwargs)
                try:
                    if accept(instance):
                        _wrap(instance)
                except Exception as e:  # noqa: BLE001 - telemetry must never break the client
                    logger.debug("Could not instrument %s client: %s", _name, e)
                return result

            cls.__init__ = wrapt.FunctionWrapper(cls.__init__, wrapped_init)
        try:
            setattr(module, marker, True)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def is_meta_client(client: Any) -> bool:
        """Whether an ``openai`` client points at a Meta host (the same rule as the claim)."""
        return find_base_url_claim(getattr(client, "base_url", None)) == _CLAIM_NAME

    def _wrap_llama_client(self, client: Any) -> None:
        completions = getattr(getattr(client, "chat", None), "completions", None)
        if completions is not None and hasattr(completions, "create"):
            completions.create = self.create_span_wrapper(
                span_name="meta.chat.completion",
                extract_attributes=self._extract_llama_attributes,
            )(completions.create)

    def _wrap_async_llama_client(self, client: Any) -> None:
        completions = getattr(getattr(client, "chat", None), "completions", None)
        if completions is not None and hasattr(completions, "create"):
            completions.create = self._create_async_span_wrapper(
                span_name="meta.chat.completion",
                extract_attributes=self._extract_llama_attributes,
            )(completions.create)

    # --------------------------------------------------- native request shape
    def _extract_llama_attributes(self, instance: Any, args: Any, kwargs: Any) -> Dict[str, Any]:
        """Request attributes of a native ``llama-api-client`` chat call."""
        messages = kwargs.get("messages") or []
        attrs: Dict[str, Any] = {
            "gen_ai.system": self.GEN_AI_SYSTEM,
            "gen_ai.request.model": kwargs.get("model", "unknown"),
            "gen_ai.operation.name": "chat",
            "gen_ai.request.message_count": len(messages),
        }
        for kwarg, attr in (
            ("temperature", "gen_ai.request.temperature"),
            ("top_p", "gen_ai.request.top_p"),
            ("top_k", "gen_ai.request.top_k"),
            ("max_completion_tokens", "gen_ai.request.max_tokens"),
            ("repetition_penalty", "gen_ai.request.repetition_penalty"),
        ):
            if kwargs.get(kwarg) is not None:
                attrs[attr] = kwargs[kwarg]
        if "stream" in kwargs:
            attrs["gen_ai.request.stream"] = bool(kwargs.get("stream"))
        if kwargs.get("tools"):
            try:
                attrs["llm.tools"] = json.dumps(kwargs["tools"])
            except (TypeError, ValueError) as e:
                logger.debug("Failed to serialize tools: %s", e)
        first_message = self._build_first_message(messages)
        if first_message:
            attrs["gen_ai.request.first_message"] = first_message
        return attrs

    # -------------------------------------------------- native response shape
    @staticmethod
    def _is_llama_response(result: Any) -> bool:
        return result is not None and _get(result, "completion_message") is not None

    @staticmethod
    def _llama_usage(metrics: Any) -> Optional[Dict[str, int]]:
        """Canonical usage from a Llama API ``metrics`` list, or None when it has no tokens."""
        if not isinstance(metrics, (list, tuple)):
            return None
        usage: Dict[str, int] = {}
        for metric in metrics:
            key = _LLAMA_METRIC_KEYS.get(_get(metric, "metric"))
            value = _get(metric, "value")
            if key and isinstance(value, (int, float)) and not isinstance(value, bool):
                usage[key] = int(value)
        if "prompt_tokens" not in usage and "completion_tokens" not in usage:
            return None
        if "total_tokens" not in usage:
            usage["total_tokens"] = usage.get("prompt_tokens", 0) + usage.get(
                "completion_tokens", 0
            )
        usage.setdefault("prompt_tokens", 0)
        usage.setdefault("completion_tokens", 0)
        return usage

    def _extract_usage(self, result) -> Optional[Dict[str, int]]:
        if self._is_llama_response(result):
            return self._llama_usage(_get(result, "metrics"))
        event = _get(result, "event") if result is not None else None
        if event is not None and not isinstance(result, dict):
            return self._llama_usage(_get(event, "metrics"))
        return super()._extract_usage(result)

    def _accumulate_stream_usage(self, timing, chunk) -> None:
        """A native Llama API stream reports tokens on its ``metrics`` event."""
        event = _get(chunk, "event")
        if event is None:
            super()._accumulate_stream_usage(timing, chunk)
            return
        usage = self._llama_usage(_get(event, "metrics"))
        if usage:
            timing.usage = usage

    def _extract_response_attributes(self, result) -> Dict[str, Any]:
        if not self._is_llama_response(result):
            return super()._extract_response_attributes(result)
        attrs: Dict[str, Any] = {}
        if _get(result, "id"):
            attrs["gen_ai.response.id"] = _get(result, "id")
        message = _get(result, "completion_message")
        stop = _get(message, "stop_reason")
        if stop:
            attrs["gen_ai.response.finish_reasons"] = [stop]
        for idx, call in enumerate(_get(message, "tool_calls") or []):
            prefix = f"llm.output_messages.0.message.tool_calls.{idx}"
            if _get(call, "id"):
                attrs[f"{prefix}.tool_call.id"] = _get(call, "id")
            function = _get(call, "function")
            if _get(function, "name"):
                attrs[f"{prefix}.tool_call.function.name"] = _get(function, "name")
            if _get(function, "arguments") is not None:
                attrs[f"{prefix}.tool_call.function.arguments"] = _get(function, "arguments")
        return attrs

    def _extract_finish_reason(self, result) -> Optional[str]:
        if self._is_llama_response(result):
            return _get(_get(result, "completion_message"), "stop_reason")
        return super()._extract_finish_reason(result)

    def _add_content_events(self, span, result, request_kwargs: dict):
        if not self._is_llama_response(result):
            super()._add_content_events(span, result, request_kwargs)
            return
        config = getattr(self, "config", None)
        for idx, message in enumerate(request_kwargs.get("messages") or []):
            if isinstance(message, dict):
                span.add_event(
                    f"gen_ai.prompt.{idx}",
                    attributes={
                        "gen_ai.prompt.role": message.get("role", "unknown"),
                        "gen_ai.prompt.content": _cap_content(
                            config, _content_text(message.get("content")) or ""
                        ),
                    },
                )
        text = _content_text(_get(_get(result, "completion_message"), "content"))
        if text is not None:
            text = _cap_content(config, text)
            span.add_event(
                "gen_ai.completion.0",
                attributes={
                    "gen_ai.completion.role": "assistant",
                    "gen_ai.completion.content": text,
                },
            )
            if text:
                span.set_attribute("gen_ai.response", text)
