"""OpenTelemetry instrumentor for the OpenAI Python SDK.

This instrumentor automatically traces chat completion calls made using the
OpenAI SDK, capturing relevant attributes such as the model name, message count,
and token usage.
"""

import json
import logging
from typing import Any, Dict, Optional

import wrapt
from opentelemetry import trace

from ..config import OTelConfig
from ..routing import is_our_model_call, parse_header_allowlist, record_response_headers
from .base import (
    BaseInstrumentor,
    _server_attributes,
    find_base_url_claim,
    strip_content_attributes,
)
from .decision import (
    PROTOCOL_GRANITE_ADAPTER,
    PROTOCOL_OPENAI_DECISIONS,
    SYSTEM_OPENAI,
    BaseDecisionInstrumentor,
    DecisionQuestion,
    DecisionRequest,
    _get,
    openai_questions,
    provider_for_base_url,
)
from .openai_audio import wrap_audio_resources

logger = logging.getLogger(__name__)

# The Granite Switch adapter that answers decisions. Its other adapters
# (``guardian-core``) generate text and stay chat spans.
GRANITE_DECISION_ADAPTER = "decision"


def _cap_content(config, text):
    """Bound captured content to config.content_max_length (0/None/unset = unlimited)."""
    if text is None:
        return text
    text = str(text)
    max_len = getattr(config, "content_max_length", 0) if config else 0
    if isinstance(max_len, int) and max_len > 0:
        return text[:max_len]
    return text


def _set_number(attrs: Dict[str, Any], key: str, value: Any) -> None:
    """Record a numeric request parameter, and nothing else.

    A caller that leaves a parameter alone may still pass it: frameworks hand the
    SDK its ``NOT_GIVEN`` / ``Omit`` sentinel, or ``None``. Neither is a setting,
    and the sentinel is not a legal attribute value.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        attrs[key] = value


def _responses_content_to_text(content: Any) -> str:
    """Flatten a Responses content value to plain text.

    A content field is either a bare string or a list of typed parts
    (``input_text``, ``output_text``, ...). Only the textual parts carry
    anything worth putting on a span.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = []
        for part in content:
            text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return ""


def granite_adapter_name(kwargs: Dict[str, Any]) -> Optional[str]:
    """The Granite Switch adapter a chat call activates, if any.

    Passed as ``extra_body={"chat_template_kwargs": {"adapter_name": ...}}``.
    """
    adapter = _get(_get(kwargs.get("extra_body"), "chat_template_kwargs"), "adapter_name")
    return str(adapter) if adapter else None


class OpenAIDecisionsTracer(BaseDecisionInstrumentor):
    """Decision spans for calls made with an OpenAI client.

    Covers ``client.decisions.create`` (OpenAI, Azure OpenAI and OpenRouter
    clients alike, and any server that speaks ``/v1/decisions``) and a chat call
    that activates Granite Switch's ``decision`` adapter. Owned by the OpenAI and
    OpenRouter instrumentors and configured by them; it is not an instrumentor of
    its own, so ``GENAI_ENABLED_INSTRUMENTORS=openai`` covers decisions.
    """

    def instrument(self, config: OTelConfig) -> None:
        self.config = config
        self._instrumented = True

    def decisions_request(self, client: Any, kwargs: Dict[str, Any]) -> DecisionRequest:
        """A ``decisions.create`` request (keyword-only in the SDK)."""
        questions = kwargs.get("questions")
        return DecisionRequest(
            protocol=PROTOCOL_OPENAI_DECISIONS,
            system=SYSTEM_OPENAI,
            operation="openai.decisions",
            model=str(kwargs["model"]) if kwargs.get("model") else None,
            provider=provider_for_base_url(
                getattr(client, "base_url", None), self._configured_provider()
            ),
            questions=openai_questions(questions),
            payload={
                "model": kwargs.get("model"),
                "input": kwargs.get("input"),
                "questions": questions,
            },
        )

    def granite_request(self, client: Any, kwargs: Dict[str, Any]) -> DecisionRequest:
        """A chat call through Granite Switch's ``decision`` adapter: one choice question.

        Its options are the labels whose logprobs the caller asked for
        (``logprob_token_ids``); without them the option count is unknown.
        """
        extra_body = kwargs.get("extra_body")
        label_ids = _get(extra_body, "logprob_token_ids")
        options = len(label_ids) if isinstance(label_ids, (list, tuple)) and label_ids else None
        return DecisionRequest(
            protocol=PROTOCOL_GRANITE_ADAPTER,
            system=SYSTEM_OPENAI,
            operation="openai.chat.decision",
            model=str(kwargs["model"]) if kwargs.get("model") else None,
            provider=provider_for_base_url(
                getattr(client, "base_url", None), self._configured_provider()
            ),
            questions=[DecisionQuestion(name=None, type="choice", option_count=options)],
            payload={
                "model": kwargs.get("model"),
                "messages": kwargs.get("messages"),
                "extra_body": extra_body,
            },
        )


def wrap_decisions_resource(owner: BaseInstrumentor, client: Any, span_name: str) -> bool:
    """Trace ``client.decisions.create`` as a DECISION span. Returns whether it was wrapped.

    An ``openai`` release without the Decisions resource has no ``decisions``
    attribute, and the client is left alone. ``with_raw_response.create`` goes
    through the wrapped method, because the SDK builds that wrapper from the
    instance's ``create`` the first time it is asked for, which is after this.
    """
    decisions = getattr(client, "decisions", None)
    original = getattr(decisions, "create", None) if decisions is not None else None
    if not callable(original):
        return False

    def create(*args, **kwargs):
        tracer = _decision_tracer_for(owner)
        try:
            request = tracer.decisions_request(client, kwargs)
        except Exception as e:  # noqa: BLE001 - never let telemetry block the call
            logger.debug("Could not read decisions request: %s", e)
            return original(*args, **kwargs)
        return tracer._traced_decision(span_name, request, original, client, args, kwargs)

    decisions.create = create
    return True


def _decision_tracer_for(owner: BaseInstrumentor) -> OpenAIDecisionsTracer:
    """The decision tracer an instrumentor owns, kept in step with its configuration."""
    tracer = getattr(owner, "_genai_decision_tracer", None)
    if tracer is None:
        tracer = OpenAIDecisionsTracer()
        owner._genai_decision_tracer = tracer
    tracer.config = owner.config
    tracer.tracer = owner.tracer
    tracer._instrumented = True
    tracer._cost_calculator_override = getattr(owner, "_cost_calculator_override", None)
    return tracer


def _with_granite_decisions(owner: BaseInstrumentor, client: Any, original: Any, chat_create: Any):
    """``chat_create``, except that a Granite ``decision`` adapter call is a DECISION span."""

    def dispatch(wrapped, instance, args, kwargs):
        if granite_adapter_name(kwargs) != GRANITE_DECISION_ADAPTER:
            return wrapped(*args, **kwargs)
        tracer = _decision_tracer_for(owner)
        try:
            request = tracer.granite_request(client, kwargs)
        except Exception as e:  # noqa: BLE001
            logger.debug("Could not read Granite decision request: %s", e)
            return wrapped(*args, **kwargs)
        return tracer._traced_decision(
            "openai.chat.decision", request, original, client, args, kwargs
        )

    return wrapt.FunctionWrapper(chat_create, dispatch)


class OpenAIInstrumentor(BaseInstrumentor):
    """Instrumentor for OpenAI SDK"""

    # Content keys: dropped with content capture off (BaseInstrumentor.CONTENT_ATTRIBUTES).
    CONTENT_ATTRIBUTES = frozenset(
        {
            "embedding.text",
        }
    )

    MEDIA_PROVIDER = "openai"
    # What spans from this instrumentor say they are. A subclass for an
    # OpenAI-compatible vendor (MetaInstrumentor) changes these and inherits the
    # rest: usage, streaming, Responses API and content capture.
    GEN_AI_SYSTEM = "openai"
    SPAN_PREFIX = "openai"
    WRAP_DECISIONS = True
    WRAP_AUDIO = True

    def __init__(self):
        """Initialize the instrumentor."""
        super().__init__()
        self._openai_available = False
        self._check_availability()

    def _check_availability(self):
        """Check if OpenAI library is available."""
        try:
            import openai

            self._openai_available = True
            logger.debug("OpenAI library detected and available for instrumentation")
        except ImportError:
            logger.debug("OpenAI library not installed, instrumentation will be skipped")
            self._openai_available = False

    def instrument(self, config: OTelConfig):
        """Instrument OpenAI SDK if available.

        Args:
            config (OTelConfig): The OpenTelemetry configuration object.
        """
        if not self._openai_available:
            logger.debug("Skipping OpenAI instrumentation - library not available")
            return

        self.config = config

        try:
            import openai
            import wrapt

            # Idempotency guard: never stack wrappers if instrument() runs twice.
            if getattr(openai, "_genai_otel_openai_instrumented", False) is True:
                logger.debug("OpenAI already instrumented, skipping")
                self._instrumented = True
                return

            # Instrument sync OpenAI client initialization
            if hasattr(openai, "OpenAI"):
                original_init = openai.OpenAI.__init__

                def wrapped_init(wrapped, instance, args, kwargs):
                    result = wrapped(*args, **kwargs)
                    self._instrument_client(instance)
                    return result

                openai.OpenAI.__init__ = wrapt.FunctionWrapper(original_init, wrapped_init)
                self._instrumented = True
                logger.info("OpenAI instrumentation enabled")

            # Instrument async OpenAI client initialization
            if hasattr(openai, "AsyncOpenAI"):
                original_async_init = openai.AsyncOpenAI.__init__

                def wrapped_async_init(wrapped, instance, args, kwargs):
                    result = wrapped(*args, **kwargs)
                    self._instrument_async_client(instance)
                    return result

                openai.AsyncOpenAI.__init__ = wrapt.FunctionWrapper(
                    original_async_init, wrapped_async_init
                )
                self._instrumented = True
                logger.info("AsyncOpenAI instrumentation enabled")

            if self._instrumented:
                try:
                    openai._genai_otel_openai_instrumented = True
                except Exception:  # noqa: BLE001
                    pass

        except Exception as e:
            logger.error("Failed to instrument OpenAI: %s", e, exc_info=True)
            if config.fail_on_error:
                raise

    @staticmethod
    def _wrap_inits(wrapt, module, classes, marker, accept) -> None:
        """Wrap each class's ``__init__`` once, instrumenting accepted instances.

        For subclasses that own the clients of one OpenAI-compatible vendor
        (MetaInstrumentor, BasetenInstrumentor): ``accept`` decides, per new
        client, whether it is theirs; ``marker`` on the module keeps a second
        ``instrument()`` call from wrapping twice.
        """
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

    def _instrument_client(self, client):
        """Instrument OpenAI client methods.

        Args:
            client: The OpenAI client instance to instrument.
        """
        # A client pointed at an aggregator (OpenRouter, CometAPI) is traced by
        # its dedicated instrumentor; wrapping it here too would emit a
        # duplicate span and double-count token/cost metrics.
        claimed = find_base_url_claim(getattr(client, "base_url", None))
        if claimed:
            logger.debug(
                "Skipping generic OpenAI instrumentation for client handled by "
                "the '%s' instrumentor",
                claimed,
            )
            return
        self._wrap_client(client)

    def _wrap_client(self, client):
        """Wrap a sync client's methods (no claim check; see ``_instrument_client``)."""
        if (
            hasattr(client, "chat")
            and hasattr(client.chat, "completions")
            and hasattr(client.chat.completions, "create")
        ):
            original_create = client.chat.completions.create
            instrumented_create_method = self.create_span_wrapper(
                span_name=f"{self.SPAN_PREFIX}.chat.completion",
                extract_attributes=self._extract_openai_attributes,
            )(original_create)
            client.chat.completions.create = _with_granite_decisions(
                self, client, original_create, instrumented_create_method
            )

        # Embeddings are the retrieval half of a RAG call. Without a span here
        # the trace shows only the generation leg: the lookup that selected the
        # context is invisible, and its tokens and cost go unrecorded.
        if hasattr(client, "embeddings") and hasattr(client.embeddings, "create"):
            original_embeddings_create = client.embeddings.create
            client.embeddings.create = self.create_span_wrapper(
                span_name=f"{self.SPAN_PREFIX}.embeddings",
                extract_attributes=self._extract_embedding_attributes,
            )(original_embeddings_create)

        # The Responses API is the default path for native GPT-5.6+ models --
        # Chat Completions rejects function tools combined with reasoning, so
        # agent runtimes route there. Unwrapped it produced no span at all: the
        # instrumentor loaded, reported success, and captured nothing (#26).
        if hasattr(client, "responses") and hasattr(client.responses, "create"):
            original_responses_create = client.responses.create
            client.responses.create = self.create_span_wrapper(
                span_name=f"{self.SPAN_PREFIX}.responses",
                extract_attributes=self._extract_responses_attributes,
            )(original_responses_create)

        # The Decisions API (`POST /v1/decisions`): a DECISION span, not a chat one.
        if self.WRAP_DECISIONS:
            wrap_decisions_resource(self, client, "openai.decisions")
        # Speech: transcriptions, translations and text-to-speech.
        if self.WRAP_AUDIO:
            wrap_audio_resources(self, client)
        self._install_response_header_hook(client, is_async=False)

    def _install_response_header_hook(self, client, is_async: bool) -> None:
        """Copy allowlisted response headers (router metadata) onto the model-call span.

        An httpx response event hook on this client only: it fires inside the call,
        when the headers arrive (before the first chunk of a stream), while our span
        is current. Off, at the cost of one check, unless an allowlist is configured.
        """
        allowlist = parse_header_allowlist(
            getattr(self.config, "capture_response_headers", None) if self.config else None
        )
        if not allowlist:
            return
        http_client = getattr(client, "_client", None)
        hooks = getattr(http_client, "event_hooks", None)
        if not isinstance(hooks, dict):
            logger.debug("OpenAI client has no httpx event hooks; response headers not captured")
            return
        if getattr(http_client, "_genai_otel_header_hook", False):
            return

        def record(response) -> None:
            span = trace.get_current_span()
            if is_our_model_call(span):
                record_response_headers(span, getattr(response, "headers", None), allowlist)

        if is_async:

            async def hook(response):
                record(response)

        else:

            def hook(response):
                record(response)

        try:
            hooks.setdefault("response", []).append(hook)
            http_client.event_hooks = hooks
            http_client._genai_otel_header_hook = True
        except Exception as e:  # noqa: BLE001 - telemetry must never break the client
            logger.debug("Could not install the response header hook: %s", e)

    def _instrument_async_client(self, client):
        """Instrument AsyncOpenAI client methods.

        Args:
            client: The AsyncOpenAI client instance to instrument.
        """
        claimed = find_base_url_claim(getattr(client, "base_url", None), async_client=True)
        if claimed:
            logger.debug(
                "Skipping generic AsyncOpenAI instrumentation for client handled by "
                "the '%s' instrumentor",
                claimed,
            )
            return
        self._wrap_async_client(client)

    def _wrap_async_client(self, client):
        """Wrap an async client's methods (no claim check; see ``_instrument_async_client``)."""
        if (
            hasattr(client, "chat")
            and hasattr(client.chat, "completions")
            and hasattr(client.chat.completions, "create")
        ):
            original_create = client.chat.completions.create
            instrumented_create_method = self._create_async_span_wrapper(
                span_name=f"{self.SPAN_PREFIX}.chat.completion",
                extract_attributes=self._extract_openai_attributes,
            )(original_create)
            client.chat.completions.create = _with_granite_decisions(
                self, client, original_create, instrumented_create_method
            )

        if hasattr(client, "embeddings") and hasattr(client.embeddings, "create"):
            original_embeddings_create = client.embeddings.create
            client.embeddings.create = self._create_async_span_wrapper(
                span_name=f"{self.SPAN_PREFIX}.embeddings",
                extract_attributes=self._extract_embedding_attributes,
            )(original_embeddings_create)

        if hasattr(client, "responses") and hasattr(client.responses, "create"):
            original_responses_create = client.responses.create
            client.responses.create = self._create_async_span_wrapper(
                span_name=f"{self.SPAN_PREFIX}.responses",
                extract_attributes=self._extract_responses_attributes,
            )(original_responses_create)

        if self.WRAP_DECISIONS:
            wrap_decisions_resource(self, client, "openai.decisions")
        if self.WRAP_AUDIO:
            wrap_audio_resources(self, client)
        self._install_response_header_hook(client, is_async=True)

    async def _call_sampled_out(self, span, span_name, extract_attributes, func, args, kwargs):
        """Make an async call whose span the sampler dropped.

        A sampled-out span has no name and no attributes. The recording path went
        on to write metrics against it and raised ``AttributeError`` out of the
        awaited call, after the provider had answered. Here the span is only made
        current, so what the call does inherits the sampling decision. The request
        is still subject to block policies and still counted: neither may depend
        on trace sampling.
        """
        import time

        from opentelemetry import context as otel_context
        from opentelemetry import trace

        token = otel_context.attach(trace.set_span_in_context(span))
        start_time = time.time()
        try:
            if BaseInstrumentor._blocking_active:
                operation = None
                if extract_attributes:
                    try:
                        operation = extract_attributes(None, args, kwargs).get(
                            "gen_ai.operation.name"
                        )
                    except Exception as e:  # noqa: BLE001
                        logger.debug("Failed to extract attributes for '%s': %s", span_name, e)
                await self._enforce_precall_policy_async(span, kwargs, operation)

            result = await func(*args, **kwargs)

            try:
                if self.request_counter:
                    self.request_counter.add(1, {"operation": span_name})
                if self.latency_histogram:
                    self.latency_histogram.record(
                        time.time() - start_time, {"operation": span_name}
                    )
            except Exception:  # pragma: no cover - metrics must never break the call
                pass
            return result
        finally:
            otel_context.detach(token)
            span.end()

    def _create_async_span_wrapper(self, span_name, extract_attributes=None):
        """Create an async wrapper that adds OpenTelemetry spans around async calls.

        Args:
            span_name: Name for the span.
            extract_attributes: Optional callable to extract span attributes.

        Returns:
            A decorator function for async methods.
        """
        import asyncio
        import time

        from opentelemetry import context as otel_context
        from opentelemetry import trace
        from opentelemetry.trace import SpanKind, Status, StatusCode

        instrumentor = self

        def decorator(func):
            async def async_wrapper(*args, **kwargs):
                tracer = trace.get_tracer(__name__)
                is_streaming = bool(kwargs.get("stream", False))
                # Started explicitly rather than via start_as_current_span: a
                # streamed call outlives this coroutine, and the context
                # manager would close the span at the `await` below.
                span = tracer.start_span(span_name, kind=SpanKind.CLIENT)
                if not span.is_recording():
                    return await instrumentor._call_sampled_out(
                        span, span_name, extract_attributes, func, args, kwargs
                    )
                token = otel_context.attach(trace.set_span_in_context(span))
                handed_to_stream = False
                evaluate_later = False
                result = None
                operation = None
                try:
                    if extract_attributes:
                        # The request side carries content too (the Responses
                        # API's instructions). Only the response side was
                        # stripped here, so an AsyncOpenAI application put its
                        # instructions on the span with content capture off.
                        attrs = strip_content_attributes(
                            instrumentor._with_provider_aliases(
                                extract_attributes(None, args, kwargs)
                            ),
                            instrumentor.config,
                        )
                        for key, value in attrs.items():
                            span.set_attribute(key, value)
                        operation = attrs.get("gen_ai.operation.name")
                        # Endpoint identity, as the sync wrapper records it. The
                        # method is bound to its resource, which leads to the
                        # client's base URL. Without it an async span had no
                        # server.address, so a rule keyed on the host (a
                        # deployment not billed by the token) never applied.
                        try:
                            resource = getattr(func, "__self__", None)
                            for key, value in _server_attributes(resource).items():
                                if key not in attrs:
                                    span.set_attribute(key, value)
                        except Exception as e:  # pragma: no cover - defensive
                            logger.debug(
                                "Could not derive server attributes for '%s': %s", span_name, e
                            )

                    start_time = time.time()
                    try:
                        # Block policies apply to the async client as they do to
                        # the sync one. This wrapper used to skip them, so a
                        # request the policy should have stopped went through.
                        if BaseInstrumentor._blocking_active:
                            await instrumentor._enforce_precall_policy_async(
                                span, kwargs, operation
                            )

                        result = await func(*args, **kwargs)

                        # Awaiting a streamed call yields the iterator, not the
                        # answer: the generation - and with it TTFT, the final
                        # usage chunk and the true duration - happens while the
                        # caller iterates. Closing the span here timed the
                        # handshake instead, which is why async clients
                        # reported no streaming latency and no token usage.
                        #
                        # This also covers callers that ask for response headers
                        # via with_raw_response (litellm does), where the stream
                        # only appears once .parse() is called.
                        handled, value = instrumentor._install_stream_measurement(
                            span, result, start_time, kwargs.get("model", "unknown"), kwargs
                        )
                        if handled:
                            handed_to_stream = True
                            return value

                        duration = time.time() - start_time
                        span.set_attribute("gen_ai.latency", duration)

                        # Extract response attributes
                        response_attrs = strip_content_attributes(
                            instrumentor._extract_response_attributes(result),
                            instrumentor.config,
                        )
                        for key, value in response_attrs.items():
                            span.set_attribute(key, value)

                        # Record metrics
                        instrumentor._record_result_metrics(span, result, start_time, kwargs)

                        # Detectors, before the span ends. They were never run on
                        # this path, so AsyncOpenAI spans carried no evaluation.
                        # In the default mode a worker thread is handed the span
                        # once this coroutine is done with it (see `finally`),
                        # and the caller does not wait.
                        if instrumentor._evaluation_active():
                            if instrumentor._evaluation_in_background():
                                evaluate_later = True
                            else:
                                try:
                                    await instrumentor._run_evaluation_checks_async(
                                        span, args, kwargs, result
                                    )
                                except asyncio.CancelledError:
                                    # The caller has stopped waiting; the
                                    # detectors' findings are still wanted. The
                                    # span goes to the evaluation queue, which
                                    # ends it when they are done.
                                    evaluate_later = True
                                    raise
                                except Exception as e:
                                    logger.warning(
                                        "Failed to run evaluation checks for span '%s': %s",
                                        span_name,
                                        e,
                                    )

                        # Content events only with content capture on. This async path
                        # called them unconditionally, so every AsyncOpenAI application
                        # put prompts and completions on its spans whatever it was told.
                        if instrumentor.config and instrumentor.config.enable_content_capture:
                            instrumentor._add_content_events(span, result, kwargs)

                        span.set_status(Status(StatusCode.OK))
                        return result
                    except Exception as e:
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        span.record_exception(e)
                        raise
                finally:
                    otel_context.detach(token)
                    # The stream wrapper owns the span's end once it takes over,
                    # and so does the worker that runs the detectors.
                    if evaluate_later:
                        instrumentor._end_span_after_evaluation(span, args, kwargs, result)
                    elif not handed_to_stream:
                        span.end()

            return async_wrapper

        return decorator

    def _extract_openai_attributes(self, instance: Any, args: Any, kwargs: Any) -> Dict[str, Any]:
        """Extract attributes from OpenAI API call.

        Args:
            instance: The client instance.
            args: Positional arguments.
            kwargs: Keyword arguments.

        Returns:
            Dict[str, Any]: Dictionary of attributes to set on the span.
        """
        attrs = {}
        model = kwargs.get("model", "unknown")
        messages = kwargs.get("messages", [])

        # Core attributes
        attrs["gen_ai.system"] = self.GEN_AI_SYSTEM
        attrs["gen_ai.request.model"] = model
        attrs["gen_ai.operation.name"] = "chat"  # NEW: operation name
        attrs["gen_ai.request.message_count"] = len(messages)

        # Request parameters (NEW)
        _set_number(attrs, "gen_ai.request.temperature", kwargs.get("temperature"))
        _set_number(attrs, "gen_ai.request.top_p", kwargs.get("top_p"))
        _set_number(attrs, "gen_ai.request.max_tokens", kwargs.get("max_tokens"))
        _set_number(attrs, "gen_ai.request.frequency_penalty", kwargs.get("frequency_penalty"))
        _set_number(attrs, "gen_ai.request.presence_penalty", kwargs.get("presence_penalty"))

        # Tool/function definitions (Phase 3.1)
        if "tools" in kwargs:
            try:
                attrs["llm.tools"] = json.dumps(kwargs["tools"])
            except (TypeError, ValueError) as e:
                logger.debug("Failed to serialize tools: %s", e)

        first_message = self._build_first_message(messages)
        if first_message:
            attrs["gen_ai.request.first_message"] = first_message

        return attrs

    @staticmethod
    def _count_embedding_inputs(value: Any) -> int:
        """Count how many texts an embeddings request covers.

        The API accepts a string, a list of strings, a list of token ids, or a
        list of token-id lists. A list of ints is one pre-tokenised input, not
        N inputs, so counting it by length would overstate a batch of one.
        """
        if value is None:
            return 0
        if isinstance(value, str):
            return 1
        if isinstance(value, (list, tuple)):
            if not value:
                return 0
            if all(isinstance(item, int) for item in value):
                return 1
            return len(value)
        return 1

    def _extract_embedding_attributes(
        self, instance: Any, args: Any, kwargs: Any
    ) -> Dict[str, Any]:
        """Extract attributes from an OpenAI embeddings call.

        Args:
            instance: The client instance.
            args: Positional arguments.
            kwargs: Keyword arguments.

        Returns:
            Dict[str, Any]: Dictionary of attributes to set on the span.
        """
        model = kwargs.get("model", "unknown")

        attrs: Dict[str, Any] = {
            "gen_ai.system": self.GEN_AI_SYSTEM,
            "gen_ai.request.model": model,
            "gen_ai.operation.name": "embeddings",
            # "embedding", singular, is the value CostCalculator.calculate_cost
            # dispatches on. The pricing table's category is "embeddings", so
            # the two deliberately differ; using the plural here would fall
            # through to chat pricing and bill the call at the wrong rate.
            "gen_ai.request.type": "embedding",
            "gen_ai.request.input_count": self._count_embedding_inputs(kwargs.get("input")),
        }

        self.add_embedding_request_attributes(
            attrs,
            dimensions=kwargs.get("dimensions"),
            encoding_format=kwargs.get("encoding_format"),
        )

        return attrs

    @staticmethod
    def _embedding_items(result) -> Optional[list]:
        """Return the embedding items of a response, or None if not embeddings.

        Deliberately strict about the list type: a mock or a chat response
        would otherwise satisfy a bare ``hasattr(result, "data")`` and get
        embedding attributes attached to it.
        """
        data = getattr(result, "data", None)
        if isinstance(data, (list, tuple)) and data and hasattr(data[0], "embedding"):
            return list(data)
        return None

    @staticmethod
    def _responses_output_items(result) -> Optional[list]:
        """Return the Responses ``output`` items, or None if not that shape.

        Checked against ``choices`` first so a Chat Completions response can
        never be read as a Responses one.
        """
        if getattr(result, "choices", None):
            return None
        output = getattr(result, "output", None)
        if isinstance(output, (list, tuple)):
            return list(output)
        return None

    @staticmethod
    def _responses_input_as_messages(raw_input: Any) -> list:
        """Normalise a Responses ``input`` onto the chat ``messages`` shape.

        ``input`` is either a bare string or a list of typed items. Mapping it
        onto the message shape lets the existing content-capture and
        first-message machinery apply unchanged.
        """
        if raw_input is None:
            return []
        if isinstance(raw_input, str):
            return [{"role": "user", "content": raw_input}]
        if isinstance(raw_input, (list, tuple)):
            messages = []
            for item in raw_input:
                if isinstance(item, dict):
                    messages.append(
                        {
                            "role": item.get("role", "user"),
                            "content": _responses_content_to_text(item.get("content", "")),
                        }
                    )
                else:
                    role = getattr(item, "role", None)
                    if role is not None:
                        messages.append(
                            {
                                "role": role,
                                "content": _responses_content_to_text(getattr(item, "content", "")),
                            }
                        )
            return messages
        return []

    @staticmethod
    def _count_responses_input(raw_input: Any) -> int:
        """Count the messages a Responses request carries."""
        if raw_input is None:
            return 0
        if isinstance(raw_input, str):
            return 1
        if isinstance(raw_input, (list, tuple)):
            return len(raw_input)
        return 1

    def _extract_responses_attributes(
        self, instance: Any, args: Any, kwargs: Any
    ) -> Dict[str, Any]:
        """Extract span attributes from a Responses API call.

        Args:
            instance: The client instance.
            args: Positional arguments.
            kwargs: Keyword arguments.

        Returns:
            Dict[str, Any]: Dictionary of attributes to set on the span.
        """
        attrs: Dict[str, Any] = {}
        raw_input = kwargs.get("input")

        attrs["gen_ai.system"] = self.GEN_AI_SYSTEM
        attrs["gen_ai.request.model"] = kwargs.get("model", "unknown")
        attrs["gen_ai.operation.name"] = "chat"
        attrs["gen_ai.request.message_count"] = self._count_responses_input(raw_input)

        config = getattr(self, "config", None)
        instructions = kwargs.get("instructions")
        if instructions:
            attrs["gen_ai.request.instructions"] = _cap_content(config, instructions)

        _set_number(attrs, "gen_ai.request.temperature", kwargs.get("temperature"))
        _set_number(attrs, "gen_ai.request.top_p", kwargs.get("top_p"))
        # Responses spells the output cap `max_output_tokens`; the semantic
        # convention attribute stays `gen_ai.request.max_tokens`.
        _set_number(attrs, "gen_ai.request.max_tokens", kwargs.get("max_output_tokens"))

        if "tools" in kwargs:
            try:
                attrs["llm.tools"] = json.dumps(kwargs["tools"])
            except (TypeError, ValueError) as e:
                logger.debug("Failed to serialize tools: %s", e)

        first_message = self._build_first_message(self._responses_input_as_messages(raw_input))
        if first_message:
            attrs["gen_ai.request.first_message"] = first_message

        return attrs

    # Responses stream events that carry the final response, and with it the usage.
    _RESPONSES_TERMINAL_EVENTS = ("response.completed", "response.incomplete", "response.failed")

    def _accumulate_stream_usage(self, timing, chunk) -> None:
        """Take a streamed Responses call's usage from its terminal event.

        A Responses stream ends with ``response.completed`` (or ``.incomplete`` when an
        output cap was hit, ``.failed`` on error), and the usage is on that event's
        ``response``, not on the event itself. The finalizer reads ``.usage`` from the last
        chunk, so a streamed Responses call recorded no tokens and was never priced.
        Chat Completions streams carry ``usage`` on the final chunk and are left to the
        finalizer, as before.

        Which of the two this stream is gets decided on its first chunk. Every
        Responses event has a ``type``; a chat chunk has none, and asking one of
        the SDK's models for an attribute it lacks, on every chunk, was a
        noticeable part of what reading a stream cost.
        """
        is_responses = timing.usage_in_events
        if is_responses is None:
            is_responses = timing.usage_in_events = isinstance(getattr(chunk, "type", None), str)
        if not is_responses or chunk.type not in self._RESPONSES_TERMINAL_EVENTS:
            return
        response = getattr(chunk, "response", None)
        usage = self._extract_usage(response) if response is not None else None
        if usage:
            timing.usage = usage

    def _extract_usage(self, result) -> Optional[Dict[str, int]]:
        """Extract token usage from OpenAI response.

        Args:
            result: The API response object.

        Returns:
            Optional[Dict[str, int]]: Dictionary with token counts or None.
        """
        if hasattr(result, "usage") and result.usage:
            usage = result.usage

            # The Responses API reports input_tokens/output_tokens where Chat
            # Completions reports prompt_tokens/completion_tokens. Map onto the
            # canonical keys base.py consumes -- it emits both spellings. If
            # this returned None instead, base.py would treat the span as
            # having no usage and price it at zero rather than flag it.
            if getattr(usage, "prompt_tokens", None) is None and hasattr(usage, "input_tokens"):
                responses_usage: Dict[str, Any] = {
                    "prompt_tokens": getattr(usage, "input_tokens", 0) or 0,
                    "completion_tokens": getattr(usage, "output_tokens", 0) or 0,
                    "total_tokens": getattr(usage, "total_tokens", 0) or 0,
                }
                # Reasoning tokens are billed as output, so they are attributed
                # there rather than tracked as a separate bucket.
                out_details = getattr(usage, "output_tokens_details", None)
                reasoning = getattr(out_details, "reasoning_tokens", 0) if out_details else 0
                if reasoning:
                    responses_usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
                in_details = getattr(usage, "input_tokens_details", None)
                cached = getattr(in_details, "cached_tokens", None) if in_details else None
                if cached:
                    responses_usage["cache_read_input_tokens"] = cached
                return responses_usage

            usage_dict = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "total_tokens": getattr(usage, "total_tokens", 0),
            }

            # Extract reasoning tokens for o1/o3 models (Phase 3.2). Surfaced
            # to base.py as `gen_ai.usage.reasoning_tokens` (upstream
            # semantic-conventions-genai#76).
            if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
                details = usage.completion_tokens_details
                usage_dict["completion_tokens_details"] = {
                    "reasoning_tokens": getattr(details, "reasoning_tokens", 0)
                }

            # Extract OpenAI prompt-cache reads. The Chat Completions API
            # reports cached prompt tokens under prompt_tokens_details.
            # cached_tokens; conceptually identical to Anthropic's
            # cache_read_input_tokens, so surface it under the same canonical
            # key for base.py to emit as
            # `gen_ai.usage.cache_read.input_tokens`.
            if hasattr(usage, "prompt_tokens_details") and usage.prompt_tokens_details:
                cached_tokens = getattr(usage.prompt_tokens_details, "cached_tokens", None)
                if cached_tokens:
                    usage_dict["cache_read_input_tokens"] = cached_tokens

            # Per-modality breakdown (semantic-conventions-genai#440). OpenAI
            # reports audio tokens on both detail objects for the realtime and
            # audio-preview models, and text/image tokens on the Responses API.
            # Normalised into the flat keys base.py emits from.
            self._collect_modality_tokens(usage, usage_dict)

            return usage_dict
        return None

    @staticmethod
    def _collect_modality_tokens(usage, usage_dict: Dict[str, Any]) -> None:
        """Copy per-modality token counts off OpenAI's usage detail objects.

        Only counts the provider actually reported are copied; a missing detail
        is left absent rather than defaulted to zero, so a consumer can tell
        "no audio in this request" from "this model does not report modality".
        """
        for details_attr, direction in (
            ("prompt_tokens_details", "input"),
            ("completion_tokens_details", "output"),
        ):
            details = getattr(usage, details_attr, None)
            if not details:
                continue
            for modality in ("text", "image", "audio"):
                value = getattr(details, f"{modality}_tokens", None)
                if isinstance(value, (int, float)) and value > 0:
                    usage_dict[f"{modality}_{direction}_tokens"] = int(value)

    def _extract_response_attributes(self, result) -> Dict[str, Any]:
        """Extract response attributes from OpenAI response.

        Args:
            result: The API response object.

        Returns:
            Dict[str, Any]: Dictionary of response attributes.
        """
        attrs = {}

        # Response ID
        if hasattr(result, "id"):
            attrs["gen_ai.response.id"] = result.id

        # Response model (actual model used, may differ from request)
        if hasattr(result, "model"):
            attrs["gen_ai.response.model"] = result.model

        # Embeddings responses carry vectors instead of choices. Recording the
        # count and the dimension is what makes a retrieval span diagnosable:
        # a silently truncated `dimensions` request or a short batch shows up
        # here and nowhere else.
        items = self._embedding_items(result)
        if items is not None:
            attrs["gen_ai.response.embedding_count"] = len(items)
            try:
                attrs["gen_ai.response.vector_size"] = len(items[0].embedding)
            except (TypeError, AttributeError) as e:
                logger.debug("Failed to measure embedding vector: %s", e)
            return attrs

        # Responses carries output[] rather than choices[]: the completion,
        # the tool calls and the reasoning items all live there.
        output_items = self._responses_output_items(result)
        if output_items is not None:
            finish_reason = self._extract_finish_reason(result)
            if finish_reason:
                attrs["gen_ai.response.finish_reasons"] = [finish_reason]

            tc_idx = 0
            for item in output_items:
                if getattr(item, "type", None) != "function_call":
                    continue
                prefix = f"llm.output_messages.0.message.tool_calls.{tc_idx}"
                call_id = getattr(item, "call_id", None) or getattr(item, "id", None)
                if call_id:
                    attrs[f"{prefix}.tool_call.id"] = call_id
                name = getattr(item, "name", None)
                if name:
                    attrs[f"{prefix}.tool_call.function.name"] = name
                arguments = getattr(item, "arguments", None)
                if arguments is not None:
                    attrs[f"{prefix}.tool_call.function.arguments"] = arguments
                tc_idx += 1
            return attrs

        # Finish reasons
        if hasattr(result, "choices") and result.choices:
            finish_reasons = [
                choice.finish_reason
                for choice in result.choices
                if hasattr(choice, "finish_reason")
            ]
            if finish_reasons:
                attrs["gen_ai.response.finish_reasons"] = finish_reasons

            # Tool calls extraction (Phase 3.1)
            for choice_idx, choice in enumerate(result.choices):
                message = getattr(choice, "message", None)
                if message and hasattr(message, "tool_calls") and message.tool_calls:
                    for tc_idx, tool_call in enumerate(message.tool_calls):
                        prefix = f"llm.output_messages.{choice_idx}.message.tool_calls.{tc_idx}"
                        if hasattr(tool_call, "id"):
                            attrs[f"{prefix}.tool_call.id"] = tool_call.id
                        if hasattr(tool_call, "function"):
                            if hasattr(tool_call.function, "name"):
                                attrs[f"{prefix}.tool_call.function.name"] = tool_call.function.name
                            if hasattr(tool_call.function, "arguments"):
                                attrs[f"{prefix}.tool_call.function.arguments"] = (
                                    tool_call.function.arguments
                                )

        return attrs

    def _add_content_events(self, span, result, request_kwargs: dict):
        """Add prompt and completion content as span events and attributes.

        Args:
            span: The OpenTelemetry span.
            result: The API response object.
            request_kwargs: The original request kwargs.
        """
        config = getattr(self, "config", None)

        # Embeddings requests carry `input` rather than `messages`. The text
        # that was embedded is the whole point of a retrieval span - without it
        # you can see that a lookup happened but not what it looked for.
        # Reached only when enable_content_capture is on; base.py gates the
        # call to this method on it.
        #
        # The Responses API also keys on `input`, so the request alone cannot
        # tell the two apart -- routing on it sent every Responses call down
        # the retrieval path, dropping the completion and labelling the span
        # `embedding.model_name`. Decide on the response shape, which is
        # unambiguous.
        if (
            "input" in request_kwargs
            and not request_kwargs.get("messages")
            and self._embedding_items(result) is not None
        ):
            self._add_embedding_content(span, result, request_kwargs, config)
            return

        output_items = self._responses_output_items(result)
        if output_items is not None:
            self._add_responses_content(span, result, request_kwargs, config, output_items)
            return

        # Add prompt content events
        messages = request_kwargs.get("messages", [])
        for idx, message in enumerate(messages):
            if isinstance(message, dict):
                role = message.get("role", "unknown")
                content = message.get("content", "")
                span.add_event(
                    f"gen_ai.prompt.{idx}",
                    attributes={
                        "gen_ai.prompt.role": role,
                        "gen_ai.prompt.content": _cap_content(config, content),
                    },
                )

        # Add completion content events AND attributes (for evaluation processor)
        if hasattr(result, "choices") and result.choices:
            response_text = None
            for idx, choice in enumerate(result.choices):
                if hasattr(choice, "message") and hasattr(choice.message, "content"):
                    content = _cap_content(config, choice.message.content)
                    # Add as event for observability. A tool-call answer has no
                    # text (content is None): the event is still recorded, without
                    # a None attribute the SDK would reject with a warning.
                    event_attributes = {"gen_ai.completion.role": "assistant"}
                    if content is not None:
                        event_attributes["gen_ai.completion.content"] = content
                    span.add_event(f"gen_ai.completion.{idx}", attributes=event_attributes)
                    # Capture first completion for evaluation
                    if idx == 0:
                        response_text = content

            # Set as attribute for evaluation processor
            if response_text:
                span.set_attribute("gen_ai.response", response_text)

    def _add_responses_content(self, span, result, request_kwargs: dict, config, output_items):
        """Attach Responses prompts and completions to a span.

        Prompts come from `input` (normalised onto the message shape) and the
        completion from the `message` items of `output[]`; `reasoning` and
        `function_call` items carry no user-visible text and are recorded as
        attributes elsewhere.
        """
        instructions = request_kwargs.get("instructions")
        if instructions:
            span.add_event(
                "gen_ai.prompt.system",
                attributes={
                    "gen_ai.prompt.role": "system",
                    "gen_ai.prompt.content": _cap_content(config, instructions),
                },
            )

        for idx, message in enumerate(
            self._responses_input_as_messages(request_kwargs.get("input"))
        ):
            span.add_event(
                f"gen_ai.prompt.{idx}",
                attributes={
                    "gen_ai.prompt.role": message["role"],
                    "gen_ai.prompt.content": _cap_content(config, message["content"]),
                },
            )

        response_text = None
        completion_idx = 0
        for item in output_items:
            if getattr(item, "type", None) != "message":
                continue
            text = _responses_content_to_text(getattr(item, "content", ""))
            if not text:
                continue
            content = _cap_content(config, text)
            span.add_event(
                f"gen_ai.completion.{completion_idx}",
                attributes={
                    "gen_ai.completion.role": getattr(item, "role", "assistant"),
                    "gen_ai.completion.content": content,
                },
            )
            if completion_idx == 0:
                response_text = content
            completion_idx += 1

        # Set as attribute for the evaluation processor.
        if response_text:
            span.set_attribute("gen_ai.response", response_text)

    def _add_embedding_content(self, span, result, request_kwargs: dict, config):
        """Attach the embedded text (and optionally vectors) to a span.

        Args:
            span: The OpenTelemetry span.
            result: The embeddings response object.
            request_kwargs: The original request kwargs.
            config: The active OTelConfig, or None.
        """
        model = request_kwargs.get("model", "unknown")
        span.set_attribute("embedding.model_name", model)

        raw_input = request_kwargs.get("input")
        if isinstance(raw_input, str):
            texts = [raw_input]
        elif isinstance(raw_input, (list, tuple)) and not all(
            isinstance(item, int) for item in raw_input
        ):
            texts = [item for item in raw_input if isinstance(item, str)]
        else:
            # Pre-tokenised input: there is no text to record.
            texts = []

        if texts:
            span.set_attribute("embedding.text", _cap_content(config, texts[0]))
            for idx, text in enumerate(texts):
                span.add_event(
                    f"gen_ai.embedding.{idx}",
                    attributes={"gen_ai.embedding.content": _cap_content(config, text)},
                )

        # Vectors are large enough to dominate a span and are rarely wanted, so
        # they stay off unless explicitly requested.
        if config is not None and getattr(config, "capture_embedding_vectors", False):
            items = self._embedding_items(result)
            if items:
                try:
                    span.set_attribute("embedding.vector", json.dumps(list(items[0].embedding)))
                    span.set_attribute("embedding.vector.dimension", len(items[0].embedding))
                except (TypeError, ValueError, AttributeError) as e:
                    logger.debug("Failed to serialize embedding vector: %s", e)

    def _extract_finish_reason(self, result) -> Optional[str]:
        """Extract finish reason from OpenAI response.

        Args:
            result: The OpenAI API response object.

        Returns:
            Optional[str]: The finish reason string or None if not available.
        """
        try:
            if hasattr(result, "choices") and result.choices:
                # Get the first finish_reason from the first choice
                first_choice = result.choices[0]
                if hasattr(first_choice, "finish_reason"):
                    return first_choice.finish_reason

            # Responses reports a terminal `status`. When it stopped short,
            # incomplete_details.reason says why, which is the answer an
            # operator actually needs -- prefer it over the bare "incomplete".
            details = getattr(result, "incomplete_details", None)
            reason = getattr(details, "reason", None) if details is not None else None
            if isinstance(reason, str) and reason:
                return reason
            status = getattr(result, "status", None)
            if isinstance(status, str) and status:
                return status
        except Exception as e:
            logger.debug("Failed to extract finish_reason: %s", e)
        return None
