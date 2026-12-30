"""OpenTelemetry instrumentor for the Groq SDK.

This instrumentor automatically traces chat completion calls to Groq models,
capturing relevant attributes such as the model name and token usage.
"""

import logging
import time
from typing import Any, Dict, Optional

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from ..config import OTelConfig
from .base import BaseInstrumentor
from .message_content import MessageContentMixin

logger = logging.getLogger(__name__)


def _cap_content(config, text):
    """Bound captured content to config.content_max_length (0/None/unset = unlimited)."""
    if text is None:
        return text
    text = str(text)
    max_len = getattr(config, "content_max_length", 0) if config else 0
    if isinstance(max_len, int) and max_len > 0:
        return text[:max_len]
    return text


class GroqInstrumentor(MessageContentMixin, BaseInstrumentor):
    """Instrumentor for Groq"""

    MEDIA_PROVIDER = "groq"

    def __init__(self):
        """Initialize the instrumentor."""
        super().__init__()
        self._groq_available = False
        self._check_availability()

    def _check_availability(self):
        """Check if Groq library is available."""
        try:
            import groq

            self._groq_available = True
            logger.debug("Groq library detected and available for instrumentation")
        except ImportError:
            logger.debug("Groq library not installed, instrumentation will be skipped")
            self._groq_available = False

    def instrument(self, config: OTelConfig):
        """Instrument Groq SDK if available.

        Args:
            config (OTelConfig): The OpenTelemetry configuration object.
        """
        if not self._groq_available:
            logger.debug("Skipping Groq instrumentation - library not available")
            return

        self.config = config

        try:
            import groq

            # Idempotency guard: never stack wrappers if instrument() runs twice.
            if getattr(groq.Groq, "_genai_otel_groq_instrumented", False) is True:
                logger.debug("Groq already instrumented, skipping")
                self._instrumented = True
                return

            original_init = groq.Groq.__init__

            def wrapped_init(instance, *args, **kwargs):
                original_init(instance, *args, **kwargs)
                self._instrument_client(instance)
                # NOTE: __init__ must return None; returning `instance` raises
                # "TypeError: __init__() should return None" on every construction.

            groq.Groq.__init__ = wrapped_init
            try:
                groq.Groq._genai_otel_groq_instrumented = True
            except Exception:  # noqa: BLE001
                pass
            self._instrumented = True
            logger.info("Groq instrumentation enabled")

        except Exception as e:
            logger.error("Failed to instrument Groq: %s", e, exc_info=True)
            if config.fail_on_error:
                raise

    def _instrument_client(self, client):
        """Instrument Groq client methods.

        Args:
            client: The Groq client instance to instrument.
        """
        original_create = client.chat.completions.create

        def wrapped_create(*args, **kwargs):
            # Started explicitly rather than with `with`: a streamed call
            # outlives this function, and the context manager would close the
            # span before the first token arrived.
            span = self.tracer.start_span("groq.chat.completions")
            token = otel_context.attach(trace.set_span_in_context(span))
            start_time = time.time()
            handed_to_stream = False
            evaluate_later = False
            result = None
            try:
                model = kwargs.get("model", "unknown")

                span.set_attribute("gen_ai.system", "groq")
                span.set_attribute("gen_ai.operation.name", "chat")
                span.set_attribute("gen_ai.request.model", model)

                # Capture request content for evaluation support
                messages = kwargs.get("messages", [])
                if messages:
                    try:
                        fm = self._build_first_message(messages)
                        if fm:
                            span.set_attribute("gen_ai.request.first_message", fm)
                    except (IndexError, AttributeError) as e:
                        logger.debug("Failed to extract request content: %s", e)

                if self.request_counter:
                    self.request_counter.add(1, {"model": model, "provider": "groq"})

                # Block policies apply here as they do through the shared span
                # wrapper. This path builds its own span and ran none, so a
                # request the policy should have stopped was sent anyway.
                self._apply_block_policies(span, kwargs)

                result = original_create(*args, **kwargs)

                handled, value = self._install_stream_measurement(
                    span, result, start_time, model, kwargs
                )
                if handled:
                    handed_to_stream = True
                    return value

                self._record_result_metrics(span, result, 0, kwargs)

                # Capture response content for evaluation support
                response_attrs = self._extract_response_attributes(result)
                for key, value in response_attrs.items():
                    span.set_attribute(key, value)

                # Detectors, before the span ends: here, or on a worker thread
                # that is handed the span in `finally` and ends it.
                evaluate_later = self._evaluate_or_defer(span, args, kwargs, result)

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
                    self._end_span_after_evaluation(span, args, kwargs, result)
                elif not handed_to_stream:
                    span.end()

        client.chat.completions.create = wrapped_create

    def _extract_usage(self, result) -> Optional[Dict[str, int]]:
        """Extract token usage from Groq response.

        Args:
            result: The API response object.

        Returns:
            Optional[Dict[str, int]]: Dictionary with token counts or None.
        """
        if hasattr(result, "usage"):
            return {
                "prompt_tokens": result.usage.prompt_tokens,
                "completion_tokens": result.usage.completion_tokens,
                "total_tokens": result.usage.total_tokens,
            }
        return None

    def _extract_response_attributes(self, result) -> Dict[str, Any]:
        """Extract response attributes from Groq response for evaluation support.

        Args:
            result: The API response object.

        Returns:
            Dict[str, Any]: Dictionary of response attributes.
        """
        attrs = {}

        # Extract response content for evaluation support
        try:
            # Groq responses use OpenAI-compatible format: choices[0].message.content
            if hasattr(result, "choices") and result.choices:
                first_choice = result.choices[0]
                if hasattr(first_choice, "message") and hasattr(first_choice.message, "content"):
                    response_content = first_choice.message.content
                    if response_content:
                        attrs["gen_ai.response"] = _cap_content(
                            getattr(self, "config", None), response_content
                        )
        except (IndexError, AttributeError) as e:
            logger.debug("Failed to extract response content: %s", e)

        return attrs
