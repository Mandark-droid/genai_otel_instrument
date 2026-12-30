"""OpenTelemetry instrumentor for the Mistral AI SDK (v1.0+).

This instrumentor automatically traces chat calls to Mistral AI models,
capturing relevant attributes such as the model name and token usage.

Supports Mistral SDK v1.0+ with the new API structure:
- Mistral.chat.complete()
- Mistral.chat.stream()
- Mistral.embeddings.create()
"""

import logging
import time
from typing import Any, Dict, Optional

from opentelemetry.trace import Status, StatusCode

from ..config import OTelConfig
from .base import BaseInstrumentor
from .message_content import MessageContentMixin, record_answers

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


class MistralAIInstrumentor(MessageContentMixin, BaseInstrumentor):
    """Instrumentor for Mistral AI SDK v1.0+"""

    def instrument(self, config: OTelConfig):
        self.config = config
        try:
            import wrapt
            from mistralai import Mistral

            # Get access to the chat and embeddings modules
            # In Mistral SDK v1.0+, structure is:
            # - Mistral client has .chat and .embeddings properties
            # - These are bound methods that call internal APIs
            # Store original methods at module level before any instances are created
            if not hasattr(Mistral, "_genai_otel_instrumented"):
                self._wrap_mistral_methods(Mistral, wrapt)
                Mistral._genai_otel_instrumented = True
                logger.info("MistralAI instrumentation enabled (v1.0+ SDK)")

        except ImportError:
            # Debug, not warning, to match every other provider instrumentor. An
            # absent provider SDK is the normal case - nobody installs all of them.
            logger.debug("MistralAI library not installed, instrumentation will be skipped")
        except Exception as e:
            logger.error(f"Failed to instrument mistralai: {e}", exc_info=True)
            if config.fail_on_error:
                raise

    def _wrap_mistral_methods(self, Mistral, wrapt):
        """Wrap Mistral client methods at the class level."""
        # Import the internal classes that handle chat and embeddings
        try:
            from mistralai.chat import Chat
            from mistralai.embeddings import Embeddings

            # Wrap Chat.complete method
            if hasattr(Chat, "complete"):
                wrapt.wrap_function_wrapper(
                    "mistralai.chat", "Chat.complete", self._wrap_chat_complete
                )
                logger.debug("Wrapped Mistral Chat.complete")

            # Wrap Chat.stream method
            if hasattr(Chat, "stream"):
                wrapt.wrap_function_wrapper("mistralai.chat", "Chat.stream", self._wrap_chat_stream)
                logger.debug("Wrapped Mistral Chat.stream")

            # Wrap Embeddings.create method
            if hasattr(Embeddings, "create"):
                wrapt.wrap_function_wrapper(
                    "mistralai.embeddings", "Embeddings.create", self._wrap_embeddings_create
                )
                logger.debug("Wrapped Mistral Embeddings.create")

        except (ImportError, AttributeError) as e:
            logger.warning(f"Could not access Mistral internal classes: {e}")

    def _wrap_chat_complete(self, wrapped, instance, args, kwargs):
        """Wrapper for chat.complete() method."""
        model = kwargs.get("model", "mistral-small-latest")
        span_name = f"mistralai.chat.complete {model}"

        with self.tracer.start_span(span_name) as span:
            # Set attributes
            attributes = self._extract_chat_attributes(instance, args, kwargs)
            for key, value in attributes.items():
                span.set_attribute(key, value)

            # Record request metric
            if self.request_counter:
                self.request_counter.add(1, {"model": model, "provider": "mistralai"})

            # Execute the call
            start_time = time.time()
            try:
                # Block policies apply here as they do through the shared span
                # wrapper. This path builds its own span and ran none, so a
                # request the policy should have stopped was sent anyway.
                self._apply_block_policies(span, kwargs)

                response = wrapped(*args, **kwargs)

                # Record metrics from response
                self._record_result_metrics(span, response, start_time, kwargs)

                # Detectors, before the span ends.
                self._apply_detectors(span, args, kwargs, response)

                return response

            except Exception as e:
                if self.error_counter:
                    self.error_counter.add(
                        1, {"operation": span_name, "error.type": type(e).__name__}
                    )
                span.record_exception(e)
                raise

    def _wrap_chat_stream(self, wrapped, instance, args, kwargs):
        """Wrapper for chat.stream() method - handles streaming responses."""
        model = kwargs.get("model", "mistral-small-latest")
        span_name = f"mistralai.chat.stream {model}"

        # Start the span
        span = self.tracer.start_span(span_name)

        # Set attributes
        attributes = self._extract_chat_attributes(instance, args, kwargs)
        for key, value in attributes.items():
            span.set_attribute(key, value)

        # Record request metric
        if self.request_counter:
            self.request_counter.add(1, {"model": model, "provider": "mistralai"})

        start_time = time.time()

        # Execute and get the stream
        try:
            # A streamed request is checked before it is sent, like any other.
            self._apply_block_policies(span, kwargs)

            stream = wrapped(*args, **kwargs)
            self._record_stream_prompts(span, kwargs)

            # Wrap the stream with our tracking wrapper
            return self._StreamWrapper(stream, span, self, model, start_time, span_name)

        except Exception as e:
            if self.error_counter:
                self.error_counter.add(1, {"operation": span_name, "error.type": type(e).__name__})
            span.set_status(Status(StatusCode.ERROR, str(e)))
            span.record_exception(e)
            span.end()
            raise

    def _wrap_embeddings_create(self, wrapped, instance, args, kwargs):
        """Wrapper for embeddings.create() method."""
        model = kwargs.get("model", "mistral-embed")
        span_name = f"mistralai.embeddings.create {model}"

        with self.tracer.start_span(span_name) as span:
            # Set attributes
            attributes = self._extract_embeddings_attributes(instance, args, kwargs)
            for key, value in attributes.items():
                span.set_attribute(key, value)

            # Record request metric
            if self.request_counter:
                self.request_counter.add(1, {"model": model, "provider": "mistralai"})

            # Execute the call
            start_time = time.time()
            try:
                response = wrapped(*args, **kwargs)

                # Record metrics from response
                self._record_result_metrics(span, response, start_time, kwargs)

                return response

            except Exception as e:
                if self.error_counter:
                    self.error_counter.add(
                        1, {"operation": span_name, "error.type": type(e).__name__}
                    )
                span.record_exception(e)
                raise

    class _StreamWrapper:
        """Wrapper for streaming responses that collects metrics."""

        def __init__(self, stream, span, instrumentor, model, start_time, span_name):
            self._stream = stream
            self._span = span
            self._instrumentor = instrumentor
            self._model = model
            self._start_time = start_time
            self._span_name = span_name
            self._usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            self._first_chunk = True
            self._ttft = None
            self._answer = instrumentor._streamed_answer()

        def __iter__(self):
            return self

        def __next__(self):
            try:
                chunk = next(self._stream)

                # Record time to first token
                if self._first_chunk:
                    self._ttft = time.time() - self._start_time
                    self._first_chunk = False

                # Process chunk to extract usage and content
                self._process_chunk(chunk)

                return chunk

            except StopIteration:
                # Stream completed - record final metrics
                try:
                    # Set TTFT if we got any chunks
                    if self._ttft is not None:
                        self._instrumentor._record_time_to_first_token(
                            self._span, self._ttft, self._model
                        )
                    self._instrumentor._record_time_per_output_token(
                        self._span,
                        self._ttft,
                        time.time() - self._start_time,
                        self._usage["completion_tokens"],
                        self._model,
                    )

                    # Record usage metrics if available
                    if self._usage["total_tokens"] > 0:
                        # Create a mock response object with usage for _record_result_metrics
                        class MockUsage:
                            def __init__(self, usage_dict):
                                self.prompt_tokens = usage_dict["prompt_tokens"]
                                self.completion_tokens = usage_dict["completion_tokens"]
                                self.total_tokens = usage_dict["total_tokens"]

                        class MockResponse:
                            def __init__(self, usage_dict):
                                self.usage = MockUsage(usage_dict)

                        mock_response = MockResponse(self._usage)
                        self._instrumentor._record_result_metrics(
                            self._span, mock_response, self._start_time, {"model": self._model}
                        )

                finally:
                    self._record_answer()
                    self._span.end()

                raise

        def _record_answer(self):
            """Record the collected answer, once, before the span ends."""
            answer, self._answer = self._answer, None
            if answer is None or not self._span.is_recording():
                return
            try:
                record_answers(self._span, answer.answers(), self._instrumentor.config)
            except Exception as e:
                logger.debug(f"Failed to record the streamed Mistral answer: {e}")

        def _process_chunk(self, chunk):
            """Process a streaming chunk to extract usage."""
            try:
                # Mistral streaming chunks have: data.choices[0].delta.content.
                # The text is collected only with content capture on, and only up
                # to a limit (see StreamedAnswer).
                if self._answer is not None:
                    self._answer.add(chunk)
                if hasattr(chunk, "data"):
                    data = chunk.data
                    # Extract usage if available on final chunk
                    if hasattr(data, "usage") and data.usage:
                        usage = data.usage
                        if hasattr(usage, "prompt_tokens"):
                            self._usage["prompt_tokens"] = usage.prompt_tokens
                        if hasattr(usage, "completion_tokens"):
                            self._usage["completion_tokens"] = usage.completion_tokens
                        if hasattr(usage, "total_tokens"):
                            self._usage["total_tokens"] = usage.total_tokens

            except Exception as e:
                logger.debug(f"Error processing Mistral stream chunk: {e}")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type is not None:
                self._span.record_exception(exc_val)
            self._record_answer()
            self._span.end()
            return False

    def _extract_chat_attributes(self, instance: Any, args: Any, kwargs: Any) -> Dict[str, Any]:
        """Extract attributes from chat.complete() or chat.stream() call."""
        model = kwargs.get("model", "unknown")
        attributes = {
            "gen_ai.system": "mistralai",
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": model,
            "gen_ai.request.type": "chat",
        }

        # Add optional parameters
        if "temperature" in kwargs and kwargs["temperature"] is not None:
            attributes["gen_ai.request.temperature"] = kwargs["temperature"]
        if "top_p" in kwargs and kwargs["top_p"] is not None:
            attributes["gen_ai.request.top_p"] = kwargs["top_p"]
        if "max_tokens" in kwargs and kwargs["max_tokens"] is not None:
            attributes["gen_ai.request.max_tokens"] = kwargs["max_tokens"]

        # Capture request content for evaluation support
        messages = kwargs.get("messages", [])
        if messages:
            try:
                fm = self._build_first_message(messages)
                if fm:
                    attributes["gen_ai.request.first_message"] = fm
            except (IndexError, AttributeError) as e:
                logger.debug(f"Failed to extract request content: {e}")

        return attributes

    def _extract_embeddings_attributes(
        self, instance: Any, args: Any, kwargs: Any
    ) -> Dict[str, Any]:
        """Extract attributes from embeddings.create() call."""
        model = kwargs.get("model", "mistral-embed")
        attributes = {
            "gen_ai.system": "mistralai",
            "gen_ai.operation.name": "embeddings",
            "gen_ai.request.model": model,
            "gen_ai.request.type": "embedding",
        }
        return attributes

    def _extract_usage(self, result) -> Optional[Dict[str, int]]:
        """Extract usage information from Mistral AI response"""
        try:
            if hasattr(result, "usage"):
                usage = result.usage
                return {
                    "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(usage, "completion_tokens", 0),
                    "total_tokens": getattr(usage, "total_tokens", 0),
                }
        except Exception as e:
            logger.debug(f"Could not extract usage from MistralAI response: {e}")

        return None

    def _extract_response_attributes(self, result) -> Dict[str, Any]:
        """Extract response attributes from Mistral AI response for evaluation support.

        Args:
            result: The API response object.

        Returns:
            Dict[str, Any]: Dictionary of response attributes.
        """
        attrs = {}

        # Extract response content for evaluation support
        try:
            # Mistral responses use OpenAI-compatible format: choices[0].message.content
            if hasattr(result, "choices") and result.choices:
                first_choice = result.choices[0]
                if hasattr(first_choice, "message") and hasattr(first_choice.message, "content"):
                    response_content = first_choice.message.content
                    if response_content:
                        attrs["gen_ai.response"] = _cap_content(
                            getattr(self, "config", None), response_content
                        )
        except (IndexError, AttributeError) as e:
            logger.debug(f"Failed to extract response content: {e}")

        return attrs
