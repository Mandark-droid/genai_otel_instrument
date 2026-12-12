"""OpenTelemetry instrumentor for Baseten.

Baseten serves models in two ways, both OpenAI-compatible and both called with the
``openai`` client. Both are traced as ``gen_ai.system = "baseten"``:

* **Model APIs** (``https://inference.baseten.co/v1``): hosted open models
  (``zai-org/GLM-5.3``, ``deepseek-ai/DeepSeek-V4.1-Flash-1017``,
  ``openai/gpt-oss-120b``, ...), billed by the token. A Frontier Gateway without a
  custom domain uses the same host.
* **Dedicated deployments** (``https://model-<id>.api.baseten.co/.../sync/v1``): a
  model you deployed, billed for the time it runs.

An ``openai`` client pointed at either host is claimed, so the generic OpenAI
instrumentor leaves it alone (one span per call, not two, and no longer
``gen_ai.system = "openai"``). Everything the OpenAI instrumentor does for such a
client is inherited: chat completions, embeddings, streaming with
``stream_options.include_usage``, tool calls, reasoning and cached-token counts.

Cost. A Model API call is priced at Baseten's own published rate (pricing-table
rows ``baseten/<model id>``), which is often not the model maker's rate. Cached
prompt tokens, which Baseten counts inside ``prompt_tokens``, are billed at the
cached rate and only the rest at the input rate. A model with no Baseten row falls
back to the shared table; one the table does not have at all is left unpriced,
never guessed. A dedicated deployment is not billed by the token, so its span
carries the token counts, no cost, and
``gen_ai.usage.cost.pricing_source = "unpriced"``: a table price for the same model
name would report a spend nobody is charged.

Not traced: calls made with plain ``httpx``, ``requests`` or ``urllib`` (no
instrumentor can see them; use the ``openai`` client), a deployment's ``/predict``
route (arbitrary JSON, not a chat shape), a Frontier Gateway on a custom domain
(the host is not Baseten's, so the client stays with the OpenAI instrumentor), and
Baseten's Anthropic-compatible Messages route called with the ``anthropic`` client
(traced by the Anthropic instrumentor as ``anthropic``).

See ``docs/specs/baseten-support.md``.
"""

import logging
from typing import Any

from ..config import OTelConfig
from ..cost_calculator import ProviderPricing
from .base import BaseInstrumentor, find_base_url_claim, register_base_url_claim
from .openai_instrumentor import OpenAIInstrumentor

logger = logging.getLogger(__name__)

#: The Model APIs host (and a Frontier Gateway's, without a custom domain).
MODEL_APIS_HOST = "inference.baseten.co"
#: Every dedicated deployment is a subdomain of this (``model-<id>.api.baseten.co``).
DEDICATED_HOST_SUFFIX = ".api.baseten.co"
#: URL fragments whose clients this instrumentor owns.
BASETEN_HOSTS = (MODEL_APIS_HOST, DEDICATED_HOST_SUFFIX)
_CLAIM_NAME = "baseten"


def is_dedicated_host(host: Any) -> bool:
    """Whether ``host`` is a dedicated deployment (billed for run time, not tokens)."""
    return isinstance(host, str) and host.lower().endswith(DEDICATED_HOST_SUFFIX)


class BasetenInstrumentor(OpenAIInstrumentor):
    """Instrumentor for Baseten's Model APIs and dedicated deployments."""

    GEN_AI_SYSTEM = "baseten"
    SPAN_PREFIX = "baseten"
    MEDIA_PROVIDER = "baseten"
    # Baseten does not serve the Decisions protocol. Speech models run as custom
    # deployments behind /predict, not the OpenAI audio routes, so audio stays
    # unwrapped.
    WRAP_DECISIONS = False
    WRAP_AUDIO = False

    @property
    def cost_calculator(self) -> ProviderPricing:
        """The shared calculator, preferring Baseten's own price rows.

        Built on each use because the calculator underneath is resolved from the
        current configuration (custom pricing) every time.
        """
        return ProviderPricing(
            BaseInstrumentor.cost_calculator.fget(self), _CLAIM_NAME, cached_in_prompt=True
        )

    @cost_calculator.setter
    def cost_calculator(self, value) -> None:
        BaseInstrumentor.cost_calculator.fset(self, value)

    def instrument(self, config: OTelConfig):
        """Claim Baseten hosts on ``openai`` clients."""
        self.config = config
        if not self._openai_available:
            logger.debug("Skipping Baseten instrumentation - openai library not available")
            return
        try:
            import openai
            import wrapt

            for host in BASETEN_HOSTS:
                register_base_url_claim(host, _CLAIM_NAME, covers_async=True)

            self._wrap_inits(
                wrapt,
                openai,
                (("OpenAI", self._wrap_client), ("AsyncOpenAI", self._wrap_async_client)),
                "_genai_otel_baseten_instrumented",
                self.is_baseten_client,
            )
            self._instrumented = True
            logger.info("Baseten instrumentation enabled")
        except Exception as e:
            logger.error("Failed to instrument Baseten: %s", e, exc_info=True)
            if config.fail_on_error:
                raise

    @staticmethod
    def is_baseten_client(client: Any) -> bool:
        """Whether an ``openai`` client points at a Baseten host (the same rule as the claim)."""
        return find_base_url_claim(getattr(client, "base_url", None)) == _CLAIM_NAME

    def _token_cost_applies(self, span) -> bool:
        """A dedicated deployment is billed for the time it runs, not by the token."""
        attributes = getattr(span, "attributes", None) or {}
        return not is_dedicated_host(attributes.get("server.address"))
