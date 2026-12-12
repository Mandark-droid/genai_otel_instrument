"""Configuration management for the GenAI OpenTelemetry instrumentation library.

This module defines the `OTelConfig` dataclass, which encapsulates all configurable
parameters for the OpenTelemetry setup, including service name, exporter endpoint,
enablement flags for various features (GPU metrics, cost tracking, MCP instrumentation),
and error handling behavior. Configuration values are primarily loaded from
environment variables, with sensible defaults provided.
"""

import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# Default list of instrumentors to enable if not specified by the user.
# This maintains the "instrument everything available" behavior.
# Note: "mcp" is excluded by default because it requires the 'mcp' library (>= 1.6.0)
# which is a specialized dependency for Model Context Protocol servers/clients.
# Users can enable it by setting GENAI_ENABLED_INSTRUMENTORS="...,mcp" if needed.
#
# Note: "hyperbolic" is excluded by default because it wraps requests.post globally,
# which conflicts with OTLP HTTP exporters (same issue as RequestsInstrumentor).
# Users can enable it when using OTLP gRPC exporters by setting:
# OTEL_EXPORTER_OTLP_PROTOCOL=grpc and GENAI_ENABLED_INSTRUMENTORS="...,hyperbolic"
#
# Note: "smolagents", "litellm", TypeSafe, and the new agent SDK adapters
# require Python >= 3.10 (the current OpenInference adapters support through 3.14).
# They are only added to the default list if Python version is compatible.
DEFAULT_INSTRUMENTORS = [
    "openai",
    "databricks",
    "openrouter",
    "meta",
    "baseten",
    "cometapi",
    "anthropic",
    "google.generativeai",
    "boto3",
    "azure.ai.inference",
    "azure.ai.openai",
    "cohere",
    "mistralai",
    "together",
    "groq",
    "llamacpp",
    "ollama",
    "vllm",
    "vertexai",
    "xai_sdk",
    "replicate",
    "anyscale",
    "sambanova",
    "sarvamai",
    "elevenlabs",
    "langchain",
    "langgraph",
    "llama_index",
    "transformers",
    "sentence_transformers",
    "liquid_audio",
    "autogen",
    "autogen_agentchat",
    "google_adk",
    "pydantic_ai",
    "openai_agents",
    "bedrock_agents",
    "crewai",
    # Does nothing unless a2a-sdk 1.0+ is installed.
    "a2a",
    # A2UI (Agent-to-UI) spans for the Python agent SDK. Does nothing unless a2ui-agent-sdk
    # 0.11+ is installed.
    "a2ui",
    # Voice agents. Each does nothing unless its framework is installed.
    "pipecat",
    "livekit_agents",
]

# Opt-in only. `litellm_latency` wraps litellm's own entry points to measure
# streaming latency for the providers litellm reaches over its own HTTP client
# rather than through a provider SDK. It is deliberately NOT enabled by default:
# it participates in token/cost accounting for every litellm call, so it earns
# default-on status only after a release of real-world use.
# Enable with GENAI_ENABLED_INSTRUMENTORS="...,litellm_latency".
# Strands is also opt-in because it is an optional Python 3.10+ agent runtime
# dependency and installs its own hooks.
OPT_IN_INSTRUMENTORS = ["litellm_latency", "strands", "antigravity"]

# Add OpenInference instrumentors only for Python >= 3.10
# IMPORTANT: Order matters! Load in this specific sequence:
# 1. smolagents - instruments the agent framework
# 2. litellm - instruments the LLM calls made by agents
if sys.version_info >= (3, 10):
    DEFAULT_INSTRUMENTORS.extend(
        [
            "smolagents",
            "litellm",
            "typesafe",
            "claude_agent_sdk",
            "agno",
            "microsoft_agent_framework",
            "strands_agents",
        ]
    )


# Cross-library env var controlling whether prompt/response content is recorded.
# Defined by opentelemetry-util-genai and used by the reference scenarios in
# open-telemetry/semantic-conventions-genai; its formal definition in the
# conventions is still open (semantic-conventions-genai#497).
OTEL_GENAI_CAPTURE_MESSAGE_CONTENT = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"

# Values accepted by that variable, matching util-genai's ContentCapturingMode.
# Anything that reaches a span at all counts as "on" for us: this library has a
# single boolean capture switch rather than separate span and event sinks, so
# EVENT_ONLY deliberately maps to False -- claiming capture and then writing the
# content somewhere the operator did not ask for is worse than not capturing.
_CONTENT_CAPTURE_MODES = {
    "NO_CONTENT": False,
    "SPAN_ONLY": True,
    "EVENT_ONLY": False,
    "SPAN_AND_EVENT": True,
}


def _content_capture_from_env() -> bool:
    """Resolve content capture from the standard env var, then our own.

    `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` takes precedence when
    set to a recognised mode. An unrecognised value is a configuration mistake
    on a privacy-relevant switch, so it warns and falls back to the safe answer
    (no capture) rather than silently reading through to our own variable and
    capturing content the operator may have been trying to turn off.
    """
    standard = os.getenv(OTEL_GENAI_CAPTURE_MESSAGE_CONTENT, "").strip()
    if standard:
        mode = _CONTENT_CAPTURE_MODES.get(standard.upper())
        if mode is not None:
            return mode
        logger.warning(
            "%s is not a valid option for `%s`. Must be one of %s. Defaulting to no capture.",
            standard,
            OTEL_GENAI_CAPTURE_MESSAGE_CONTENT,
            ", ".join(_CONTENT_CAPTURE_MODES),
        )
        return False
    return os.getenv("GENAI_ENABLE_CONTENT_CAPTURE", "false").strip().lower() == "true"


# Where the evaluation detectors run after a call that is not blocked.
#   "background": on a worker thread; the caller gets its response at once and
#                 the span is ended by the worker when the detectors are done.
#   "inline":     on the caller's thread, before the call returns.
EVALUATION_MODE_BACKGROUND = "background"
EVALUATION_MODE_INLINE = "inline"
EVALUATION_MODES = (EVALUATION_MODE_BACKGROUND, EVALUATION_MODE_INLINE)

DEFAULT_EVALUATION_QUEUE_SIZE = 1000
DEFAULT_EVALUATION_MAX_CHARS = 1500
# The local toxicity model is the slowest detector by far, so it reads less.
DEFAULT_TOXICITY_MAX_CHARS = 500
# Deployment profiles under which nothing is left unread by default.
HARDENED_PROFILES = ("strict", "bfsi", "bank")
DEFAULT_EVALUATION_SHUTDOWN_TIMEOUT = 5.0
# Longest shutdown wait accepted. Longer than any wait worth configuring, and
# well inside what a thread can be asked to wait for on every platform.
MAX_EVALUATION_SHUTDOWN_TIMEOUT = 3600.0
DEFAULT_EVALUATION_CACHE_SIZE = 256


def _evaluation_mode(value: Any) -> str:
    """Normalise an evaluation mode; an unknown one warns and becomes the default."""
    mode = str(value if value is not None else "").strip().lower()
    if mode in EVALUATION_MODES:
        return mode
    if mode:
        logger.warning(
            "%s is not a valid option for `GENAI_EVALUATION_MODE`. Must be one of %s. "
            "Defaulting to %s.",
            mode,
            ", ".join(EVALUATION_MODES),
            EVALUATION_MODE_BACKGROUND,
        )
    return EVALUATION_MODE_BACKGROUND


def _number_from_env(name: str, default: Any, cast: Callable[[str], Any] = int) -> Any:
    """Read a numeric setting; a value that is not a number warns and becomes the default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return cast(raw.strip())
    except ValueError:
        logger.warning("Invalid value '%s' in %s. Using default of %s.", raw, name, default)
        return default


def _characters_from_env(name: str) -> Optional[int]:
    """A limit on analysed text from the environment. None when none is set there.

    "Not set" is kept apart from the default on purpose. Under a hardened
    profile the default is different, and a limit the operator did set has to
    win over it, also when it happens to equal the ordinary default. A value
    that is not a number warns and counts as not set.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError:
        logger.warning("Invalid value '%s' in %s. Using the default.", raw, name)
        return None


def _characters(value: Any, default: int) -> int:
    """A limit on analysed text: ``default`` when not set, never negative."""
    if value is None:
        return default
    return max(0, int(value))


def _evaluation_shutdown_timeout(value: Any) -> float:
    """Seconds to wait for detectors at shutdown, made safe to wait for.

    Infinity, not-a-number and a negative number are not waits: a thread asked
    to wait that long raises instead, and the spans it was waiting for are never
    ended. They warn and become the default. A wait longer than the cap warns
    and becomes the cap.
    """
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        seconds = float("nan")
    # Written so that not-a-number, which compares False with everything, fails it.
    if not 0.0 <= seconds < float("inf"):
        logger.warning(
            "Invalid value '%s' in GENAI_EVALUATION_SHUTDOWN_TIMEOUT: it must be a number "
            "of seconds, zero or more. Using default of %s.",
            value,
            DEFAULT_EVALUATION_SHUTDOWN_TIMEOUT,
        )
        return DEFAULT_EVALUATION_SHUTDOWN_TIMEOUT
    if seconds > MAX_EVALUATION_SHUTDOWN_TIMEOUT:
        logger.warning(
            "GENAI_EVALUATION_SHUTDOWN_TIMEOUT of %s seconds is more than the %s allowed. "
            "Using %s.",
            value,
            MAX_EVALUATION_SHUTDOWN_TIMEOUT,
            MAX_EVALUATION_SHUTDOWN_TIMEOUT,
        )
        return MAX_EVALUATION_SHUTDOWN_TIMEOUT
    return seconds


def _evaluation_cache_size(value: Any) -> int:
    """Results each detector remembers. Not a count: the default. Negative: none."""
    if isinstance(value, bool):
        return DEFAULT_EVALUATION_CACHE_SIZE
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        logger.warning(
            "Invalid value '%s' in GENAI_EVALUATION_CACHE_SIZE. Using default of %s.",
            value,
            DEFAULT_EVALUATION_CACHE_SIZE,
        )
        return DEFAULT_EVALUATION_CACHE_SIZE


def _positive_count(value: Any) -> Optional[int]:
    """A count of one or more, or None for anything else (unset, zero, not a whole number)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            return None
    if not isinstance(value, int) or value <= 0:
        return None
    return value


def _parse_session_baggage_keys(raw: Optional[str]) -> Tuple[str, ...]:
    from .sessions import parse_baggage_keys

    return parse_baggage_keys(raw)


def _get_enabled_instrumentors() -> List[str]:
    """
    Gets the list of enabled instrumentors from the environment variable.
    Defaults to all supported instrumentors if the variable is not set.
    """
    enabled_str = os.getenv("GENAI_ENABLED_INSTRUMENTORS")
    if enabled_str:
        return [s.strip() for s in enabled_str.split(",")]
    return DEFAULT_INSTRUMENTORS


def _get_exporter_timeout() -> int:
    """
    Gets the OTLP exporter timeout from environment variable.
    Returns default of 60 seconds if not set or invalid.
    """
    timeout_str = os.getenv("OTEL_EXPORTER_OTLP_TIMEOUT", "60")
    try:
        return int(timeout_str)
    except ValueError:
        logger.warning(
            "Invalid timeout value '%s' in OTEL_EXPORTER_OTLP_TIMEOUT. Using default of 60 seconds.",
            timeout_str,
        )
        return 60


@dataclass
class OTelConfig:
    """Configuration for OpenTelemetry instrumentation.

    Loads settings from environment variables with sensible defaults.
    """

    service_name: str = field(default_factory=lambda: os.getenv("OTEL_SERVICE_NAME", "genai-app"))
    endpoint: str = field(
        default_factory=lambda: os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    )
    enabled_instrumentors: List[str] = field(default_factory=_get_enabled_instrumentors)
    enable_gpu_metrics: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_GPU_METRICS", "true").lower() == "true"
    )
    enable_cost_tracking: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_COST_TRACKING", "true").lower() == "true"
    )
    # Whether A2A (Agent2Agent) calls carry W3C trace context between agents: injected
    # by the client through the SDK's interceptor hook, read back by the server when no
    # transport instrumentation did. On by default, so one trace crosses both agents.
    a2a_propagate: bool = field(
        default_factory=lambda: os.getenv("GENAI_A2A_PROPAGATE", "true").lower() != "false"
    )
    # Whether A2UI (Agent-to-UI) attributes and spans are recorded: the a2ui.* attributes
    # on A2A spans that carry A2UI parts, and the a2ui instrumentor's spans. Turning it off
    # leaves A2A untouched. On by default, and a no-op without A2UI traffic.
    a2ui_enabled: bool = field(
        default_factory=lambda: os.getenv("GENAI_A2UI_ENABLED", "true").lower() != "false"
    )
    enable_mcp_instrumentation: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_MCP_INSTRUMENTATION", "true").lower()
        == "true"
    )
    enable_http_instrumentation: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_HTTP_INSTRUMENTATION", "false").lower()
        == "true"
    )
    # SeaweedFS: Filer (httpx / aiohttp) tracing and S3-gateway labelling. Only hosts
    # declared here (plus the media-store endpoint when media_store == "seaweed") match.
    enable_seaweedfs_instrumentation: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_SEAWEEDFS_INSTRUMENTATION", "true").lower()
        == "true"
    )
    seaweedfs_endpoints: Optional[str] = field(
        default_factory=lambda: os.getenv("GENAI_OTEL_SEAWEEDFS_ENDPOINTS")
    )  # comma-separated host[:port] or URLs; "*.suffix" hosts allowed
    seaweedfs_path_prefix_segments: int = field(
        default_factory=lambda: int(os.getenv("GENAI_OTEL_SEAWEEDFS_PATH_PREFIX_SEGMENTS", "2"))
    )
    # Mirrors gen_ai.agent.name into the OpenInference agent.name / graph.node.*
    # attributes that Arize AX and Phoenix build their agent graph from.
    enable_agent_graph_attributes: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_AGENT_GRAPH_ATTRIBUTES", "true").lower()
        == "true"
    )
    # Copies session.id / user.id from a genai_otel.session() block, or from the
    # parent span, onto every span that lacks them.
    enable_session_propagation: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_SESSION_PROPAGATION", "true").lower()
        == "true"
    )
    # Which of session.id / user.id this service sends to the services it calls,
    # as W3C baggage. Baggage reaches every outbound call, third-party APIs
    # included, so nothing is sent unless named here.
    session_baggage_keys: List[str] = field(
        default_factory=lambda: list(
            _parse_session_baggage_keys(os.getenv("GENAI_SESSION_BAGGAGE_KEYS"))
        )
    )
    # Which of them this service accepts from inbound baggage. Inbound baggage is
    # whatever the caller sent, so name ids here only where callers are trusted.
    session_baggage_accept: List[str] = field(
        default_factory=lambda: list(
            _parse_session_baggage_keys(os.getenv("GENAI_SESSION_BAGGAGE_ACCEPT"))
        )
    )
    # Add fail_on_error configuration
    fail_on_error: bool = field(
        default_factory=lambda: os.getenv("GENAI_FAIL_ON_ERROR", "false").lower() == "true"
    )
    headers: Optional[Dict[str, str]] = None

    enable_co2_tracking: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_CO2_TRACKING", "false").lower() == "true"
    )
    exporter_timeout: int = field(default_factory=_get_exporter_timeout)
    carbon_intensity: float = field(
        default_factory=lambda: float(os.getenv("GENAI_CARBON_INTENSITY", "475.0"))
    )  # gCO2e/kWh

    power_cost_per_kwh: float = field(
        default_factory=lambda: float(os.getenv("GENAI_POWER_COST_PER_KWH", "0.12"))
    )  # USD per kWh - electricity cost for power consumption tracking

    gpu_collection_interval: int = field(
        default_factory=lambda: int(os.getenv("GENAI_GPU_COLLECTION_INTERVAL", "5"))
    )  # seconds - how often to collect GPU metrics and CO2 emissions

    # Codecarbon integration settings for more accurate CO2 tracking
    # When enable_co2_tracking is True, codecarbon provides automatic region-based
    # carbon intensity lookup instead of using the manual carbon_intensity value
    co2_country_iso_code: Optional[str] = field(
        default_factory=lambda: os.getenv("GENAI_CO2_COUNTRY_ISO_CODE")
    )  # 3-letter ISO code (e.g., "USA", "GBR", "DEU", "FRA")

    co2_region: Optional[str] = field(
        default_factory=lambda: os.getenv("GENAI_CO2_REGION")
    )  # Region/state within country (e.g., "california", "texas")

    co2_cloud_provider: Optional[str] = field(
        default_factory=lambda: os.getenv("GENAI_CO2_CLOUD_PROVIDER")
    )  # Cloud provider name (e.g., "aws", "gcp", "azure")

    co2_cloud_region: Optional[str] = field(
        default_factory=lambda: os.getenv("GENAI_CO2_CLOUD_REGION")
    )  # Cloud region (e.g., "us-east-1", "europe-west1")

    co2_offline_mode: bool = field(
        default_factory=lambda: os.getenv("GENAI_CO2_OFFLINE_MODE", "true").lower() == "true"
    )  # Run codecarbon in offline mode (no API calls) - defaults to True for privacy

    co2_tracking_mode: str = field(
        default_factory=lambda: os.getenv("GENAI_CO2_TRACKING_MODE", "machine")
    )  # "machine" (all processes) or "process" (current process only)

    co2_use_manual: bool = field(
        default_factory=lambda: os.getenv("GENAI_CO2_USE_MANUAL", "false").lower() == "true"
    )  # Force manual CO2 calculation using carbon_intensity even when codecarbon is installed

    codecarbon_log_level: str = field(
        default_factory=lambda: os.getenv("GENAI_CODECARBON_LOG_LEVEL", "error")
    )  # Codecarbon log level: debug, info, warning, error (default: error to suppress warnings)

    # Sampling rate for traces (0.0 to 1.0). 1.0 = trace everything (default).
    # Use lower values in high-traffic production to reduce telemetry volume.
    sampling_rate: float = field(
        default_factory=lambda: float(os.getenv("GENAI_SAMPLING_RATE", "1.0"))
    )

    # Metric verbosity (hot-path fan-out control).
    #
    # Full per-request detail is ALWAYS written to span attributes (token
    # breakdowns, granular costs, finish reasons) so trace-based audit and
    # explainability are never affected by these flags. What these flags gate is
    # only the additional *aggregated metric* instruments recorded per call, which
    # dominate per-call overhead and lock contention at high throughput.
    #
    # ``metrics_profile`` is a convenience that expands to the individual flags:
    #   - "standard" (default): request count, latency, token counter, total cost.
    #   - "full": also record token-distribution histograms, granular cost
    #     counters, and finish/success/failure counters.
    #   - "minimal": same as standard (reserved for future trimming).
    # Individual flags override the profile when set explicitly via env.
    metrics_profile: str = field(
        default_factory=lambda: os.getenv("GENAI_METRICS_PROFILE", "standard").lower()
    )
    record_token_histograms: bool = field(
        default_factory=lambda: os.getenv("GENAI_RECORD_TOKEN_HISTOGRAMS", "").lower() == "true"
    )
    record_granular_cost_metrics: bool = field(
        default_factory=lambda: os.getenv("GENAI_RECORD_GRANULAR_COST_METRICS", "").lower()
        == "true"
    )
    record_finish_metrics: bool = field(
        default_factory=lambda: os.getenv("GENAI_RECORD_FINISH_METRICS", "").lower() == "true"
    )
    # Per-request concurrency gauge (server.requests.running). Cheap but adds a
    # lock acquisition per call; keep on by default, disable for max throughput.
    enable_concurrency_metrics: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_CONCURRENCY_METRICS", "true").lower()
        == "true"
    )

    # Deployment hardening profile. "strict" / "bfsi" / "bank" expand (in
    # __post_init__) to a locked-down posture suitable for regulated on-prem
    # deployments: audit content capture stays ON, but ALL third-party network
    # egress of content/telemetry is blocked and runtime model downloads are
    # disabled (air-gapped). Empty string means no profile (backward compatible).
    profile: str = field(default_factory=lambda: os.getenv("GENAI_PROFILE", "").lower())
    # When False, components MUST NOT send content/telemetry to any third-party
    # (non-OTLP-backend) endpoint - e.g. the Perspective API. Checked by detectors.
    allow_external_egress: bool = field(
        default_factory=lambda: os.getenv("GENAI_ALLOW_EXTERNAL_EGRESS", "true").lower() == "true"
    )
    # When True, components MUST NOT fetch models/assets from the network at
    # runtime (Detoxify weights, spaCy models, etc.). For air-gapped sites.
    air_gapped: bool = field(
        default_factory=lambda: os.getenv("GENAI_AIR_GAPPED", "false").lower() == "true"
    )

    # OpenTelemetry semantic convention stability opt-in.
    # A COMMA-SEPARATED list shared by every instrumentation area, so parse it
    # with genai_otel.semconv.genai_semconv_modes() rather than substring checks
    # ("dup" in "http/dup" is True and has nothing to do with GenAI).
    #   "gen_ai/dup" -> current + superseded names   (the default)
    #   "gen_ai"     -> current names only
    # Defaults to dual emission so an upgrade cannot silently drop an attribute a
    # consumer is reading. Flips to current-only at 2.0, where breaking belongs.
    semconv_stability_opt_in: str = field(
        default_factory=lambda: os.getenv("OTEL_SEMCONV_STABILITY_OPT_IN", "gen_ai/dup")
    )

    # Flush pending telemetry on SIGTERM.
    #
    # The SDK registers an atexit hook, which covers a clean exit and an uncaught
    # exception. It does NOT cover termination by signal, so `docker stop` and
    # Kubernetes pod eviction - both SIGTERM - drop whatever is still queued in
    # the batch processor. Nothing raises; the telemetry is simply short.
    #
    # Off by default because installing a signal handler in a library takes over
    # a slot the host application may want. When enabled, any previously
    # installed handler is chained rather than replaced.
    flush_on_sigterm: bool = field(
        default_factory=lambda: os.getenv("GENAI_FLUSH_ON_SIGTERM", "false").lower() == "true"
    )

    # Bound on the SIGTERM flush, in seconds. A collector that is itself down
    # must not turn a pod's grace period into a hang.
    sigterm_flush_timeout: float = field(
        default_factory=lambda: float(os.getenv("GENAI_SIGTERM_FLUSH_TIMEOUT", "5.0"))
    )

    # Enable content capture as span events
    # Controls whether request/response content is captured on spans.
    # Set to "true" to enable content capture for full visibility.
    #
    # `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` is the cross-library
    # spelling (see `_content_capture_from_env`) and wins when both are set, so
    # an application migrating from another GenAI instrumentation keeps working
    # without learning our name for the same switch.
    enable_content_capture: bool = field(default_factory=lambda: _content_capture_from_env())

    # Capture the raw embedding vector on embeddings spans.
    #
    # Off by default and deliberately separate from `enable_content_capture`:
    # a 3072-dimension float vector serialises to tens of kilobytes, so a
    # single embeddings span can dwarf every other span in a trace and blow
    # past collector payload limits. Turning on content capture should not
    # silently opt an application into that.
    #
    # This was previously read via `getattr(config, "capture_embedding_vectors",
    # False)` with no field declared anywhere, so it could only be set by
    # assigning the attribute in Python and had no environment variable at all,
    # despite being documented as a supported option.
    capture_embedding_vectors: bool = field(
        default_factory=lambda: os.getenv("GENAI_CAPTURE_EMBEDDING_VECTORS", "false")
        .strip()
        .lower()
        == "true"
    )

    # Maximum length for captured content (prompt text within the first_message attribute).
    # Only applies when enable_content_capture is true.
    # Default: 200 (current behavior). Set to 0 for no limit (full content).
    content_max_length: int = field(
        default_factory=lambda: int(os.getenv("GENAI_CONTENT_MAX_LENGTH", "200"))
    )

    # Custom pricing configuration for models not in llm_pricing.json
    # Format: JSON string with same structure as llm_pricing.json
    # Example: {"chat": {"custom-model": {"promptPrice": 0.001, "completionPrice": 0.002}}}
    custom_pricing_json: Optional[str] = field(
        default_factory=lambda: os.getenv("GENAI_CUSTOM_PRICING_JSON")
    )

    # Decision models (OpenAI Decisions, SystemOne / Jev, Granite Switch's decision
    # adapter). Their spans are OpenInference DECISION spans.
    #
    # `true` keeps `openinference.span.kind=LLM` on SystemOne calls, for consumers
    # that still need the kind they had before 1.38. Every decision attribute is
    # still emitted. Removed in 2.0.
    decision_legacy_llm_kind: bool = field(
        default_factory=lambda: os.getenv("GENAI_DECISION_LEGACY_LLM_KIND", "false").strip().lower()
        == "true"
    )
    # A POST to /v1/systemone, /decisions/v1/systemone or /v1/decisions made with
    # plain `requests` / `httpx` / `httpx2`, outside any SDK, becomes a DECISION span.
    decision_http_matcher: bool = field(
        default_factory=lambda: os.getenv("GENAI_DECISION_HTTP_MATCHER", "true").strip().lower()
        != "false"
    )
    # Names the provider behind a host the library cannot recognise (a self-hosted
    # vLLM server, a gateway). A recognised host always wins.
    decision_provider: Optional[str] = field(
        default_factory=lambda: (os.getenv("GENAI_DECISION_PROVIDER") or "").strip() or None
    )

    # Fast/slow routing (issue #49). Response headers recorded on model-call spans as
    # http.response.header.<name>: an allowlist, empty by default, because headers can
    # carry tokens and ids that do not belong on spans; credential headers are refused
    # whatever is listed. GENAI_ROUTER_RESPONSE_HEADERS is accepted as an alias.
    capture_response_headers: Any = field(
        default_factory=lambda: os.getenv("GENAI_CAPTURE_RESPONSE_HEADERS")
        or os.getenv("GENAI_ROUTER_RESPONSE_HEADERS")
        or ""
    )
    # Link the next model call after a decision to that decision, marked as inferred.
    link_decisions: bool = field(
        default_factory=lambda: os.getenv("GENAI_LINK_DECISIONS", "false").strip().lower()
        in ("1", "true", "yes")
    )

    # Evaluation and Safety Features (v0.2.0)
    # PII Detection
    enable_pii_detection: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_PII_DETECTION", "false").lower() == "true"
    )
    pii_mode: str = field(
        default_factory=lambda: os.getenv("GENAI_PII_MODE", "detect")
    )  # detect, redact, or block
    pii_threshold: float = field(
        default_factory=lambda: float(os.getenv("GENAI_PII_THRESHOLD", "0.5"))
    )
    pii_gdpr_mode: bool = field(
        default_factory=lambda: os.getenv("GENAI_PII_GDPR_MODE", "false").lower() == "true"
    )
    pii_hipaa_mode: bool = field(
        default_factory=lambda: os.getenv("GENAI_PII_HIPAA_MODE", "false").lower() == "true"
    )
    pii_pci_dss_mode: bool = field(
        default_factory=lambda: os.getenv("GENAI_PII_PCI_DSS_MODE", "false").lower() == "true"
    )
    # Custom PII recognizers: {entity_label: regex} or {entity_label: {"regex":..., "score":0.8}}
    pii_custom_patterns: Optional[dict] = field(default_factory=dict)

    # Toxicity Detection
    enable_toxicity_detection: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_TOXICITY_DETECTION", "false").lower()
        == "true"
    )
    toxicity_threshold: float = field(
        default_factory=lambda: float(os.getenv("GENAI_TOXICITY_THRESHOLD", "0.7"))
    )
    toxicity_use_perspective_api: bool = field(
        default_factory=lambda: os.getenv("GENAI_TOXICITY_USE_PERSPECTIVE_API", "false").lower()
        == "true"
    )
    toxicity_perspective_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("GENAI_TOXICITY_PERSPECTIVE_API_KEY")
    )
    toxicity_block_on_detection: bool = field(
        default_factory=lambda: os.getenv("GENAI_TOXICITY_BLOCK_ON_DETECTION", "false").lower()
        == "true"
    )

    # Bias Detection
    enable_bias_detection: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_BIAS_DETECTION", "false").lower() == "true"
    )
    bias_threshold: float = field(
        default_factory=lambda: float(os.getenv("GENAI_BIAS_THRESHOLD", "0.4"))
    )
    bias_block_on_detection: bool = field(
        default_factory=lambda: os.getenv("GENAI_BIAS_BLOCK_ON_DETECTION", "false").lower()
        == "true"
    )

    # Prompt Injection Detection
    enable_prompt_injection_detection: bool = field(
        default_factory=lambda: os.getenv(
            "GENAI_ENABLE_PROMPT_INJECTION_DETECTION", "false"
        ).lower()
        == "true"
    )
    prompt_injection_threshold: float = field(
        default_factory=lambda: float(os.getenv("GENAI_PROMPT_INJECTION_THRESHOLD", "0.5"))
    )
    prompt_injection_block_on_detection: bool = field(
        default_factory=lambda: os.getenv(
            "GENAI_PROMPT_INJECTION_BLOCK_ON_DETECTION", "false"
        ).lower()
        == "true"
    )

    # Restricted Topics
    enable_restricted_topics: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_RESTRICTED_TOPICS", "false").lower()
        == "true"
    )
    restricted_topics_threshold: float = field(
        default_factory=lambda: float(os.getenv("GENAI_RESTRICTED_TOPICS_THRESHOLD", "0.7"))
    )
    restricted_topics_block_on_detection: bool = field(
        default_factory=lambda: os.getenv(
            "GENAI_RESTRICTED_TOPICS_BLOCK_ON_DETECTION", "false"
        ).lower()
        == "true"
    )

    # Hallucination Detection
    enable_hallucination_detection: bool = field(
        default_factory=lambda: os.getenv("GENAI_ENABLE_HALLUCINATION_DETECTION", "false").lower()
        == "true"
    )
    hallucination_threshold: float = field(
        default_factory=lambda: float(os.getenv("GENAI_HALLUCINATION_THRESHOLD", "0.6"))
    )

    # Where the detectors run once a call has returned: "background" (a worker
    # thread ends the span when they are done) or "inline" (the caller waits).
    # A block policy is always checked inline, before the request is sent.
    evaluation_mode: str = field(
        default_factory=lambda: os.getenv("GENAI_EVALUATION_MODE", EVALUATION_MODE_BACKGROUND)
    )
    # Spans that may wait for the detectors at once. Past this a span is ended
    # without evaluation and marked evaluation.skipped="overloaded": tracing is
    # never held back because detectors are slow.
    evaluation_queue_size: int = field(
        default_factory=lambda: _number_from_env(
            "GENAI_EVALUATION_QUEUE_SIZE", DEFAULT_EVALUATION_QUEUE_SIZE
        )
    )
    # Characters of a prompt (its end) and of a response (its start) that the
    # detectors analyse. 0 = no limit. A span whose text was cut says so.
    # None = not set, here or in the environment: __post_init__ then fills in
    # the default, which under a hardened profile is no limit.
    evaluation_max_chars: Optional[int] = field(
        default_factory=lambda: _characters_from_env("GENAI_EVALUATION_MAX_CHARS")
    )
    # Characters at the end of a prompt that the toxicity detector analyses,
    # when that is fewer than the limit above. 0 = no limit of its own: the
    # limit above applies. None = not set, as above.
    toxicity_max_chars: Optional[int] = field(
        default_factory=lambda: _characters_from_env("GENAI_TOXICITY_MAX_CHARS")
    )
    # Seconds given to detectors still running when the process exits or
    # uninstrument() is called. What is left after that is exported without
    # evaluation, marked evaluation.skipped="shutdown".
    evaluation_shutdown_timeout: float = field(
        default_factory=lambda: _number_from_env(
            "GENAI_EVALUATION_SHUTDOWN_TIMEOUT", DEFAULT_EVALUATION_SHUTDOWN_TIMEOUT, float
        )
    )
    # Results each detector remembers, keyed by a digest of the analysed text,
    # so that text it has already analysed is not analysed again. 0 = none.
    evaluation_cache_size: int = field(
        default_factory=lambda: _number_from_env(
            "GENAI_EVALUATION_CACHE_SIZE", DEFAULT_EVALUATION_CACHE_SIZE
        )
    )
    # Run the local toxicity model with 8-bit weights. Faster, but scores move
    # and some verdicts change with them, so it is the operator's choice.
    toxicity_quantize: bool = field(
        default_factory=lambda: os.getenv("GENAI_TOXICITY_QUANTIZE", "false").strip().lower()
        == "true"
    )
    # Threads torch may use for the toxicity model. Unset by default: the count
    # is process-wide and belongs to the application.
    toxicity_torch_threads: Optional[int] = field(
        default_factory=lambda: _positive_count(os.getenv("GENAI_TOXICITY_TORCH_THREADS"))
    )

    # Multimodal Observability (v1.0.0)
    # Capture mode controls whether multimodal content (images, audio, documents)
    # is captured at all. Defaults to "off" for safety / BFSI compliance.
    # - "off": no multimodal attributes emitted
    # - "reference_only": modality + MIME + byte_size captured; bytes NOT stored
    # - "full": redact -> upload to configured store -> reference by URI
    media_capture_mode: str = field(
        default_factory=lambda: os.getenv("GENAI_OTEL_MEDIA_CAPTURE_MODE", "off")
    )
    media_store: str = field(
        default_factory=lambda: os.getenv("GENAI_OTEL_MEDIA_STORE", "none")
    )  # none | filesystem | s3 | minio | seaweed | http
    media_store_endpoint: Optional[str] = field(
        default_factory=lambda: os.getenv("GENAI_OTEL_MEDIA_STORE_ENDPOINT")
    )
    media_store_bucket: str = field(
        default_factory=lambda: os.getenv("GENAI_OTEL_MEDIA_STORE_BUCKET", "genai-otel-media")
    )
    media_store_prefix: str = field(
        default_factory=lambda: os.getenv(
            "GENAI_OTEL_MEDIA_STORE_PREFIX", "traces/{date}/{trace_id}/"
        )
    )
    media_store_access_key: Optional[str] = field(
        default_factory=lambda: os.getenv("GENAI_OTEL_MEDIA_STORE_ACCESS_KEY")
    )
    media_store_secret_key: Optional[str] = field(
        default_factory=lambda: os.getenv("GENAI_OTEL_MEDIA_STORE_SECRET_KEY")
    )
    media_store_trace_calls: bool = field(
        default_factory=lambda: os.getenv("GENAI_OTEL_MEDIA_STORE_TRACE_CALLS", "false").lower()
        == "true"
    )  # keep s3.* spans for the SDK's own media uploads (default: suppressed)
    media_store_connect_timeout: float = field(
        default_factory=lambda: float(os.getenv("GENAI_OTEL_MEDIA_STORE_CONNECT_TIMEOUT", "1.0"))
    )  # seconds; S3-compatible stores only
    media_store_read_timeout: float = field(
        default_factory=lambda: float(os.getenv("GENAI_OTEL_MEDIA_STORE_READ_TIMEOUT", "5.0"))
    )
    media_max_bytes: int = field(
        default_factory=lambda: int(os.getenv("GENAI_OTEL_MEDIA_MAX_BYTES", str(10 * 1024 * 1024)))
    )  # 10 MiB
    media_allowed_modalities: str = field(
        default_factory=lambda: os.getenv(
            "GENAI_OTEL_MEDIA_ALLOWED_MODALITIES", "image,audio,video,document"
        )
    )
    media_redactor: Optional[str] = field(
        default_factory=lambda: os.getenv("GENAI_OTEL_MEDIA_REDACTOR")
    )  # dotted path to callable

    # Session and user tracking (Phase 4.1)
    # Optional callable functions to extract session_id and user_id from requests
    # Signature: (instance, args, kwargs) -> Optional[str]
    # Example: lambda instance, args, kwargs: kwargs.get("metadata", {}).get("session_id")
    session_id_extractor: Optional[Callable[[Any, Tuple, Dict], Optional[str]]] = None
    user_id_extractor: Optional[Callable[[Any, Tuple, Dict], Optional[str]]] = None

    def __post_init__(self):
        """Expand the deployment hardening profile into concrete settings.

        The bank / BFSI profile keeps audit-grade content capture ON (RBI
        tracing/explainability mandate) while forcing OFF every path that would
        send content or telemetry to a third party or fetch assets at runtime.
        Individual settings explicitly provided via their own environment
        variables are respected; the profile only fills in what the operator did
        not pin.
        """
        # Evaluation settings arrive from the environment or as keyword
        # arguments; either way they are used on every call, so they are made
        # safe to read once, here.
        hardened = self.profile in HARDENED_PROFILES
        self.evaluation_mode = _evaluation_mode(self.evaluation_mode)
        self.evaluation_queue_size = max(1, int(self.evaluation_queue_size))
        # Under a hardened profile every detector reads everything unless the
        # operator set a limit. One that was set stays, whatever its value:
        # that is what "not set" is told apart from the default for.
        self.evaluation_max_chars = _characters(
            self.evaluation_max_chars, 0 if hardened else DEFAULT_EVALUATION_MAX_CHARS
        )
        self.toxicity_max_chars = _characters(
            self.toxicity_max_chars, 0 if hardened else DEFAULT_TOXICITY_MAX_CHARS
        )
        self.evaluation_shutdown_timeout = _evaluation_shutdown_timeout(
            self.evaluation_shutdown_timeout
        )
        self.evaluation_cache_size = _evaluation_cache_size(self.evaluation_cache_size)
        self.toxicity_quantize = bool(self.toxicity_quantize)
        self.toxicity_torch_threads = _positive_count(self.toxicity_torch_threads)

        if hardened:
            # Hard overrides: no third-party egress, no runtime downloads.
            self.allow_external_egress = False
            self.air_gapped = True
            self.co2_offline_mode = True
            self.toxicity_use_perspective_api = False
            # Soft default: enable content capture for audit unless the operator
            # explicitly pinned it, under either spelling.
            if (
                os.getenv("GENAI_ENABLE_CONTENT_CAPTURE", "") == ""
                and os.getenv(OTEL_GENAI_CAPTURE_MESSAGE_CONTENT, "").strip() == ""
            ):
                self.enable_content_capture = True


from opentelemetry import trace
from opentelemetry.sdk.resources import (  # noqa: F401
    DEPLOYMENT_ENVIRONMENT,
    SERVICE_NAME,
    TELEMETRY_SDK_NAME,
    Resource,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

if os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL") == "grpc":
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
else:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter


def setup_tracing(
    config: "OTelConfig",  # Use OTelConfig from this module
    tracer_name: str,
    disable_batch: bool = False,
):
    """
    Sets up tracing with OpenTelemetry.
    Initializes the tracer provider and configures the span processor and exporter.
    """

    try:
        # Disable Haystack Auto Tracing
        os.environ["HAYSTACK_AUTO_TRACE_ENABLED"] = "false"

        # Create a resource with the service name attribute.
        resource = Resource.create(
            attributes={
                SERVICE_NAME: config.service_name,
                DEPLOYMENT_ENVIRONMENT: os.getenv("ENVIRONMENT", "dev"),
                TELEMETRY_SDK_NAME: "genai_otel_instrument",
            }
        )

        # Initialize the TracerProvider with the created resource.
        trace.set_tracer_provider(TracerProvider(resource=resource))

        # Configure the span exporter and processor based on whether the endpoint is effectively set.
        if config.endpoint:
            span_exporter = OTLPSpanExporter(headers=config.headers)
            span_processor = (
                BatchSpanProcessor(span_exporter)
                if not disable_batch
                else SimpleSpanProcessor(span_exporter)
            )
        else:
            span_exporter = ConsoleSpanExporter()
            span_processor = SimpleSpanProcessor(span_exporter)

        trace.get_tracer_provider().add_span_processor(span_processor)

        return trace.get_tracer(tracer_name)

    except Exception as e:
        logger.error("Failed to initialize OpenTelemetry: %s", e, exc_info=True)
        return None
