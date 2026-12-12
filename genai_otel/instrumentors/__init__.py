"""Module for OpenTelemetry instrumentors for various LLM providers and frameworks.

This package contains individual instrumentor classes for different Generative AI
libraries and frameworks, allowing for automatic tracing and metric collection
of their operations.

All imports are done lazily to avoid ImportError when optional dependencies
are not installed.
"""

from .anthropic_instrumentor import AnthropicInstrumentor
from .antigravity_instrumentor import AntigravityInstrumentor
from .anyscale_instrumentor import AnyscaleInstrumentor
from .autogen_agentchat_instrumentor import AutoGenAgentChatInstrumentor
from .autogen_instrumentor import AutoGenInstrumentor
from .aws_bedrock_instrumentor import AWSBedrockInstrumentor
from .azure_ai_inference_instrumentor import AzureAIInferenceInstrumentor
from .azure_openai_instrumentor import AzureOpenAIInstrumentor
from .baseten_instrumentor import BasetenInstrumentor
from .bedrock_agents_instrumentor import BedrockAgentsInstrumentor
from .cohere_instrumentor import CohereInstrumentor
from .cometapi_instrumentor import CometAPIInstrumentor
from .crewai_instrumentor import CrewAIInstrumentor
from .databricks_instrumentor import DatabricksInstrumentor
from .dspy_instrumentor import DSPyInstrumentor
from .elevenlabs_instrumentor import ElevenLabsInstrumentor
from .google_adk_instrumentor import GoogleADKInstrumentor
from .google_ai_instrumentor import GoogleAIInstrumentor
from .groq_instrumentor import GroqInstrumentor
from .guardrails_ai_instrumentor import GuardrailsAIInstrumentor
from .haystack_instrumentor import HaystackInstrumentor
from .huggingface_instrumentor import HuggingFaceInstrumentor
from .hyperbolic_instrumentor import HyperbolicInstrumentor
from .instructor_instrumentor import InstructorInstrumentor
from .langchain_instrumentor import LangChainInstrumentor
from .langgraph_instrumentor import LangGraphInstrumentor
from .liquid_audio_instrumentor import LiquidAudioInstrumentor
from .litellm_latency_instrumentor import LiteLLMLatencyInstrumentor
from .llamacpp_instrumentor import LlamaCppInstrumentor
from .llamaindex_instrumentor import LlamaIndexInstrumentor
from .meta_instrumentor import MetaInstrumentor
from .mistralai_instrumentor import MistralAIInstrumentor
from .native_agent_instrumentors import (
    MicrosoftAgentFrameworkInstrumentor,
    StrandsAgentsInstrumentor,
)
from .ollama_instrumentor import OllamaInstrumentor
from .openai_agents_instrumentor import OpenAIAgentsInstrumentor

# Import instrumentors only - they handle their own dependency checking
from .openai_instrumentor import OpenAIInstrumentor
from .openrouter_instrumentor import OpenRouterInstrumentor
from .pydantic_ai_instrumentor import PydanticAIInstrumentor
from .replicate_instrumentor import ReplicateInstrumentor
from .sambanova_instrumentor import SambaNovaInstrumentor
from .sarvam_instrumentor import SarvamAIInstrumentor
from .sentence_transformers_instrumentor import SentenceTransformersInstrumentor
from .strands_harness_instrumentor import StrandsHarnessInstrumentor
from .togetherai_instrumentor import TogetherAIInstrumentor
from .typesafe_instrumentor import TypeSafeInstrumentor
from .vertexai_instrumentor import VertexAIInstrumentor
from .vllm_instrumentor import VLLMInstrumentor
from .xai_instrumentor import XAIInstrumentor

__all__ = [
    "OpenAIInstrumentor",
    "OpenAIAgentsInstrumentor",
    "OpenRouterInstrumentor",
    "MetaInstrumentor",
    "BasetenInstrumentor",
    "AnthropicInstrumentor",
    "AntigravityInstrumentor",
    "GoogleADKInstrumentor",
    "GoogleAIInstrumentor",
    "AWSBedrockInstrumentor",
    "AzureAIInferenceInstrumentor",
    "AzureOpenAIInstrumentor",
    "AutoGenAgentChatInstrumentor",
    "AutoGenInstrumentor",
    "BedrockAgentsInstrumentor",
    "CohereInstrumentor",
    "CometAPIInstrumentor",
    "CrewAIInstrumentor",
    "DatabricksInstrumentor",
    "DSPyInstrumentor",
    "MistralAIInstrumentor",
    "TogetherAIInstrumentor",
    "GroqInstrumentor",
    "GuardrailsAIInstrumentor",
    "HaystackInstrumentor",
    "InstructorInstrumentor",
    "LlamaCppInstrumentor",
    "OllamaInstrumentor",
    "VLLMInstrumentor",
    "VertexAIInstrumentor",
    "ReplicateInstrumentor",
    "AnyscaleInstrumentor",
    "SambaNovaInstrumentor",
    "HyperbolicInstrumentor",
    "LangChainInstrumentor",
    "LangGraphInstrumentor",
    "LiteLLMLatencyInstrumentor",
    "LiquidAudioInstrumentor",
    "LlamaIndexInstrumentor",
    "HuggingFaceInstrumentor",
    "PydanticAIInstrumentor",
    "ElevenLabsInstrumentor",
    "SarvamAIInstrumentor",
    "SentenceTransformersInstrumentor",
    "TypeSafeInstrumentor",
    "StrandsHarnessInstrumentor",
    "MicrosoftAgentFrameworkInstrumentor",
    "StrandsAgentsInstrumentor",
    "XAIInstrumentor",
]
