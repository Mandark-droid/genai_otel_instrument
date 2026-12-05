"""Meta example with genai-otel-instrument.

Meta serves the Muse models on an OpenAI-compatible API at https://api.meta.ai/v1.
Call it with the openai client; the instrumentor recognises the host and traces the
call as gen_ai.system="meta" (not "openai").

    pip install "genai-otel-instrument[meta]"
    export META_API_KEY=...
    python examples/meta/example.py
"""

import os

import genai_otel

genai_otel.instrument()

from openai import OpenAI  # noqa: E402  (import after instrument())

client = OpenAI(base_url="https://api.meta.ai/v1", api_key=os.environ["META_API_KEY"])

# Muse models reason before answering and the reasoning counts as output tokens,
# so leave room: a small max_tokens can be used up by reasoning alone.
response = client.chat.completions.create(
    model="muse-ember-1.0",
    messages=[{"role": "user", "content": "Reply with one word: the colour of the sky."}],
    max_tokens=512,
)
print(response.choices[0].message.content)
print(response.usage)

# The Llama API, with Meta's own client (pip install llama-api-client):
#
#     from llama_api_client import LlamaAPIClient
#     llama = LlamaAPIClient(api_key=os.environ["LLAMA_API_KEY"])
#     llama.chat.completions.create(
#         model="Llama-4-Maverick-17B-128E-Instruct-FP8",
#         messages=[{"role": "user", "content": "Hello"}],
#     )
