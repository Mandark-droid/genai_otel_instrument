"""Baseten example with genai-otel-instrument.

Baseten serves open models on an OpenAI-compatible API at
https://inference.baseten.co/v1 (Model APIs). Call it with the openai client; the
instrumentor recognises the host and traces the call as gen_ai.system="baseten"
(not "openai"), priced at Baseten's own rate.

    pip install "genai-otel-instrument[baseten]"
    export BASETEN_API_KEY=...
    python examples/baseten/example.py
"""

import os

import genai_otel

genai_otel.instrument()

from openai import OpenAI  # noqa: E402  (import after instrument())

client = OpenAI(base_url="https://inference.baseten.co/v1", api_key=os.environ["BASETEN_API_KEY"])

response = client.chat.completions.create(
    model="zai-org/GLM-5.3-Flash",
    messages=[{"role": "user", "content": "Reply with one word: the colour of the sky."}],
    max_tokens=64,
    # GLM models think before answering unless told not to.
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(response.choices[0].message.content)
print(response.usage)

# Streaming: ask for usage, or the stream carries no token counts.
stream = client.chat.completions.create(
    model="zai-org/GLM-5.3-Flash",
    messages=[{"role": "user", "content": "Count to three."}],
    max_tokens=64,
    stream=True,
    stream_options={"include_usage": True},
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
print()

# A dedicated deployment uses the same client with the deployment's own URL. Its
# spans carry token counts but no cost: it is billed for run time, not tokens.
#
#     dedicated = OpenAI(
#         base_url="https://model-<id>.api.baseten.co/environments/production/sync/v1",
#         api_key=os.environ["BASETEN_API_KEY"],
#     )
