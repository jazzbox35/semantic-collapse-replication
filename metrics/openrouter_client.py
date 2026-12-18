"""Shared OpenRouter embedding settings for the metrics scripts."""

import os

BASE_URL = "https://openrouter.ai/api/v1"
API_KEY_ENV = "OPENROUTER_API_KEY"
MODEL = "openai/text-embedding-3-large"
DIMENSIONS = 3072


def create_client(key_env=API_KEY_ENV):
    key = os.environ.get(key_env, "").strip()
    if not key:
        raise RuntimeError(f"Set {key_env} to an OpenRouter API key to generate embeddings.")

    from openai import OpenAI

    return OpenAI(api_key=key, base_url=BASE_URL)


def embed(client, texts):
    response = client.embeddings.create(
        model=MODEL, input=list(texts), encoding_format="float"
    )
    rows = sorted(response.data, key=lambda row: row.index)
    if [row.index for row in rows] != list(range(len(texts))):
        raise ValueError("OpenRouter returned unexpected embedding indices")
    if any(len(row.embedding) != DIMENSIONS for row in rows):
        raise ValueError(f"Expected {DIMENSIONS} dimensions from {MODEL}")
    return [row.embedding for row in rows]
