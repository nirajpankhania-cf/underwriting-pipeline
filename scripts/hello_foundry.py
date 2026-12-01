"""Prove that Foundry answers one call from this project's own Python code."""

import os
import time

from anthropic import AnthropicFoundry
from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    client = AnthropicFoundry(max_retries=0, timeout=60.0)
    model = os.environ["UNDERWRITING_MODEL"]
    start = time.perf_counter()
    response = client.messages.create(
        model=model,
        max_tokens=256,
        messages=[{"role": "user", "content": "Reply with one sentence: what is underwriting?"}],
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    text = "".join(block.text for block in response.content if block.type == "text")
    print(f"reply: {text}")
    print(f"input_tokens: {response.usage.input_tokens}")
    print(f"output_tokens: {response.usage.output_tokens}")
    print(f"elapsed_ms: {elapsed_ms}")


if __name__ == "__main__":
    main()
