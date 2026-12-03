"""Prove that Foundry answers one call from this project's own Python code."""

import time

from dotenv import load_dotenv

from underwriting.foundry import FoundryAdapter


def main() -> None:
    load_dotenv()
    start = time.perf_counter()
    reply = FoundryAdapter().complete(
        system="Reply with one sentence.",
        user="What is underwriting?",
        max_tokens=256,
        timeout=60.0,
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    print(f"model: {reply.model}")
    print(f"reply: {reply.text}")
    print(f"input_tokens: {reply.input_tokens}")
    print(f"output_tokens: {reply.output_tokens}")
    print(f"elapsed_ms: {elapsed_ms}")


if __name__ == "__main__":
    main()
