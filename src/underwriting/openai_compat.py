"""The fallback model on any OpenAI-compatible host, behind the model port.

The only module that imports openai.
"""

import os

from openai import APIError, APIStatusError, APITimeoutError, OpenAI

from underwriting.llm import Completion, ModelTimeout, ModelUnavailable, status_failure


class OpenAICompatAdapter:
    live = True

    def __init__(self, sdk: OpenAI | None = None) -> None:
        # The SDK never retries; call_llm owns retries and backoff.
        self.sdk = sdk or OpenAI(
            base_url=os.environ["FALLBACK_BASE_URL"],
            api_key=os.environ["FALLBACK_API_KEY"],
            max_retries=0,
        )
        # Read once, here, so a missing name stops the run before any case is started.
        self.model = os.environ["FALLBACK_MODEL"]

    def complete(self, *, system: str, user: str, max_tokens: int, timeout: float) -> Completion:
        try:
            response = self.sdk.chat.completions.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                timeout=timeout,
            )
        except APITimeoutError as exc:
            raise ModelTimeout(str(exc)) from exc
        except APIStatusError as exc:
            raise status_failure(exc.status_code, str(exc)) from exc
        except APIError as exc:  # a dropped connection
            raise ModelUnavailable(str(exc)) from exc
        if not response.choices:
            raise ModelUnavailable("the reply had no choices")
        text = response.choices[0].message.content or ""
        usage = response.usage
        tokens = (usage.prompt_tokens, usage.completion_tokens) if usage else (0, 0)
        return Completion(text, *tokens, self.model)
