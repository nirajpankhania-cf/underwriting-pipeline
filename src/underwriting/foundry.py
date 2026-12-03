"""Claude on Microsoft Foundry behind the model port. The only module that imports anthropic."""

import os

from anthropic import AnthropicFoundry, APIError, APIStatusError, APITimeoutError

from underwriting.llm import Completion, ModelTimeout, ModelUnavailable, status_failure


class FoundryAdapter:
    live = True

    def __init__(self, sdk: AnthropicFoundry | None = None) -> None:
        # The SDK never retries; call_llm owns retries and backoff.
        self.sdk = sdk or AnthropicFoundry(max_retries=0)
        # Read once, here, so a missing name stops the run before any case is started.
        self.model = os.environ["UNDERWRITING_MODEL"]

    def complete(self, *, system: str, user: str, max_tokens: int, timeout: float) -> Completion:
        try:
            response = self.sdk.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                timeout=timeout,
            )
        except APITimeoutError as exc:
            raise ModelTimeout(str(exc)) from exc
        except APIStatusError as exc:
            raise status_failure(exc.status_code, str(exc)) from exc
        except APIError as exc:  # a dropped connection
            raise ModelUnavailable(str(exc)) from exc
        text = "".join(block.text for block in response.content if block.type == "text")
        usage = response.usage
        tokens = (usage.input_tokens, usage.output_tokens)
        return Completion(text, *tokens, self.model, response.stop_reason)
