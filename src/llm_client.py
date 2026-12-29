"""Unified LLM client supporting Groq (OpenAI-compatible), OpenAI, and Anthropic."""

from __future__ import annotations

import re
from typing import Protocol

from src.config import GROQ_BASE_URL

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


class LLMClientError(RuntimeError):
    """Raised when an LLM API call fails or is misconfigured."""


class LLMClientProtocol(Protocol):
    """Minimal protocol enabling dependency injection and offline testing."""

    provider: str
    model: str

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 800,
    ) -> str: ...


def strip_reasoning_tags(text: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by models like Qwen3."""
    return THINK_BLOCK_RE.sub("", text).strip()


class MultiProviderLLMClient:
    """Routes structured JSON completions to Groq, OpenAI, or Anthropic."""

    def __init__(self, provider: str, model: str, api_key: str) -> None:
        self.provider = provider.lower().strip()
        self.model = model.strip()
        self.api_key = api_key.strip()

        if self.provider not in ("groq", "openai", "anthropic"):
            raise LLMClientError(
                f"Unsupported provider '{self.provider}'. Choose 'groq', 'openai', or 'anthropic'."
            )
        if not self.api_key:
            raise LLMClientError(
                f"Missing API key for provider '{self.provider}'. "
                "Add it in the sidebar or your .env file."
            )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 800,
    ) -> str:
        """Send a chat completion request expecting a JSON object response."""
        if self.provider in ("groq", "openai"):
            return self._complete_openai_compatible(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        return self._complete_anthropic(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def _complete_openai_compatible(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

        client_kwargs: dict[str, object] = {"api_key": self.api_key}
        if self.provider == "groq":
            client_kwargs["base_url"] = GROQ_BASE_URL

        client = OpenAI(**client_kwargs)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
        except AuthenticationError as exc:
            raise LLMClientError(
                f"Authentication failed for {self.provider.upper()}. Please verify your API key."
            ) from exc
        except RateLimitError as exc:
            raise LLMClientError(
                f"{self.provider.upper()} rate limit reached. Wait a moment or switch models."
            ) from exc
        except APIConnectionError as exc:
            raise LLMClientError(
                f"Network error contacting {self.provider.upper()} API: {exc}"
            ) from exc
        except APIError as exc:
            # Some models reject response_format=json_object; retry cleanly without it
            if "response_format" in str(exc).lower() or "json_validate_failed" in str(exc).lower():
                try:
                    response = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                except Exception as retry_exc:
                    raise LLMClientError(
                        f"{self.provider.upper()} API error: {retry_exc}"
                    ) from retry_exc
            else:
                raise LLMClientError(f"{self.provider.upper()} API error: {exc}") from exc

        content = response.choices[0].message.content or ""
        return strip_reasoning_tags(content)

    def _complete_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        from anthropic import Anthropic, APIConnectionError, APIError, AuthenticationError, RateLimitError

        client = Anthropic(api_key=self.api_key)
        try:
            response = client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
        except AuthenticationError as exc:
            raise LLMClientError(
                "Authentication failed for Anthropic. Please verify your ANTHROPIC_API_KEY."
            ) from exc
        except RateLimitError as exc:
            raise LLMClientError(
                "Anthropic rate limit reached. Please wait a moment and try again."
            ) from exc
        except APIConnectionError as exc:
            raise LLMClientError(f"Network error contacting Anthropic API: {exc}") from exc
        except APIError as exc:
            raise LLMClientError(f"Anthropic API error: {exc}") from exc

        text_parts = [block.text for block in response.content if getattr(block, "type", "") == "text"]
        return strip_reasoning_tags("\n".join(text_parts))
