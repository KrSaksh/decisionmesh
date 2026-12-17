from math import isfinite
from typing import Any

import httpx

from .base import ModelRunner
from .response import ModelResponse


class OpenAIResponsesModel(ModelRunner):
    """Minimal synchronous adapter for OpenAI's Responses API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 60.0,
        input_price_per_million: float | None = None,
        output_price_per_million: float | None = None,
        cached_input_price_per_million: float | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key must not be empty.")
        if not model.strip():
            raise ValueError("model must not be empty.")
        if not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")
        if (input_price_per_million is None) != (output_price_per_million is None):
            raise ValueError(
                "Configure both input and output prices, or leave both unset."
            )

        prices = (
            input_price_per_million,
            output_price_per_million,
            cached_input_price_per_million,
        )
        if any(
            price is not None and (not isfinite(price) or price < 0)
            for price in prices
        ):
            raise ValueError("Configured token prices must be finite and non-negative.")
        if cached_input_price_per_million is not None and input_price_per_million is None:
            raise ValueError("A cached-input price requires an input price.")

        self._name = model.strip()
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.input_price_per_million = input_price_per_million
        self.output_price_per_million = output_price_per_million
        self.cached_input_price_per_million = cached_input_price_per_million
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_seconds)

    @property
    def name(self) -> str:
        return self._name

    def generate(self, prompt: str) -> str:
        return self.generate_with_usage(prompt).text

    def generate_with_usage(self, prompt: str) -> ModelResponse:
        response = self._client.post(
            f"{self.base_url}/responses",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.name, "input": prompt},
        )
        response.raise_for_status()

        payload = response.json()
        if not isinstance(payload, dict):
            raise TypeError("Responses API returned an invalid JSON object.")

        status = payload.get("status")
        if status is not None and status != "completed":
            details = payload.get("incomplete_details")
            raise RuntimeError(
                f"Responses API returned status {status!r}"
                + (f": {details}" if details else ".")
            )

        text = self._extract_text(payload)
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return ModelResponse(text=text)

        input_tokens = self._read_token_count(usage.get("input_tokens"))
        output_tokens = self._read_token_count(usage.get("output_tokens"))
        cached_tokens = None
        input_details = usage.get("input_tokens_details")
        if isinstance(input_details, dict):
            cached_tokens = self._read_token_count(input_details.get("cached_tokens"))

        cost = self._estimate_usage_cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_tokens,
        )
        return ModelResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_estimated_cost=cost,
        )

    def close(self) -> None:
        """Close the HTTP client when this adapter created it."""
        if self._owns_client:
            self._client.close()

    @staticmethod
    def _extract_text(payload: dict[str, Any]) -> str:
        chunks: list[str] = []
        output = payload.get("output", [])
        if isinstance(output, list):
            for item in output:
                if not isinstance(item, dict):
                    continue
                content = item.get("content", [])
                if not isinstance(content, list):
                    continue
                for block in content:
                    if (
                        isinstance(block, dict)
                        and block.get("type") == "output_text"
                        and isinstance(block.get("text"), str)
                    ):
                        chunks.append(block["text"])

        text = "".join(chunks)
        if not text.strip():
            raise ValueError("Responses API returned no output text.")
        return text

    @staticmethod
    def _read_token_count(value: Any) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None

    def _estimate_usage_cost(
        self,
        *,
        input_tokens: int | None,
        output_tokens: int | None,
        cached_input_tokens: int | None,
    ) -> float | None:
        if (
            self.input_price_per_million is None
            or self.output_price_per_million is None
            or input_tokens is None
            or output_tokens is None
        ):
            return None

        cached_tokens = min(cached_input_tokens or 0, input_tokens)
        uncached_tokens = input_tokens - cached_tokens
        cached_price = (
            self.cached_input_price_per_million
            if self.cached_input_price_per_million is not None
            else self.input_price_per_million
        )
        return (
            uncached_tokens * self.input_price_per_million / 1_000_000
            + cached_tokens * cached_price / 1_000_000
            + output_tokens * self.output_price_per_million / 1_000_000
        )
