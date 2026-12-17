import os

from decisionmesh.models.llm import (
    CheapModel,
    ModelRunner,
    OpenAIResponsesModel,
    StrongModel,
)


def build_models() -> tuple[ModelRunner, ModelRunner]:
    """Build cheap and strong model adapters from environment configuration.

    The default is deterministic mocks so development and CI remain offline.
    Set DECISIONMESH_PROVIDER=openai to opt into real provider requests.
    """
    provider = os.environ.get("DECISIONMESH_PROVIDER", "mock").strip().lower()
    if provider == "mock":
        return CheapModel(), StrongModel()
    if provider != "openai":
        raise ValueError(
            "DECISIONMESH_PROVIDER must be either 'mock' or 'openai'."
        )

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    cheap_model_id = os.environ.get("DECISIONMESH_CHEAP_MODEL", "").strip()
    strong_model_id = os.environ.get("DECISIONMESH_STRONG_MODEL", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required when using the OpenAI provider.")
    if not cheap_model_id or not strong_model_id:
        raise ValueError(
            "Set DECISIONMESH_CHEAP_MODEL and DECISIONMESH_STRONG_MODEL "
            "to provider model IDs."
        )

    base_url = os.environ.get(
        "DECISIONMESH_OPENAI_BASE_URL", "https://api.openai.com/v1"
    )
    timeout_seconds = _read_float("DECISIONMESH_API_TIMEOUT_SECONDS", default=60.0)

    cheap_prices = _read_prices("CHEAP")
    strong_prices = _read_prices("STRONG")
    return (
        OpenAIResponsesModel(
            api_key=api_key,
            model=cheap_model_id,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            **cheap_prices,
        ),
        OpenAIResponsesModel(
            api_key=api_key,
            model=strong_model_id,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            **strong_prices,
        ),
    )


def _read_prices(tier: str) -> dict[str, float | None]:
    input_price = _read_optional_float(
        f"DECISIONMESH_{tier}_INPUT_PRICE_PER_MILLION"
    )
    output_price = _read_optional_float(
        f"DECISIONMESH_{tier}_OUTPUT_PRICE_PER_MILLION"
    )
    cached_price = _read_optional_float(
        f"DECISIONMESH_{tier}_CACHED_INPUT_PRICE_PER_MILLION"
    )
    if (input_price is None) != (output_price is None):
        raise ValueError(
            f"Set both DECISIONMESH_{tier}_INPUT_PRICE_PER_MILLION and "
            f"DECISIONMESH_{tier}_OUTPUT_PRICE_PER_MILLION, or leave both unset."
        )
    return {
        "input_price_per_million": input_price,
        "output_price_per_million": output_price,
        "cached_input_price_per_million": cached_price,
    }


def _read_float(name: str, *, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc


def _read_optional_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc
