import pytest

from decisionmesh.models.llm import CheapModel, OpenAIResponsesModel, StrongModel
from scripts.model_factory import build_models


def test_model_factory_defaults_to_offline_mocks(monkeypatch):
    monkeypatch.delenv("DECISIONMESH_PROVIDER", raising=False)

    cheap, strong = build_models()

    assert isinstance(cheap, CheapModel)
    assert isinstance(strong, StrongModel)


def test_model_factory_builds_openai_adapters_from_explicit_config(monkeypatch):
    monkeypatch.setenv("DECISIONMESH_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("DECISIONMESH_CHEAP_MODEL", "cheap-id")
    monkeypatch.setenv("DECISIONMESH_STRONG_MODEL", "strong-id")
    monkeypatch.setenv("DECISIONMESH_CHEAP_INPUT_PRICE_PER_MILLION", "0.2")
    monkeypatch.setenv("DECISIONMESH_CHEAP_OUTPUT_PRICE_PER_MILLION", "0.8")
    monkeypatch.setenv("DECISIONMESH_STRONG_INPUT_PRICE_PER_MILLION", "1.0")
    monkeypatch.setenv("DECISIONMESH_STRONG_OUTPUT_PRICE_PER_MILLION", "4.0")

    cheap, strong = build_models()

    assert isinstance(cheap, OpenAIResponsesModel)
    assert isinstance(strong, OpenAIResponsesModel)
    assert cheap.name == "cheap-id"
    assert strong.name == "strong-id"
    assert cheap.input_price_per_million == 0.2
    assert strong.output_price_per_million == 4.0
    cheap.close()
    strong.close()


def test_model_factory_requires_key_and_model_ids_for_openai(monkeypatch):
    monkeypatch.setenv("DECISIONMESH_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_models()


def test_model_factory_rejects_partial_prices(monkeypatch):
    monkeypatch.setenv("DECISIONMESH_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("DECISIONMESH_CHEAP_MODEL", "cheap-id")
    monkeypatch.setenv("DECISIONMESH_STRONG_MODEL", "strong-id")
    monkeypatch.setenv("DECISIONMESH_CHEAP_INPUT_PRICE_PER_MILLION", "0.2")
    monkeypatch.delenv("DECISIONMESH_CHEAP_OUTPUT_PRICE_PER_MILLION", raising=False)

    with pytest.raises(ValueError, match="Set both"):
        build_models()
