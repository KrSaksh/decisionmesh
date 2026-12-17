import httpx
import pytest

from decisionmesh.models.llm import OpenAIResponsesModel


def make_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_responses_parses_text_usage_and_configured_cost():
    requested = {}

    def handler(request: httpx.Request) -> httpx.Response:
        requested["url"] = str(request.url)
        requested["authorization"] = request.headers.get("Authorization")
        requested["body"] = request.read().decode()
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {"type": "reasoning", "content": []},
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "The "},
                            {"type": "output_text", "text": "answer."},
                        ],
                    },
                ],
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "input_tokens_details": {"cached_tokens": 40},
                },
            },
        )

    client = make_client(handler)
    model = OpenAIResponsesModel(
        api_key="test-key",
        model="test-model",
        input_price_per_million=10.0,
        output_price_per_million=40.0,
        cached_input_price_per_million=2.0,
        client=client,
    )

    result = model.generate_with_usage("Say something")

    assert result.text == "The answer."
    assert result.input_tokens == 100
    assert result.output_tokens == 20
    assert result.usage_estimated_cost == pytest.approx(0.00148)
    assert requested["url"] == "https://api.openai.com/v1/responses"
    assert requested["authorization"] == "Bearer test-key"
    assert '"model":"test-model"' in requested["body"]
    assert '"input":"Say something"' in requested["body"]
    client.close()


def test_openai_responses_without_usage_returns_text_and_unknown_cost():
    client = make_client(
        lambda request: httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {"content": [{"type": "output_text", "text": "hello"}]}
                ],
            },
        )
    )
    model = OpenAIResponsesModel(
        api_key="test-key",
        model="test-model",
        input_price_per_million=1.0,
        output_price_per_million=2.0,
        client=client,
    )

    result = model.generate_with_usage("prompt")

    assert result.text == "hello"
    assert result.input_tokens is None
    assert result.output_tokens is None
    assert result.usage_estimated_cost is None
    client.close()


def test_openai_responses_rejects_incomplete_response():
    client = make_client(
        lambda request: httpx.Response(
            200,
            json={
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
        )
    )
    model = OpenAIResponsesModel(api_key="test-key", model="test-model", client=client)

    with pytest.raises(RuntimeError, match="incomplete"):
        model.generate("prompt")
    client.close()


def test_openai_responses_surfaces_http_errors():
    client = make_client(
        lambda request: httpx.Response(401, json={"error": {"message": "bad key"}})
    )
    model = OpenAIResponsesModel(api_key="test-key", model="test-model", client=client)

    with pytest.raises(httpx.HTTPStatusError):
        model.generate("prompt")
    client.close()


def test_openai_responses_requires_a_complete_price_pair():
    with pytest.raises(ValueError, match="both input and output"):
        OpenAIResponsesModel(
            api_key="test-key",
            model="test-model",
            input_price_per_million=1.0,
        )
