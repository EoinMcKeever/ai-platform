from typing import Literal
from pydantic import BaseModel, ConfigDict

import os

import httpx
import pytest
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000")
API_KEY = os.getenv("LITELLM_MASTER_KEY")

class ClassificationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classification: Literal["urgent", "normal", "spam"]

@pytest.fixture
def client():
    with httpx.Client(base_url=BASE_URL, timeout=30) as client:
        yield client


def test_gateway_available(client):
    response = client.get("/health/liveliness")

    assert response.status_code == 200


def test_missing_api_key(client):
    response = client.get("/v1/models")

    assert response.status_code in (401, 403)


def test_invalid_api_key(client):
    response = client.get(
        "/v1/models",
        headers={"Authorization": "Bearer sk-invalid-key"},
    )

    assert response.status_code in (401, 403)


def test_valid_api_key(client):
    assert API_KEY, "Missing LITELLM_MASTER_KEY"

    response = client.get(
        "/v1/models",
        headers={"Authorization": f"Bearer {API_KEY}"},
    )

    assert response.status_code == 200


def test_available_models(client):
    assert API_KEY, "Missing LITELLM_MASTER_KEY"

    response = client.get(
        "/v1/models",
        headers={"Authorization": f"Bearer {API_KEY}"},
    )

    assert response.status_code == 200

    models = {model["id"] for model in response.json()["data"]}

    expected_models = {
        "local-fast",
        "local-reasoning",
        "local-instruct",
    }

    assert expected_models.issubset(models)

@pytest.mark.parametrize(
    "model",
    [
        "local-fast",
        "local-reasoning",
        "local-instruct",
    ],
)
def test_model_inference(client, model):
    assert API_KEY, "Missing LITELLM_MASTER_KEY"

    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "What is 2 + 2? Return only the number.",
                }
            ],
            "temperature": 0,
            "max_tokens": 1024,
        },
        timeout=120,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model"] == model
    assert len(data["choices"]) > 0

    choice = data["choices"][0]

    assert choice["finish_reason"] == "stop"

    content = choice["message"]["content"]

    assert isinstance(content, str)
    assert content.strip() == "4"

    assert data["usage"]["completion_tokens"] > 0

def test_structured_output(client):
    assert API_KEY, "Missing LITELLM_MASTER_KEY"

    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={
            "model": "local-fast",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Classify the email as urgent, normal "
                        "or spam. Return JSON only."
                    ),
                },
                {
                    "role": "user",
                    "content": "Please confirm your interview attendance.",
                },
            ],
            "max_tokens": 100,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "classification",
                    "strict": True,
                    "schema": ClassificationResponse.model_json_schema(),
                },
            },
        },
        timeout=120,
    )

    assert response.status_code == 200

    choice = response.json()["choices"][0]

    assert choice["finish_reason"] == "stop"

    content = choice["message"]["content"]

    result = ClassificationResponse.model_validate_json(content)

    assert result.classification in {"urgent", "normal", "spam"}