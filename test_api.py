
import numpy as np
import pytest

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app import create_app, COLLECTION

API_KEY = "week6-secret-key"

# Fake embedding model for tests.
# This avoids downloading or loading the real model in pytest.

class FakeEmbeddingModel:

    def embed(self, texts):

        for text in texts:

            seed = sum(text.encode("utf-8"))

            rng = np.random.default_rng(seed)

            vector = rng.random(384).astype("float32")

            vector = vector / np.linalg.norm(vector)

            yield vector

@pytest.fixture
def client():

    fake_model = FakeEmbeddingModel()
    database = QdrantClient(":memory:")

    test_app = create_app(
        model=fake_model,
        client=database
    )

    with TestClient(test_app) as test_client:
        yield test_client

def upload_sample(client):

    response = client.post(
        "/documents",
        headers={"x-api-key": API_KEY},
        files=[
            (
                "files",
                (
                    "sample.txt",
                    b"Artificial intelligence is a field of computer science. "
                    b"Machine learning helps computers learn from data. "
                    b"Natural language processing helps computers understand text.",
                    "text/plain"
                )
            )
        ]
    )

    return response

# TEST 1: Health endpoint

def test_health(client: TestClient):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

# TEST 2: API key protection

def test_missing_api_key(client: TestClient):

    response = client.post(
        "/search",
        json={
            "query": "Artificial intelligence",
            "top_k": 5
        }
    )

    assert response.status_code == 401

# TEST 3: top_k validation

def test_top_k_validation(client: TestClient):

    response = client.post(
        "/search",
        headers={"x-api-key": API_KEY},
        json={
            "query": "Artificial intelligence",
            "top_k": 25
        }
    )

    assert response.status_code == 422

# TEST 4: Document upload and search

def test_upload_and_search(client: TestClient):

    upload_response = upload_sample(client)

    assert upload_response.status_code == 200

    search_response = client.post(
        "/search",
        headers={"x-api-key": API_KEY},
        json={
            "query": "Artificial intelligence",
            "top_k": 5
        }
    )

    assert search_response.status_code == 200

    data = search_response.json()

    assert len(data["results"]) > 0

    first_result = data["results"][0]

    assert "source" in first_result
    assert "page" in first_result
    assert "section" in first_result
    assert "score" in first_result
    assert "text" in first_result

# TEST 5: Re-upload does not increase point count

def test_reupload_does_not_grow_count(client: TestClient):

    first_response = upload_sample(client)

    assert first_response.status_code == 200

    first_count = client.app.state.client.get_collection(
        COLLECTION
    ).points_count

    second_response = upload_sample(client)

    assert second_response.status_code == 200

    second_count = client.app.state.client.get_collection(
        COLLECTION
    ).points_count

    assert first_count == second_count

# TEST 6: Unsupported document format

def test_unsupported_file(client: TestClient):

    response = client.post(
        "/documents",
        headers={"x-api-key": API_KEY},
        files=[
            (
                "files",
                (
                    "sample.csv",
                    b"some,data",
                    "text/csv"
                )
            )
        ]
    )

    assert response.status_code == 400