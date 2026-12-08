import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

EXAMPLES = json.loads((Path(__file__).parent / "data" / "project1_examples.json").read_text())
TEST_KEY = "test-key-not-a-secret"


@pytest.fixture(scope="session")
def client():
    """The real app with the real models/latenet.pt; the `with` block runs startup."""
    mp = pytest.MonkeyPatch()
    mp.setenv("API_KEY", TEST_KEY)
    from pulse_api.main import app
    with TestClient(app) as c:
        yield c
    mp.undo()


@pytest.fixture
def auth():
    return {"X-API-Key": TEST_KEY}


@pytest.fixture
def trip():
    return dict(EXAMPLES[0]["request"])
