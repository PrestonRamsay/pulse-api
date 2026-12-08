"""The API key: callers send it in the X-API-Key header."""

import os
import secrets

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

header = APIKeyHeader(name="X-API-Key", auto_error=False)


def expected_key() -> str:
    """The key comes from the API_KEY environment variable, never from the code or the image."""
    key = os.environ.get("API_KEY", "")
    if not key:
        raise RuntimeError("API_KEY is not set; refusing to start without a key")
    return key


def require_key(given: str | None = Security(header)) -> None:
    if given is None or not secrets.compare_digest(given.encode(), expected_key().encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or wrong API key",
                            headers={"WWW-Authenticate": "APIKey"})
