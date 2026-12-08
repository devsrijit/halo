"""The address of the vLLM server that the eval commands talk to, read from ``VLLM_SERVER_URL``.

This module imports the standard library only, so a command can read the address before any package is installed.
"""

import os
from collections.abc import Mapping
from urllib.parse import urlsplit

SERVER_URL_ENV = "VLLM_SERVER_URL"


def resolve_server_url(environ: Mapping[str, str] = os.environ) -> str:
    """The base URL of the OpenAI API of the server, with ``/v1`` at the end. ``VLLM_SERVER_URL`` holds the server
    URL with or without ``/v1``. Raises ``ValueError`` when the variable is missing or is no http URL."""
    raw = (environ.get(SERVER_URL_ENV) or "").strip()
    if not raw:
        raise ValueError(
            f"{SERVER_URL_ENV} is not set. Set it to the base URL of the vLLM server, for example http://host:8000."
        )
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(
            f"{SERVER_URL_ENV}={raw!r} is no http URL. Use the form http://host:8000 or http://host:8000/v1."
        )
    base = raw.rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


def server_host(url: str) -> str:
    """The host and port of ``url``, with no user name or password."""
    parts = urlsplit(url)
    return parts.hostname if parts.port is None else f"{parts.hostname}:{parts.port}"
