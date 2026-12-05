"""Container health check: ``python -m ragbase.healthcheck`` exits 0 when healthy.

The Docker image runs either the Streamlit UI or the REST API, so by default this
checks both local health endpoints and passes if either answers. Set
``RAGBASE_HEALTHCHECK_URL`` to check one specific URL instead.
"""

from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request

DEFAULT_URLS = (
    "http://127.0.0.1:8501/_stcore/health",  # Streamlit UI
    "http://127.0.0.1:8000/health",  # REST API
)


def is_healthy(url: str, timeout: float = 4.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


def main() -> int:
    configured = os.environ.get("RAGBASE_HEALTHCHECK_URL")
    urls = [configured] if configured else list(DEFAULT_URLS)
    return 0 if any(is_healthy(url) for url in urls) else 1


if __name__ == "__main__":
    sys.exit(main())
