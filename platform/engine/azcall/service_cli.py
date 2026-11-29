from __future__ import annotations

import os

import uvicorn

from .api import ApiSettings, create_app


def main() -> None:
    settings = ApiSettings.from_env()
    uvicorn.run(
        create_app(settings),
        host=os.environ.get("AZCALL_API_HOST", "127.0.0.1"),
        port=int(os.environ.get("AZCALL_API_PORT", "8080")),
    )


if __name__ == "__main__":
    main()
