from __future__ import annotations

import argparse
from pathlib import Path

from .review_server import serve_review_packet


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local-only AzCall gold review UI")
    parser.add_argument("packet")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    serve_review_packet(Path(args.packet), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
