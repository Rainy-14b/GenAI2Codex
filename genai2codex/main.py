"""CLI entrypoint for serving OpenAI-compatible APIs."""

from __future__ import annotations

import argparse

import uvicorn

from genai2codex.app.api_server import create_app
from genai2codex.logging_utils import configure_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GenAI2Codex OpenAI-compatible API server.")
    parser.add_argument("--token", required=True, help="GenAI x-access-token")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--verbose", action="store_true", help="Enable detailed server logs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(verbose=args.verbose)
    app = create_app(token=args.token)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
