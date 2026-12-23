import argparse
import asyncio
import sys

import uvicorn

from scribe.app import create_app
from scribe.config import get_settings
from scribe.crypto import SecretKeyNotConfiguredError
from scribe.db import dispose_engine, session_scope
from scribe.services.settings import (
    InvalidLlmKeyError,
    KeyStatus,
    set_llm_key,
)


async def _set_llm_key_from_stdin() -> KeyStatus:
    raw_key = sys.stdin.read()
    async with session_scope() as session:
        status = await set_llm_key(session, raw_key)
    await dispose_engine()
    return status


def run_server() -> None:
    settings = get_settings()
    uvicorn.run(
        create_app(),
        host=settings.host,
        port=settings.port,
        workers=1,
        ws_max_size=65536,
        log_level="info",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scribe")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser(
        "set-llm-key",
        help="Read the LLM API key from stdin and store it encrypted for the current base URL",
    )
    args = parser.parse_args(argv)

    if args.command == "set-llm-key":
        try:
            status = asyncio.run(_set_llm_key_from_stdin())
        except InvalidLlmKeyError as exc:
            print("invalid_api_key", file=sys.stderr)
            raise SystemExit(2) from exc
        except SecretKeyNotConfiguredError as exc:
            print("secret_key_not_configured", file=sys.stderr)
            raise SystemExit(2) from exc
        print(f"llm_key stored: source={status.source}")
        return

    run_server()


if __name__ == "__main__":
    main()
