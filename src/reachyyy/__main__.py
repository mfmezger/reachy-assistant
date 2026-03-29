from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv
from loguru import logger

from reachyyy.app import ReachyConversationApp
from reachyyy.config import load_settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args()

    load_dotenv(override=True)
    settings = load_settings()
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>",
    )

    if args.print_config:
        print(settings)
        return

    ReachyConversationApp(settings).run_forever()
