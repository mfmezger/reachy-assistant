from __future__ import annotations

import argparse

from dotenv import load_dotenv

from reachyyy.app import ReachyConversationApp
from reachyyy.config import load_settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    settings = load_settings()

    if args.print_config:
        print(settings)
        return

    ReachyConversationApp(settings).run_forever()
