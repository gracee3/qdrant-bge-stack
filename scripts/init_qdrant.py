#!/usr/bin/env python3
"""Entrypoint for initializing Qdrant collections."""

from __future__ import annotations

import argparse
import logging

from qdrant_bge_stack.cli import cmd_init_qdrant


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/app/qdrant.toml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(cmd_init_qdrant(args.config, args.force))


if __name__ == "__main__":
    main()
