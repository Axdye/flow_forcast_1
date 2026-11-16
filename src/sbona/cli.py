"""Unified entry point for the physics dictionary forecasting pipeline."""

from sbona.physics.cli import build_parser, main

__all__ = ["build_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
