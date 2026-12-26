"""Prompts for board reading (stage 4)."""

from pathlib import Path


def load(name: str) -> str:
    return (Path(__file__).parent / f"{name}.md").read_text(encoding="utf-8")
