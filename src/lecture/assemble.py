"""Assemble step. Stage 1 stub: block titles only."""

from lecture import storage
from lecture.config import Context
from lecture.models import Blocks


def run(ctx: Context) -> None:
    blocks = storage.read_model(ctx.blocks_path, Blocks)
    lines = ["# Конспект (заглушка)", ""]
    lines += [f"## {block.title} ({block.frame})" for block in blocks.blocks]
    storage.write_text(ctx.lecture_path, "\n".join(lines) + "\n")
