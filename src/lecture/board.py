"""Board step. Stage 1 stub: one placeholder block per key frame, no API calls."""

from lecture import storage
from lecture.config import Context
from lecture.models import Block, Blocks, Frames


def run(ctx: Context) -> None:
    frames = storage.read_model(ctx.frames_path, Frames)
    blocks = [
        Block(
            frame=frame.id,
            t=frame.t,
            from_=frame.from_,
            title="Заглушка",
            board_md="",
            speech_md="",
            issues=[],
        )
        for frame in frames.frames
    ]
    storage.write_model(ctx.blocks_path, Blocks(model="stub", requests=0, blocks=blocks))
