import tomllib
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from lecture.errors import LectureError
from lecture.models import Meta

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Config(BaseModel):
    # Later stages add their own sections; they are available through `model_extra`.
    model_config = ConfigDict(extra="allow")

    output_root: Path = Path("output")


def load_config(path: Path | None = None) -> Config:
    """Load `config.toml` from the current directory, falling back to the project root."""
    if path is None:
        path = Path("config.toml")
        if not path.is_file():
            path = PROJECT_ROOT / "config.toml"
    if not path.is_file():
        config, base = Config(), Path.cwd()
    else:
        try:
            config = Config.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
        except (tomllib.TOMLDecodeError, ValidationError, UnicodeDecodeError) as error:
            raise LectureError(f"Не удалось разобрать файл настроек {path}.") from error
        base = path.resolve().parent
    root = config.output_root.expanduser()
    config.output_root = root if root.is_absolute() else base / root
    return config


@dataclass(frozen=True)
class Context:
    lecture_dir: Path
    meta: Meta
    config: Config

    @property
    def video_path(self) -> Path:
        return Path(self.meta.video)

    @property
    def meta_path(self) -> Path:
        return self.lecture_dir / "meta.json"

    @property
    def region_path(self) -> Path:
        return self.lecture_dir / "region.json"

    @property
    def audio_path(self) -> Path:
        return self.lecture_dir / "audio.wav"

    @property
    def sync_path(self) -> Path:
        return self.lecture_dir / "sync.json"

    @property
    def transcript_path(self) -> Path:
        return self.lecture_dir / "transcript.json"

    @property
    def transcript_windows_path(self) -> Path:
        return self.lecture_dir / "transcript_windows.json"

    @property
    def frames_path(self) -> Path:
        return self.lecture_dir / "frames.json"

    @property
    def frames_dir(self) -> Path:
        return self.lecture_dir / "frames"

    @property
    def blocks_path(self) -> Path:
        return self.lecture_dir / "blocks.json"

    @property
    def lecture_path(self) -> Path:
        return self.lecture_dir / "lecture.md"

    @property
    def chapter_answer_path(self) -> Path:
        return self.lecture_dir / "chapter.json"

    @property
    def chapter_tex_path(self) -> Path:
        return self.lecture_dir / "chapter.tex"

    @property
    def chapter_pdf_path(self) -> Path:
        return self.lecture_dir / "chapter.pdf"

    @property
    def chapter_notes_path(self) -> Path:
        return self.lecture_dir / "chapter_notes.md"
