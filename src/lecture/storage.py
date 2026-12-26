import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from lecture.errors import LectureError

ModelT = TypeVar("ModelT", bound=BaseModel)


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Yield a temporary path next to `path`; rename it over `path` on success."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=path.suffix)
    os.close(handle)
    temp = Path(name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_text(path: Path, text: str) -> None:
    with atomic_path(path) as temp:
        temp.write_text(text, encoding="utf-8")


def write_model(path: Path, model: BaseModel) -> None:
    write_text(path, model.model_dump_json(indent=2) + "\n")


def read_model(path: Path, schema: type[ModelT]) -> ModelT:
    if not path.is_file():
        raise LectureError(f"Нет файла {path}. Сначала выполните предыдущие шаги.")
    try:
        return schema.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise LectureError(f"Файл {path} не соответствует формату.") from error


def is_valid(path: Path, schema: type[BaseModel]) -> bool:
    try:
        read_model(path, schema)
    except LectureError:
        return False
    return True
