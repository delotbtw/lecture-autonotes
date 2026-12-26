import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from lecture import board, pipeline
from lecture.config import load_config
from lecture.errors import LectureError

SUBJECTS = ("algo", "dm")
CORNERS_HELP = 'углы доски "x1,y1 x2,y2 x3,y3 x4,y4"; для нескольких досок повторите флаг'


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(2, f"Ошибка в аргументах команды ({message}). Справка: {self.prog} --help\n")


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("нужно число не меньше 1")
    return value


def add_board_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mock", action="store_true", help="заглушка вместо чтения доски по API")
    parser.add_argument("--limit", type=positive, metavar="N", help="обработать первые N кадров")


def build_parser() -> argparse.ArgumentParser:
    parser = Parser(prog="lecture", description="Лекция в видео превращается в конспект.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="КОМАНДА")

    run = commands.add_parser("run", help="пройти все шаги для видео")
    run.add_argument("video", type=Path, metavar="ВИДЕО")
    run.add_argument("--subject", required=True, choices=SUBJECTS, help="предмет")
    run.add_argument("--audio", type=Path, metavar="ФАЙЛ", help="отдельная запись звука")
    run.add_argument("--out", type=Path, metavar="ПАПКА", help="корень для результатов")
    run.add_argument(
        "--from", dest="from_step", choices=pipeline.STEPS, help="пересчитать с этого шага"
    )
    run.add_argument("--force", action="store_true", help="пересчитать все шаги")
    run.add_argument("--corners", action="append", metavar="УГЛЫ", help=CORNERS_HELP)
    add_board_flags(run)

    step = commands.add_parser("step", help="выполнить один шаг")
    step.add_argument("step", choices=pipeline.STEPS, metavar="ШАГ", help=", ".join(pipeline.STEPS))
    step.add_argument("lecture_dir", type=Path, metavar="ПАПКА_ЛЕКЦИИ")
    step.add_argument("--corners", action="append", metavar="УГЛЫ", help=CORNERS_HELP)
    add_board_flags(step)

    photos = commands.add_parser("read-photos", help="прочитать фото доски без видео и речи")
    photos.add_argument("folder", type=Path, metavar="ПАПКА")
    photos.add_argument("--subject", required=True, choices=SUBJECTS, help="предмет")
    add_board_flags(photos)
    return parser


def redact(text: str) -> str:
    if value := os.environ.get(board.KEY_NAME, "").strip():
        text = text.replace(value, "***")
    return text


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config()
        section = config.model_extra.setdefault("board", {})
        if args.mock:
            section["mock"] = True
        if args.limit:
            section["limit"] = args.limit
        if args.command == "read-photos":
            if board.read_photos(config, args.folder, args.subject):
                return 1
        elif args.command == "run":
            folder = pipeline.run_pipeline(
                config,
                args.video,
                args.subject,
                external=args.audio,
                out=args.out,
                from_step=args.from_step,
                force=args.force,
                corners=args.corners,
            )
            print(f"Готово: {folder}")
        else:
            pipeline.run_single(config, args.step, args.lecture_dir, args.corners)
    except LectureError as error:
        print(f"Ошибка: {redact(str(error))}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Прервано.", file=sys.stderr)
        return 130
    except OSError as error:
        print(f"Ошибка доступа к файлу: {redact(str(error))}", file=sys.stderr)
        return 1
    except Exception as error:
        detail = redact(f"{type(error).__name__}: {error}")
        print(f"Ошибка: непредвиденный сбой ({detail})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
