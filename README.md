# lecture

Видео лекции превращается в конспект. Сейчас готов стейдж 1: подготовка и звук настоящие,
расшифровка, кадры, чтение доски и сборка пока заглушки. План: `docs/PLAN.md`, `docs/STAGES.md`.

## Установка

Нужны [uv](https://docs.astral.sh/uv/) и ffmpeg (`brew install ffmpeg`).

```sh
uv sync
```

## Ключ

Шаг чтения доски ходит в [polza.ai](https://polza.ai), нужен ключ:

```sh
cp .env.example .env   # впишите POLZA_API_KEY
```

Файл `.env` не попадает в git. Без ключа шаг останавливается; флаг `--mock` заменяет чтение
заглушкой.

## Запуск

```sh
uv run lecture run lecture.mp4 --subject algo
uv run lecture run lecture.mp4 --subject dm --audio recorder.m4a --out /Volumes/SSD/lectures
uv run lecture step audio output/lecture
```

- `--corners "x1,y1 x2,y2 x3,y3 x4,y4"`: углы доски без окна (левый верх, правый верх, правый низ,
  левый низ); для нескольких досок повторите флаг. Без него откроется окно: 4 клика на доску,
  Enter завершает, Backspace отменяет, Esc выходит.
- `--from ШАГ`: пересчитать шаг и все следующие; `--force`: все шаги.
- Шаги: `region`, `audio`, `speech`, `frames`, `board`, `assemble`.

Готовые шаги при повторном запуске пропускаются. Корень результатов задаётся `output_root`
в `config.toml`.

## Отдельная запись звука

Сдвиг ищется по началу и концу видео. В `sync.json`:
`время_в_записи = offset + (1 + drift) * время_видео`. Если уверенности не хватает,
берётся звук видео и выводится предупреждение.

## Тесты

```sh
uv run pytest -q
```
