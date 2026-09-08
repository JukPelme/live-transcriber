"""CLI точка входа."""

from __future__ import annotations

# Подавляем warnings ДО импорта torch/pyannote
import warnings
import os
warnings.filterwarnings("ignore", message=".*torchcodec.*")
warnings.filterwarnings("ignore", message=".*Redirecting import.*")
warnings.filterwarnings("ignore", message=".*ModelCheckpoint.*")
warnings.filterwarnings("ignore", message=".*upgrade_checkpoint.*")
warnings.filterwarnings("ignore", message=".*task-dependent loss.*")
warnings.filterwarnings("ignore", message=".*Found keys that are not.*")
warnings.filterwarnings("ignore", message=".*triton not found.*")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")

import argparse
import sys
from pathlib import Path

from .config import load_config
from .pipeline import Pipeline
from .audio_capture import list_devices


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live Transcriber — realtime transcription with speaker diarization",
    )
    parser.add_argument(
        "-c", "--config",
        default="config.yaml",
        help="Путь к конфигурационному файлу (default: config.yaml)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Показать доступные аудиоустройства и выйти",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Имя аудиоустройства (подстрока для поиска)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Модель Whisper (tiny/base/small/medium/large-v3)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Язык транскрибации (ru/en/auto)",
    )
    parser.add_argument(
        "--translate",
        type=str,
        default=None,
        metavar="SRC:TGT",
        help="Включить перевод, например ja:ru (NLLB-200). Переопределяет config",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Показывать субтитры оверлеем поверх всех окон",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Выключить оверлей, даже если включён в config",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Показывать уровень аудио и диагностику VAD",
    )
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        metavar="JSON_FILE",
        help="Экспортировать JSON-сессию в TXT и SRT",
    )

    args = parser.parse_args()

    # Экспорт
    if args.export:
        from .export import export_all
        paths = export_all(args.export)
        for fmt, path in paths.items():
            print(f"  {fmt}: {path}")
        sys.exit(0)

    # Список устройств
    if args.list_devices:
        devices = list_devices()
        if not devices:
            print("Входные аудиоустройства не найдены.")
            sys.exit(1)
        print("\nДоступные входные аудиоустройства:")
        for d in devices:
            print(f"  [{d['index']}] {d['name']}  (channels={d['channels']}, sr={int(d['default_sr'])})")
        sys.exit(0)

    # Загрузка конфига
    config = load_config(args.config)

    # CLI-аргументы переопределяют конфиг
    if args.device:
        config.audio.device = args.device
    if args.model:
        config.transcription.model = args.model
    if args.language:
        config.transcription.language = args.language
    if args.translate:
        src, _, tgt = args.translate.partition(":")
        if not src or not tgt:
            print("--translate ждёт формат SRC:TGT, например ja:ru", file=sys.stderr)
            sys.exit(2)
        config.translation.enabled = True
        config.translation.src_lang = src
        config.translation.tgt_lang = tgt
        # Whisper должен слушать язык источника, иначе переводить нечего
        if config.transcription.language != src:
            config.transcription.language = src
    if args.overlay:
        config.overlay.enabled = True
    if args.no_overlay:
        config.overlay.enabled = False

    # Запуск
    print("=" * 60)
    print("  Live Transcriber v0.2.0")
    print("=" * 60)
    print(f"  Модель:  {config.transcription.model}")
    print(f"  Язык:    {config.transcription.language}")
    print(f"  GPU:     {config.transcription.device}")
    print(f"  VAD:     threshold={config.vad.threshold}, silence={config.vad.silence_s}s")
    if config.translation.enabled:
        print(f"  Перевод: {config.translation.src_lang}→{config.translation.tgt_lang} "
              f"({config.translation.model.split('/')[-1]})")
    print(f"  Оверлей: {'вкл' if config.overlay.enabled else 'выкл'}")
    print("=" * 60)

    pipeline = Pipeline(config, debug=args.debug)
    try:
        pipeline.start()
        pipeline.wait()
    except KeyboardInterrupt:
        pipeline.stop()
    except Exception as e:
        print(f"\nОшибка: {e}", file=sys.stderr)
        pipeline.stop()
        sys.exit(1)


if __name__ == "__main__":
    main()
