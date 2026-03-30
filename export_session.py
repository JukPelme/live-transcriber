#!/usr/bin/env python3
"""Экспорт сессии в TXT/SRT.

Использование:
    python export_session.py sessions/session_20260330_215235.json
    python export_session.py sessions/session_20260330_215235.json --format txt
    python export_session.py sessions/session_20260330_215235.json --format srt
    python export_session.py sessions/session_20260330_215235.json --format all
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from live_transcriber.export import export_txt, export_srt, export_all


def main():
    parser = argparse.ArgumentParser(description="Export session to TXT/SRT")
    parser.add_argument("json_file", help="Путь к JSON-файлу сессии")
    parser.add_argument("--format", choices=["txt", "srt", "all"], default="all",
                        help="Формат экспорта (default: all)")
    parser.add_argument("-o", "--output", default=None, help="Путь к выходному файлу")
    args = parser.parse_args()

    if not Path(args.json_file).exists():
        print(f"Файл не найден: {args.json_file}")
        sys.exit(1)

    if args.format == "txt":
        path = export_txt(args.json_file, args.output)
        print(f"Экспортировано: {path}")
    elif args.format == "srt":
        path = export_srt(args.json_file, args.output)
        print(f"Экспортировано: {path}")
    else:
        paths = export_all(args.json_file)
        for fmt, path in paths.items():
            print(f"  {fmt}: {path}")


if __name__ == "__main__":
    main()
