"""Вывод результатов: консоль (rich) + JSON-файл."""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from .diarizer import SpeakerSegment


# Цвета для спикеров в консоли
SPEAKER_COLORS = [
    "cyan", "green", "yellow", "magenta", "blue",
    "red", "bright_cyan", "bright_green", "bright_yellow", "bright_magenta",
]


class SessionOutput:
    """Управляет выводом сессии: JSON-файл + консоль."""

    def __init__(self, output_dir: str = "./sessions",
                 filename_template: str = "session_%Y%m%d_%H%M%S.json",
                 console: bool = True, rich_console: bool = True):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.filename = datetime.now().strftime(filename_template)
        self.filepath = self.output_dir / self.filename
        self.use_console = console
        self.use_rich = rich_console

        self._segments: list[dict] = []
        self._markers: list[dict] = []
        # Пишут несколько потоков: фразы — рабочий, маркер и финал — окно. Запись файла — под замком
        self._lock = threading.Lock()
        # Дополнительные поля верхнего уровня JSON, например "stats" — итоги сессии (session_stats.py)
        self.meta: dict = {}
        self._rich_console = None
        self._speaker_colors: dict[str, str] = {}
        self._start_time = datetime.now()

        if self.use_rich and self.use_console:
            try:
                from rich.console import Console
                self._rich_console = Console()
            except ImportError:
                self.use_rich = False

    def add_segment(self, segment: SpeakerSegment) -> None:
        """Добавляет сегмент в вывод."""
        entry = {
            "speaker": segment.speaker,
            "text": segment.text,
            "start": round(segment.start_time, 2),
            "end": round(segment.end_time, 2),
            "language": segment.language,
            "confidence": round(segment.confidence, 3),
        }
        if segment.source:
            entry["source"] = segment.source
        if segment.translation:
            entry["translation"] = segment.translation

        # Консольный вывод
        if self.use_console:
            self._print_segment(segment)

        # Обновляем JSON-файл (append-style, перезаписываем весь файл для валидности)
        with self._lock:
            self._segments.append(entry)
            self._save_json()

    def add_marker(self, time_seconds: float, label: str = "") -> None:
        """Добавляет маркер (важный момент) в сессию."""
        marker = {
            "type": "marker",
            "time": round(time_seconds, 2),
            "time_formatted": self._format_time(time_seconds),
            "label": label,
        }
        with self._lock:
            self._markers.append(marker)
            self._save_json()

    def _print_segment(self, seg: SpeakerSegment) -> None:
        """Печатает сегмент в консоль."""
        ts = self._format_time(seg.start_time)
        source_tag = f" [{seg.source}]" if seg.source else ""
        label = f"[{ts}]{source_tag} {seg.speaker}"

        if self.use_rich and self._rich_console:
            color = self._get_speaker_color(seg.speaker)
            source_part = f"[dim white]{source_tag}[/dim white]" if seg.source else ""
            head = f"[bold {color}][{ts}]{source_part} {seg.speaker}[/bold {color}]"
            if seg.translation:
                # Перевод — главное, оригинал тусклым для сверки/учёбы
                self._rich_console.print(f"{head}: [bold white]{seg.translation}[/bold white]")
                self._rich_console.print(f"        [dim]{seg.text}[/dim]")
            else:
                self._rich_console.print(f"{head}: {seg.text}")
        else:
            if seg.translation:
                print(f"{label}: {seg.translation}\n        {seg.text}")
            else:
                print(f"{label}: {seg.text}")

    def _get_speaker_color(self, speaker: str) -> str:
        if speaker not in self._speaker_colors:
            idx = len(self._speaker_colors) % len(SPEAKER_COLORS)
            self._speaker_colors[speaker] = SPEAKER_COLORS[idx]
        return self._speaker_colors[speaker]

    def _format_time(self, seconds: float) -> str:
        """Форматирует секунды в MM:SS."""
        m, s = divmod(int(seconds), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    def _save_json(self) -> None:
        """Сохраняет все сегменты в JSON. Зовётся под self._lock.

        Пишем во временный файл и подменяем им старый: на диске всегда целая версия. Раньше open("w")
        сначала обрезал файл, и одновременная запись фразы и Стопа оставляла битый JSON (28.10: 8 из 20
        совпадений), а падение посреди записи — обрезок.
        """
        data = {
            "session_start": self._start_time.isoformat(),
            "segments_count": len(self._segments),
            "markers_count": len(self._markers),
            "segments": self._segments,
            "markers": self._markers,
        }
        data.update(self.meta)
        tmp = self.filepath.with_name(self.filepath.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        for _ in range(5):
            try:
                os.replace(tmp, self.filepath)
                return
            except PermissionError:
                time.sleep(0.05)        # Windows: файл на миг открыл антивирус или редактор
        # Так и не подменился — пишем прямо в него: под замком гонки нет, а сессию не теряем
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def finalize(self) -> str:
        """Финализирует сессию, возвращает путь к JSON."""
        with self._lock:
            self._save_json()
        return str(self.filepath)

    @property
    def segment_count(self) -> int:
        return len(self._segments)
