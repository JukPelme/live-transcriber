"""Экспорт сессии из JSON в читаемые форматы (TXT, SRT)."""

from __future__ import annotations

import json
from pathlib import Path


def load_session(json_path: str) -> dict:
    """Загружает JSON-сессию."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_time(seconds: float) -> str:
    """Секунды -> HH:MM:SS."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_srt_time(seconds: float) -> str:
    """Секунды -> HH:MM:SS,mmm (SRT формат)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def export_txt(json_path: str, output_path: str | None = None) -> str:
    """Экспорт в читаемый текстовый файл.

    Формат:
    [00:05] SPEAKER_01: Текст высказывания...
    [00:12] SPEAKER_02: Ответ другого спикера...

    --- МАРКЕР [03:45] ---
    """
    data = load_session(json_path)
    lines = []

    # Заголовок
    lines.append(f"Сессия: {data.get('session_start', 'unknown')}")
    lines.append(f"Сегментов: {data.get('segments_count', 0)}")
    lines.append("")
    lines.append("=" * 60)
    lines.append("")

    # Собираем сегменты и маркеры в единую временную линию
    events = []

    for seg in data.get("segments", []):
        events.append(("segment", seg.get("start", 0), seg))

    for marker in data.get("markers", []):
        events.append(("marker", marker.get("time", 0), marker))

    events.sort(key=lambda x: x[1])

    for event_type, _, item in events:
        if event_type == "segment":
            ts = format_time(item["start"])
            speaker = item["speaker"]
            text = item["text"]
            tr = item.get("translation")
            if tr:
                lines.append(f"[{ts}] {speaker}: {tr}")
                lines.append(f"        {text}")
            else:
                lines.append(f"[{ts}] {speaker}: {text}")
        elif event_type == "marker":
            ts = format_time(item["time"])
            label = item.get("label", "")
            if label:
                lines.append(f"\n--- МАРКЕР [{ts}] {label} ---\n")
            else:
                lines.append(f"\n--- МАРКЕР [{ts}] ---\n")

    lines.append("")
    lines.append("=" * 60)

    text = "\n".join(lines)

    if output_path is None:
        output_path = str(Path(json_path).with_suffix(".txt"))

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    return output_path


def export_srt(json_path: str, output_path: str | None = None,
               with_original: bool = False) -> str:
    """Экспорт в SRT (субтитры). Можно открыть в видеоплеере.

    Если у сегментов есть перевод — в субтитры идёт он; оригинал добавляется
    второй строкой курсивом только при with_original=True.
    """
    data = load_session(json_path)

    lines = []
    for i, seg in enumerate(data.get("segments", []), 1):
        start = format_srt_time(seg.get("start", 0))
        end = format_srt_time(seg.get("end", 0))
        speaker = seg.get("speaker", "")
        text = seg.get("text", "")
        tr = seg.get("translation")
        body = f"[{speaker}] {tr}" if tr else f"[{speaker}] {text}"
        if tr and with_original:
            body += f"\n<i>{text}</i>"
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(body)
        lines.append("")

    srt_text = "\n".join(lines)

    if output_path is None:
        output_path = str(Path(json_path).with_suffix(".srt"))

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(srt_text)

    return output_path


def export_all(json_path: str) -> dict[str, str]:
    """Экспортирует сессию во все форматы."""
    return {
        "txt": export_txt(json_path),
        "srt": export_srt(json_path),
    }
