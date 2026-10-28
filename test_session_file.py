"""Тест файла сессии (sessions/*.json): на диске всегда целый JSON.

Зачем. Ревью 28.10: файл писали без замка и не атомарно — open("w") сначала обрезает, потом пишет.
Последняя фраза (рабочий поток) и Стоп/маркер (окно) пишут его одновременно, и в 8 случаях из 20
файл оставался битым. Это тот самый discord_*.json / stream_*.json, по которому разбираем сессии.
Упади программа посреди записи — от файла оставался обрезок.

Запуск: python test_session_file.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import live_transcriber.output as output  # noqa: E402
from live_transcriber.diarizer import SpeakerSegment  # noqa: E402
from live_transcriber.output import SessionOutput  # noqa: E402


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


def long_session() -> SessionOutput:
    """Сессия на пару часов: 300 реплик, файл ~150 КБ — запись занимает заметное время."""
    out = SessionOutput(output_dir=tempfile.mkdtemp(), console=False, rich_console=False)
    for i in range(300):
        out.add_segment(SpeakerSegment(text="テスト" * 20, speaker="Stream", start_time=i, end_time=i + 1,
                                       language="ja", confidence=-0.3, translation="проверка " * 10))
    return out


def readable(path) -> bool:
    try:
        json.loads(Path(path).read_text(encoding="utf-8"))
        return True
    except Exception:  # noqa: BLE001
        return False


def check_last_phrase_and_stop() -> int:
    """Последняя фраза и Стоп в один момент — файл целый, и в нём итоги."""
    broken = 0
    for _ in range(20):
        out = long_session()
        last = SpeakerSegment(text="последняя", speaker="Stream", start_time=400.0, end_time=401.0,
                              language="ja", confidence=-0.2, translation="последняя")
        go = threading.Event()

        def worker():
            go.wait()
            out.add_segment(last)

        def window():
            go.wait()
            out.meta["stats"] = {"peer": {"phrases": 301}}
            out.finalize()

        ts = [threading.Thread(target=worker), threading.Thread(target=window)]
        for t in ts:
            t.start()
        go.set()
        for t in ts:
            t.join()
        if not readable(out.filepath):
            broken += 1
    return ok(broken == 0, f"последняя фраза и Стоп одновременно: битых файлов {broken} из 20")


def check_crash_mid_write() -> int:
    """Запись оборвалась посередине — на диске остаётся прошлая целая версия, а не обрезок."""
    out = long_session()
    real_dump = json.dump

    def dump_and_die(obj, fp, **kw):
        fp.write('{"session_start": "оборвано')
        raise OSError("диск отвалился посреди записи")

    output.json.dump = dump_and_die
    try:
        out.add_segment(SpeakerSegment(text="не дописана", speaker="Stream", start_time=999.0, end_time=1000.0,
                                       language="ja", confidence=-0.2))
    except OSError:
        pass
    finally:
        output.json.dump = real_dump
    data = json.loads(Path(out.filepath).read_text(encoding="utf-8")) if readable(out.filepath) else {}
    return ok(data.get("segments_count") == 300,
              f"запись оборвалась: на диске целый файл с {data.get('segments_count')} фразами из 300 прежних")


def main() -> int:
    bad = check_last_phrase_and_stop() + check_crash_mid_write()
    print(f"\n{'ВСЁ OK' if not bad else f'ПРОВАЛОВ: {bad}'}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
