"""Тест остановки переводчика Discord: Стоп не виснет, дожидается озвучки и пишет итоги один раз.

Зачем. Ревью 28.10: stop() клал метку в очереди блокирующим put. Поток озвучки по задумке
завершается на любой ошибке («ОЗВУЧКА ОСТАНОВИЛАСЬ»), после этого очередь озвучки забивается до
предела — и Стоп, и закрытие окна висели навсегда. Второй вызов stop() из другого потока
возвращался сразу, пока первый ещё писал файл сессии, а окно после этого закрывалось.

Запуск: python test_stop.py   (torch и faster-whisper подменены заглушками)
"""

from __future__ import annotations

import importlib.machinery
import queue
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).parent


def stub(name: str, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


stub("torch", hub=types.SimpleNamespace(load=lambda *a, **k: (None, None)),
     cuda=types.SimpleNamespace(is_available=lambda: False))
stub("faster_whisper", WhisperModel=object)
sys.path.insert(0, str(ROOT / "src"))

import live_transcriber.discord_bot as bot  # noqa: E402
from live_transcriber.config import load_config  # noqa: E402


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


class FakeOut:
    """Файл сессии: finalize занимает время, как запись большого JSON."""

    def __init__(self):
        self.meta, self.finalized = {}, 0

    def finalize(self):
        time.sleep(0.3)
        self.finalized += 1
        return "discord_test.json"


def new_vt() -> "bot.VoiceTranslator":
    vt = bot.VoiceTranslator(load_config(str(ROOT / "config-discord.yaml")), on_status=lambda m: None,
                             on_debug=lambda m: None)
    vt._output = FakeOut()
    return vt


def stop_in_thread(vt, wait_s: float) -> tuple[bool, list]:
    """stop() в отдельном потоке: вернулся ли за wait_s и что видел в момент возврата."""
    seen = []

    def run():
        vt.stop()
        seen.append(vt._output.finalized)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout=wait_s)
    return not t.is_alive(), seen


def check_dead_speaker() -> int:
    """Поток озвучки упал, очередь озвучки полна (20 фраз) — Стоп всё равно возвращается."""
    vt = new_vt()
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    vt._speaker_thread = dead
    for i in range(vt._speak_q.maxsize):
        vt._speak_q.put_nowait((f"фраза {i}", None))
    done, _ = stop_in_thread(vt, 3.0)
    return ok(done and vt._output.finalized == 1,
              "озвучка упала и очередь озвучки забита: Стоп вернулся и записал итоги")


def check_two_callers() -> int:
    """Стоп из потока окна и из потока переводчика одновременно: оба возвращаются после записи файла."""
    vt = new_vt()
    seen = []

    def run():
        vt.stop()
        seen.append(vt._output.finalized)

    ts = [threading.Thread(target=run, daemon=True) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=5.0)
    return ok(seen == [1, 1] and vt._output.finalized == 1,
              f"два Стопа сразу: файл записан один раз, оба вернулись после записи (видели {seen})")


def check_waits_for_voice() -> int:
    """Стоп ждёт, пока озвучка доиграет фразу: устройство закрывают после него, писать в закрытое нельзя."""
    vt = new_vt()
    played = []

    def play(pcm):
        time.sleep(0.5)
        played.append(len(pcm))

    vt.play_local = play
    vt._speaker_thread = threading.Thread(target=vt._speaker, daemon=True)
    vt._speaker_thread.start()
    vt._speak_q.put(b"\x00" * 19200)
    time.sleep(0.1)                      # фраза уже играет
    done, _ = stop_in_thread(vt, 5.0)
    return ok(done and played == [19200], f"Стоп дождался конца фразы (доиграно {len(played)} из 1)")


def main() -> int:
    bad = check_dead_speaker() + check_two_callers() + check_waits_for_voice()
    print(f"\n{'ВСЁ OK' if not bad else f'ПРОВАЛОВ: {bad}'}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
