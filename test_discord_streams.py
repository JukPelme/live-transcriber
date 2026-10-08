"""Тест: детектор конца фразы живёт только на МОЕЙ речи, чужую не трогает.

Зачем отдельный тест. 08.10 детектор был подключён всем потокам сразу, и на стриме это дало
поток огрызков («Куро-сан…», «Айтем…»): он резал речь на микропаузах, whisper на коротких
тихих кусках досочинял слова из initial_prompt. Проверяем, что такое не вернётся.

Тяжёлые зависимости (torch, tkinter, faster-whisper, discord.py) подменены заглушками.
Запуск: python test_discord_streams.py
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


def stub(name: str, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


class FakeVAD:
    """Запоминает, с каким детектором её создали."""
    made = []

    def __init__(self, **kw):
        FakeVAD.made.append(kw)

    def process_frame(self, frame):
        return None

    def flush(self):
        return None


def load_discord_bot():
    stub("torch",
         hub=types.SimpleNamespace(load=lambda *a, **k: (None, None)),
         cuda=types.SimpleNamespace(is_available=lambda: False))
    stub("faster_whisper", WhisperModel=object)
    tk = stub("tkinter", Tk=object, Toplevel=object, Label=object, StringVar=object)
    stub("tkinter.font")
    tk.font = sys.modules["tkinter.font"]
    sys.path.insert(0, str(ROOT / "src"))
    import live_transcriber.vad as vad_mod
    vad_mod.SileroVAD = FakeVAD                 # подменяем до импорта discord_bot
    import live_transcriber.discord_bot as bot
    bot.SileroVAD = FakeVAD
    return bot


def main() -> int:
    bot = load_discord_bot()
    from live_transcriber.config import load_config
    cfg = load_config(str(ROOT / "config-discord.yaml"))
    cfg.discord.my_user_id = 777
    detector = object()
    bad = 0

    cases = [
        ("моя речь (локальный микрофон)", bot.LOCAL_ME_ID, True),
        ("моя речь (по discord id)", 777, True),
        ("собеседник", 12345, False),
        ("звук Discord в локальном режиме", bot.LOCAL_PEER_ID, False),
    ]
    for title, uid, want_detector in cases:
        FakeVAD.made.clear()
        bot._UserStream(cfg, uid, "кто-то", "ja", turn_detector=detector)
        got = FakeVAD.made[-1].get("turn_detector")
        ok = (got is detector) if want_detector else (got is None)
        print(f"{'OK  ' if ok else 'FAIL'} {title}: детектор {'передан' if got else 'не передан'}"
              f" (ждём {'передан' if want_detector else 'не передан'})")
        bad += not ok

    # Пауза своей речи должна остаться длиннее — детектор её укорачивает, но страховка нужна
    FakeVAD.made.clear()
    bot._UserStream(cfg, bot.LOCAL_ME_ID, "я", "ru", turn_detector=detector)
    mine_silence = FakeVAD.made[-1]["silence_s"]
    bot._UserStream(cfg, 12345, "она", "ja", turn_detector=detector)
    other_silence = FakeVAD.made[-1]["silence_s"]
    ok = mine_silence > other_silence
    print(f"{'OK  ' if ok else 'FAIL'} пауза: своя {mine_silence}с против чужой {other_silence}с")
    bad += not ok

    # Стримовый пресет детектор вообще не включает
    stream_cfg = load_config(str(ROOT / "config-stream.yaml"))
    ok = stream_cfg.vad.turn_detection is False
    print(f"{'OK  ' if ok else 'FAIL'} config-stream.yaml: turn_detection={stream_cfg.vad.turn_detection}")
    bad += not ok

    ok = cfg.vad.turn_detection is True
    print(f"{'OK  ' if ok else 'FAIL'} config-discord.yaml: turn_detection={cfg.vad.turn_detection}")
    bad += not ok

    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
