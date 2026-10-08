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

    bad += check_turn_note(bot, cfg)
    bad += check_mine_beam(bot, cfg)
    bad += check_speaker_without_discord(bot)

    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


def check_mine_beam(bot, cfg) -> int:
    """На своей речи whisper ищет шире (mine_beam_size), на чужой — как раньше.

    Длинные фразы Дима слышал верно при той же громкости, а «купи слона» превращалось
    в «пишет слона»: коротким репликам не хватает контекста. Моя речь уходит в синтез,
    поэтому здесь платим ~0.1 с за ширину поиска — но ТОЛЬКО здесь, и значение возвращаем.
    """
    import types

    seen = {}

    class FakeTranscriber:
        language = "ja"
        beam_size = 3
        initial_prompt = "わらび、デッドロック。"

        def transcribe(self, **kw):
            seen["beam"] = self.beam_size
            seen["prompt"] = self.initial_prompt
            seen["lang"] = self.language
            return None            # дальше _process_mine выходит сам, этого хватает

    vt = bot.VoiceTranslator.__new__(bot.VoiceTranslator)
    vt.cfg = cfg
    vt._transcriber = FakeTranscriber()
    vt.debug = False
    vt._on_debug = lambda *a: None
    vt._on_status = lambda *a: None
    seg = types.SimpleNamespace(audio=np.zeros(1600, dtype=np.float32), start_time=0.0, end_time=1.0)
    vt._process_mine(types.SimpleNamespace(segment=seg, lang="ru", name="я", user_id=bot.LOCAL_ME_ID))

    ok_wide = seen.get("beam") == cfg.discord.mine_beam_size
    ok_back = vt._transcriber.beam_size == 3
    ok_prompt = seen.get("prompt") is None and seen.get("lang") == "ru"
    print(f"{'OK  ' if ok_wide else 'FAIL'} своя речь: beam={seen.get('beam')} (ждём {cfg.discord.mine_beam_size})")
    print(f"{'OK  ' if ok_back else 'FAIL'} после фразы beam вернулся к {vt._transcriber.beam_size} (ждём 3)")
    print(f"{'OK  ' if ok_prompt else 'FAIL'} японская подсказка снята, язык ru")
    return (not ok_wide) + (not ok_back) + (not ok_prompt)


def check_turn_note(bot, cfg) -> int:
    """В строке лога метрики Smart Turn показываем только тому потоку, где детектор есть.

    Иначе у собеседника печаталось эхо последнего прогона на моей речи — одинаковые
    «p=0.91 44мс» у каждой чужой реплики, как будто детектор режет и его тоже.
    """
    import types

    vt = bot.VoiceTranslator.__new__(bot.VoiceTranslator)
    vt._turn = types.SimpleNamespace(calls=7, last_prob=0.91, last_ms=44.0)
    detector = object()
    mine = types.SimpleNamespace(name="я", vad=types.SimpleNamespace(turn_detector=detector, turn_cuts=3))
    peer = types.SimpleNamespace(name="собеседник", vad=types.SimpleNamespace(turn_detector=None, turn_cuts=0))

    note_mine, note_peer = vt._turn_note(mine), vt._turn_note(peer)
    ok_mine = "smart-turn" in note_mine and "досрочно 3" in note_mine
    ok_peer = note_peer == ""
    print(f"{'OK  ' if ok_mine else 'FAIL'} моя речь: метрики детектора в строке ({note_mine.strip(', ') or 'пусто'})")
    print(f"{'OK  ' if ok_peer else 'FAIL'} собеседник: строка без smart-turn"
          + ("" if ok_peer else f" — но напечаталось «{note_peer}»"))
    return (not ok_mine) + (not ok_peer)


def check_speaker_without_discord(bot) -> int:
    """Поток озвучки обязан жить без discord.py.

    08.10 он решал про импорт на старте, по play_local. Но start() поднимает поток ДО того,
    как run_local назначит play_local, — локальный режим выглядел как режим бота, поток падал
    на ModuleNotFoundError и голос молчал при живом переводе в логе.
    """
    import queue
    import threading

    saved = sys.modules.get("discord", "absent")
    sys.modules["discord"] = None              # None в sys.modules = «пакета нет», import падает
    try:
        vt = bot.VoiceTranslator.__new__(bot.VoiceTranslator)
        vt._stop = threading.Event()
        vt._speak_q = queue.Queue()
        vt._tts = None
        vt.debug = True
        vt.play_local = None                   # как на старте потока: run_local ещё не отработал
        vt.get_vc = lambda: None
        said = []
        vt._on_status = said.append
        vt._on_debug = said.append
        played = []

        def speak_later():
            vt.play_local = played.append      # run_local назначает устройство после start()
            vt._speak_q.put(b"\x00" * 1920)
            vt._speak_q.put(None)

        threading.Timer(0.05, speak_later).start()
        t = threading.Thread(target=vt._speaker, daemon=True)
        t.start()
        t.join(timeout=5.0)

        crashed = [s for s in said if "ОЗВУЧКА ОСТАНОВИЛАСЬ" in str(s)]
        ok_alive = not crashed and not t.is_alive()
        print(f"{'OK  ' if ok_alive else 'FAIL'} озвучка без discord.py: "
              + (f"упала — {crashed[0]}" if crashed else "поток дожил до конца очереди"))
        ok_played = len(played) == 1
        print(f"{'OK  ' if ok_played else 'FAIL'} звук ушёл в устройство: {len(played)} фрагм. (ждём 1)")
        return (not ok_alive) + (not ok_played)
    finally:
        if saved == "absent":
            sys.modules.pop("discord", None)
        else:
            sys.modules["discord"] = saved


if __name__ == "__main__":
    raise SystemExit(main())
