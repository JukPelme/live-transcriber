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


class FakeVT:
    """Переводчик для run_local: всё, что тот трогает, плюс отметка остановки."""

    def __init__(self, events):
        self.events, self.debug, self.stopped = events, False, 0
        self.play_local = self.player = None
        self.stats = types.SimpleNamespace(setup={})
        self.said = []

    def _on_status(self, m):
        self.said.append(m)
    def _on_debug(self, m): pass
    def feed(self, *a, **k): pass
    def say(self, text): pass

    def stream_for(self, user_id, name, lang=None):
        self.events.append(f"готов поток «{name}»")

    def stop(self):
        self.stopped += 1
        self.events.append("переводчик остановлен")


def fake_devices(events):
    """Устройства Voicemeeter: имя BROKEN не открывается, как микрофон с устаревшим именем."""
    import live_transcriber.local_audio as la

    class Cap:
        def __init__(self, device, on_audio, gain=1.0, auto_gain=False, **kw):
            self.device_name, self.gain, self.auto_gain, self.blocks = device, gain, auto_gain, 1
            self.last_sound = time.monotonic()          # звука с открытия не было: одни нули

        def start(self):
            if self.device_name == "BROKEN":
                raise RuntimeError("устройство записи «BROKEN» не найдено")
            events.append(f"открыт {self.device_name}")

        def stop(self):
            events.append(f"закрыт {self.device_name}")

        def take_peak(self):
            return -30.0

    class Player:
        def __init__(self, device, volume=1.0, target_db=-3.0):
            self.device_name = device

        def start(self):
            events.append("открыт выход")

        def stop(self):
            events.append("закрыт выход")

        def play(self, pcm):
            pass

    la.InputCapture, la.OutputPlayer = Cap, Player


def local_cfg(mic: str):
    cfg = load_config(str(ROOT / "config-discord.yaml"))
    d = cfg.discord
    d.speak, d.local_discord_in, d.local_mic_in, d.local_tts_out = True, "Voicemeeter Out B2", mic, "Voicemeeter In 1"
    return cfg


def check_run_local_broken_mic() -> int:
    """Микрофон не открылся: уже открытые выход и звук Discord закрыты, переводчик остановлен."""
    events = []
    fake_devices(events)
    vt = FakeVT(events)
    try:
        bot.run_local(local_cfg("BROKEN"), vt, stop=threading.Event())
        raised = False
    except RuntimeError:
        raised = True
    closed = {"закрыт выход", "закрыт Voicemeeter Out B2"} <= set(events)
    return ok(raised and closed and vt.stopped == 1,
              f"микрофон не открылся: ошибка наверх, открытое закрыто, переводчик остановлен ({events})")


def check_run_local_order() -> int:
    """Обычный Стоп: сначала входы, потом переводчик (доиграть фразу), и только потом выход."""
    events = []
    fake_devices(events)
    vt = FakeVT(events)
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    bot.run_local(local_cfg("Voicemeeter Out B1"), vt, stop=stop)
    tail = events[-4:]
    want = ["закрыт Voicemeeter Out B1", "закрыт Voicemeeter Out B2", "переводчик остановлен", "закрыт выход"]
    return ok(tail == want, f"порядок на Стопе: {tail}")


def check_run_local_streams_first() -> int:
    """Детектор речи для собеседника и микрофона готов ДО открытия устройств. Раньше он грузился при первом
    звуке — в потоке приёма звука и под замком переводчика: медленная загрузка (а с GitHub без ответа —
    вечная) останавливала приём звука и вешала Стоп."""
    events = []
    fake_devices(events)
    vt = FakeVT(events)
    stop = threading.Event()
    stop.set()
    bot.run_local(local_cfg("Voicemeeter Out B1"), vt, stop=stop)
    def at(name):
        return events.index(name) if name in events else 10 ** 6
    peer_ok = at("готов поток «собеседник»") < at("открыт Voicemeeter Out B2")
    mine_ok = at("готов поток «я»") < at("открыт Voicemeeter Out B1")
    return ok(peer_ok and mine_ok, f"потоки собеседника и микрофона готовы до открытия устройств ({events[:6]})")


def check_run_local_devices_in_setup() -> int:
    """В итогах сессии — с каких устройств слушали Discord и микрофон и куда шёл клон. 06.11 Voicemeeter был
    выключен, и по файлу этого было не понять."""
    events = []
    fake_devices(events)
    vt = FakeVT(events)
    stop = threading.Event()
    stop.set()
    bot.run_local(local_cfg("HyperX"), vt, stop=stop)
    want = {"звук Discord": "Voicemeeter Out B2", "микрофон": "HyperX", "клон в": "Voicemeeter In 1"}
    got = {k: vt.stats.setup.get(k) for k in want}
    return ok(got == want, f"устройства в итогах сессии: {got}")


def check_voicemeeter() -> int:
    """Voicemeeter не запущен — окно говорит это при Старте. 06.11 Дима забыл его включить: из Discord шли
    одни нули, и окно молчало."""
    bad = 0
    tasklist = ('"System Idle Process","0","Services","0","8 K"\n"voicemeeterpro.exe","4312","Console","1","45 120 K"\n'
                '"python.exe","7788","Console","1","1 200 000 K"\n')
    bad += ok(bot.voicemeeter_in(tasklist) and bot.voicemeeter_in('"voicemeeter8x64.exe","1","C","1","9 K"')
              and not bot.voicemeeter_in('"python.exe","1","C","1","9 K"\n"Discord.exe","2","C","1","9 K"'),
              "по списку процессов: Banana и Potato — запущен, без них — нет")
    saved = bot.voicemeeter_running
    try:
        for state in (False, True, None):
            events = []
            fake_devices(events)
            vt = FakeVT(events)
            bot.voicemeeter_running = lambda s=state: s
            stop = threading.Event()
            stop.set()
            bot.run_local(local_cfg("HyperX"), vt, stop=stop)
            warned = any("Voicemeeter не запущен" in str(m) for m in vt.said)
            bad += ok(warned == (state is False),
                      f"Voicemeeter {'выключен' if state is False else 'запущен' if state else 'не узнать'}: "
                      f"предупреждение {'есть' if warned else 'нет'}")
    finally:
        bot.voicemeeter_running = saved
    return bad


def check_zeros() -> int:
    """Из Discord долго идут одни нули — одна строка в лог: если в канале говорят, звук не доходит."""
    import live_transcriber.local_audio as la
    bad = 0
    saved = bot.ZEROS_WARN_S, bot.voicemeeter_running
    bot.ZEROS_WARN_S, bot.voicemeeter_running = 0.8, (lambda: True)
    try:
        for sound in (False, True):
            events = []
            fake_devices(events)
            if sound:                                   # звук идёт всё время
                class Loud(la.InputCapture):
                    last_sound = property(lambda self: time.monotonic(), lambda self, v: None)
                la.InputCapture = Loud
            vt = FakeVT(events)
            stop = threading.Event()
            threading.Timer(1.8, stop.set).start()
            bot.run_local(local_cfg("HyperX"), vt, stop=stop)
            n = sum("одни нули" in str(m) for m in vt.said)
            bad += ok(n == (0 if sound else 1),
                      f"{'звук идёт' if sound else 'одни нули'}: предупреждений {n} (ждём {0 if sound else 1})")
    finally:
        bot.ZEROS_WARN_S, bot.voicemeeter_running = saved
    return bad


def check_window_start_failure() -> int:
    """Окно Discord: Старт, устройство не открылось — переводчик остановлен, а не брошен в памяти."""
    try:
        import tkinter
        tkinter.Tk().destroy()
    except Exception as e:  # noqa: BLE001  (нет экрана)
        print(f"SKIP окно Discord: tkinter без экрана ({e})")
        return 0
    import os
    import shutil
    import tempfile
    work = Path(tempfile.mkdtemp())
    for f in ROOT.glob("config*.yaml"):
        shutil.copy(f, work)
    shutil.copytree(ROOT / "glossaries", work / "glossaries")
    os.chdir(work)
    from live_transcriber.app_discord import DiscordApp
    made = []

    class VT(FakeVT):
        def __init__(self, cfg, **kw):
            super().__init__([])
            made.append(self)

        def start(self):
            pass

    def broken_run_local(cfg, vt, stop=None):
        raise RuntimeError("устройство записи «Voicemeeter Aux Output» не найдено")

    bot.VoiceTranslator, bot.run_local = VT, broken_run_local
    app = DiscordApp()
    app.v_overlay.set(False)
    app._on_start()
    t0 = time.time()
    while time.time() - t0 < 10 and (not made or app.running or app.starting):
        app.root.update()
        time.sleep(0.05)
    for _ in range(5):
        app.root.update()
    stopped = bool(made) and made[0].stopped == 1
    idle = not app.running and not app.starting
    # Окно не держит старый переводчик до следующего Старта (память, 01.11)
    forgot = app._vt is None
    app.root.destroy()
    return ok(stopped and idle and forgot,
              f"Старт упал на устройстве: переводчик остановлен ({made[0].stopped if made else '—'} раз), "
              f"окно его забыло ({forgot}) и снова готово к Старту")


def main() -> int:
    bad = check_dead_speaker() + check_two_callers() + check_waits_for_voice()
    bad += check_run_local_broken_mic() + check_run_local_order() + check_run_local_streams_first()
    bad += check_run_local_devices_in_setup() + check_voicemeeter() + check_zeros()
    bad += check_window_start_failure()
    print(f"\n{'ВСЁ OK' if not bad else f'ПРОВАЛОВ: {bad}'}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
