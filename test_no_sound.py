"""Тест: окно стрима говорит, что звук не приходит, вместо вечного «ждём речь…».

Зачем. 06.11 параллельно с окном Discord окно стрима не переводило, пока всё не перезапустили, и по
логу было не понять почему: строка «Сейчас» одинаково пишет «ждём речь…», и когда стример молчит, и
когда звук до окна не доходит вовсе. Теперь в строке «Сейчас» — «звука нет N с · устройство …», а после
двух минут — одна строка в лог (она же уходит в logs/). Захват звука, который сам остановился
(устройство пропало), — отдельная строка: «нажми Стоп и Старт».

Запуск: xvfb-run python test_no_sound.py   (последняя проверка строит настоящее окно)
"""

from __future__ import annotations

import importlib.machinery
import os
import shutil
import sys
import tempfile
import time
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


stub("torch", hub=types.SimpleNamespace(load=lambda *a, **k: (None, None)),
     cuda=types.SimpleNamespace(is_available=lambda: False))
stub("faster_whisper", WhisperModel=object)
sys.path.insert(0, str(ROOT / "src"))

import live_transcriber.pipeline as pl  # noqa: E402
from live_transcriber.config import load_config  # noqa: E402


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


class Cap:
    def __init__(self, on_audio=None, **kw):
        self.device_name, self.alive = "Наушники (HyperX Cloud) [Loopback]", True

    def start(self):
        pass

    def stop(self):
        pass


class ASR:
    def load(self):
        pass


def started_pipeline():
    saved = pl.AudioCapture, pl.make_transcriber, pl.SileroVAD
    pl.AudioCapture, pl.make_transcriber = Cap, (lambda c: ASR())
    pl.SileroVAD = lambda **kw: types.SimpleNamespace(short_dropped_s=0.0, short_dropped=0, min_speech_s=0.3)
    try:
        cfg = load_config(str(ROOT / "config-stream.yaml"))
        cfg.overlay.enabled = cfg.translation.enabled = cfg.twitch.enabled = cfg.speaker.enabled = False
        cfg.speaker.profile = ""
        cfg.output.dir = tempfile.mkdtemp()
        cfg.output.console = cfg.output.rich_console = False
        p = pl.Pipeline(cfg, keyboard=False, on_status=lambda m: None)
        p.start()
    finally:
        pl.AudioCapture, pl.make_transcriber, pl.SileroVAD = saved
    return p


def check_status() -> int:
    bad = 0
    p = started_pipeline()
    line, warn = p.sound_status()
    bad += ok(line == "" and warn == "", f"только что запустили: про звук ничего ({line!r}, {warn!r})")

    p._last_sound = time.monotonic() - 45
    p._on_audio_frame(np.zeros(480, dtype=np.float32))          # одни нули — это не звук
    line, warn = p.sound_status()
    bad += ok("звука нет 45 с" in line and "HyperX" in line and warn == "",
              f"45 с одних нулей: в строке «Сейчас» — «{line}», в лог пока ничего")

    p._last_sound = time.monotonic() - 130
    line, warn = p.sound_status()
    line2, warn2 = p.sound_status()
    bad += ok("звука нет 2 мин" in line and "HyperX" in warn and "Если стрим играет" in warn and warn2 == "",
              f"2 мин без звука: одна строка в лог — «{warn}», повторно — {warn2!r}")

    p._on_audio_frame(np.full(480, 0.05, dtype=np.float32))     # стример заговорил
    line, warn = p.sound_status()
    bad += ok(line == "" and warn == "", f"звук вернулся — строка чистая ({line!r})")
    p._last_sound = time.monotonic() - 130
    _, warn = p.sound_status()
    bad += ok(warn != "", "новая долгая тишина — снова одна строка в лог")

    p._capture.alive = False
    line, warn = p.sound_status()
    _, warn2 = p.sound_status()
    bad += ok("захват звука остановился" in line and "Стоп и Старт" in warn and warn2 == "",
              f"захват звука умер: «{line}», в лог один раз")
    p._capture.alive = True
    p.stop()
    return bad


def check_capture_alive() -> int:
    """AudioCapture.alive: поток PortAudio сам остановился (устройство пропало) — False."""
    from live_transcriber.audio_capture import AudioCapture
    cap = AudioCapture.__new__(AudioCapture)
    cap._running, cap._stream = True, types.SimpleNamespace(is_active=lambda: True)
    a = cap.alive
    cap._stream = types.SimpleNamespace(is_active=lambda: False)
    b = cap.alive
    cap._stream = None
    c = cap.alive
    return ok((a, b, c) == (True, False, True), f"захват жив / умер / ещё не открыт: {(a, b, c)}")


def check_local_capture() -> int:
    """Окно Discord: блок нулей звуком не считается, блок с сигналом — считается (InputCapture.last_sound,
    по нему run_local предупреждает о нулях из Discord)."""
    from live_transcriber.local_audio import InputCapture
    cap = InputCapture("Voicemeeter Aux Output", on_audio=lambda x: None)
    cap.last_sound = time.monotonic() - 100
    cap._apply_gain(np.zeros(480, dtype=np.float32))
    zeros = time.monotonic() - cap.last_sound
    cap._apply_gain(np.full(480, 0.01, dtype=np.float32))
    voice = time.monotonic() - cap.last_sound
    return ok(zeros > 99 and voice < 1, f"нули — не звук ({zeros:.0f} с без звука), сигнал — звук ({voice:.1f} с)")


def check_window() -> int:
    """Окно стрима раз в 5 с показывает это в строке «Сейчас» и пишет предупреждение в лог."""
    try:
        import tkinter as tk
        tk.Tk().destroy()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP окно: нет экрана ({e})")
        return 0
    work = Path(tempfile.mkdtemp(prefix="nosound_"))
    for f in ROOT.glob("config*.yaml"):
        if not f.name.startswith("config-my"):
            shutil.copy(f, work)
    shutil.copytree(ROOT / "glossaries", work / "glossaries")
    os.chdir(work)
    import live_transcriber.app as appm
    from live_transcriber.session_stats import SessionStats
    app = appm.App()
    app.pipeline = types.SimpleNamespace(stats=SessionStats(),
                                         sound_status=lambda: ("звука нет 2 мин · устройство «HyperX»",
                                                               "ВНИМАНИЕ: 2 мин нет звука"))
    app.running = True
    app._live_tick()
    live = app.lbl_live.cget("text")
    log = app.log.get("1.0", "end")
    bad = ok(live.startswith("Сейчас: звука нет 2 мин") and "ждём речь" in live and "ВНИМАНИЕ: 2 мин нет звука" in log,
             f"окно: «{live}», предупреждение в логе: {'да' if 'ВНИМАНИЕ' in log else 'нет'}")
    if app._live_job is not None:
        app.root.after_cancel(app._live_job)
    app.root.destroy()
    return bad


def main() -> int:
    bad = check_status() + check_capture_alive() + check_local_capture() + check_window()
    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
