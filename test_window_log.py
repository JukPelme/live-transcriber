"""Тест: лог окон пишется ещё и в файл logs/<окно>_<дата>.log, со временем каждой строки.

Зачем. 06.11 неудачный запуск окна стрима не оставил следов: лог окна (вкладка «Перевод») жил только на
экране, файл сессии появляется лишь с первой репликой. Разобрать, что случилось, было не по чему. Теперь
всё, что показывает лог окна, дублируется в файл, и время у строк общее для обоих окон — видно, что в
каком окне шло одновременно.

Запуск: xvfb-run python test_window_log.py   (часть проверок строит настоящие окна)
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

from live_transcriber.window_log import WindowLog  # noqa: E402


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


def at(day: str, hms: str):
    return time.strptime(f"{day} {hms}", "%Y-%m-%d %H:%M:%S")


def check_file() -> int:
    bad = 0
    folder = Path(tempfile.mkdtemp()) / "logs"
    now = {"t": at("2026-11-06", "23:59:58")}
    log = WindowLog(folder, "stream", clock=lambda: now["t"])
    log.write("Старт: large-v3-turbo / ja\n")
    log.write("[00:21] Это слишком ужасно.\n        やばすぎにそれ。\n")
    text = (folder / "stream_2026-11-06.log").read_text(encoding="utf-8") if (folder / "stream_2026-11-06.log").exists() else ""
    bad += ok(text == "23:59:58 Старт: large-v3-turbo / ja\n23:59:58 [00:21] Это слишком ужасно.\n"
                      "23:59:58         やばすぎにそれ。\n",
              f"строки окна в файле дня, у каждой строки время, пустых строк нет:\n{text}")
    now["t"] = at("2026-11-07", "00:00:03")
    log.write("Остановлено")
    bad += ok((folder / "stream_2026-11-07.log").read_text(encoding="utf-8") == "00:00:03 Остановлено\n",
              "после полуночи — новый файл дня")

    blocker = Path(tempfile.mkdtemp()) / "logs"
    blocker.write_text("это файл, а не папка", encoding="utf-8")
    try:
        WindowLog(blocker, "discord").write("строка")
        bad += ok(True, "писать некуда — окно работает дальше, без исключения")
    except Exception as e:  # noqa: BLE001
        bad += ok(False, f"писать некуда — исключение {e!r}")
    return bad


def windows_ready() -> bool:
    try:
        import tkinter as tk
        tk.Tk().destroy()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"SKIP окна: нет экрана ({e})")
        return False


def check_windows() -> int:
    """Оба окна: строка в логе окна — та же строка в своём файле logs/."""
    bad = 0
    work = Path(tempfile.mkdtemp(prefix="wlog_"))
    for f in ROOT.glob("config*.yaml"):
        if not f.name.startswith("config-my"):
            shutil.copy(f, work)
    shutil.copytree(ROOT / "glossaries", work / "glossaries")
    os.chdir(work)
    day = time.strftime("%Y-%m-%d")
    import live_transcriber.app as appm
    import live_transcriber.app_discord as appd

    app = appm.App()                    # папка проекта = текущая (в ней конфиги)
    app._append("Старт: проверка лога окна стрима")
    seg = types.SimpleNamespace(start_time=21.4, text="やばすぎにそれ。", translation="Это слишком ужасно.")
    app._handle_event("segment", seg)
    app.root.update()
    f = work / "logs" / f"stream_{day}.log"
    text = f.read_text(encoding="utf-8") if f.exists() else ""
    bad += ok("Старт: проверка лога окна стрима" in text and "[00:21] Это слишком ужасно." in text
              and "やばすぎにそれ。" in text, f"окно стрима: статус и реплика — в logs/{f.name}:\n{text}")
    app.root.destroy()

    d = appd.DiscordApp()
    d._append("Слушаю Discord с устройства: Voicemeeter Aux Output")
    d.root.update()
    f = work / "logs" / f"discord_{day}.log"
    text = f.read_text(encoding="utf-8") if f.exists() else ""
    bad += ok("Слушаю Discord с устройства: Voicemeeter Aux Output" in text, f"окно Discord: строка лога — в logs/{f.name}")
    d.root.destroy()
    return bad


def check_stream_setup() -> int:
    """В итогах сессии стрима — устройство, с которого слушали (06.11 его не было, и не понять, что слушал)."""
    import live_transcriber.pipeline as pl
    from live_transcriber.config import load_config

    class Cap:
        def __init__(self, on_audio=None, **kw):
            self.device_name = "Наушники (HyperX Cloud) [Loopback]"

        def start(self):
            pass

        def stop(self):
            pass

    class ASR:
        def load(self):
            pass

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
        got = p.stats.setup.get("звук")
        p.stop()
    finally:
        pl.AudioCapture, pl.make_transcriber, pl.SileroVAD = saved
    return ok(got == "Наушники (HyperX Cloud) [Loopback]", f"итоги стрима: «звук» = {got!r}")


def main() -> int:
    bad = check_file() + check_stream_setup()
    if windows_ready():
        bad += check_windows()
    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
