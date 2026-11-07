"""Тест: субтитры окна стрима и окна Discord стоят каждые на своём месте.

Зачем. 06.11 Дима запустил оба переводчика сразу. Оба окна субтитров запоминали место в одном файле
overlay_state.json и вставали ровно друг на друга: когда переводят оба, одни субтитры закрывают другие.
Теперь у Discord свой файл (overlay_state_discord.json), и пока место не запомнено, его субтитры стоят над
субтитрами стрима; перетащишь — запомнят своё место, не трогая чужое.

Запуск: xvfb-run python test_overlay_places.py   (окна строятся настоящие, нужен экран)
"""

from __future__ import annotations

import importlib.machinery
import json
import os
import shutil
import sys
import tempfile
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

WORK = Path(tempfile.mkdtemp(prefix="ovl_places_"))
for f in ROOT.glob("config*.yaml"):
    if not f.name.startswith("config-my"):
        shutil.copy(f, WORK)
shutil.copytree(ROOT / "glossaries", WORK / "glossaries")
os.chdir(WORK)                       # окна ищут конфиги и пишут overlay_state*.json в текущей папке

from live_transcriber.config import load_config  # noqa: E402
from live_transcriber.overlay import SubtitleOverlay  # noqa: E402


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


def wait(cond, limit=10.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < limit and not cond():
        time.sleep(0.05)
    return bool(cond())


def in_mainloop(root, work, limit=30.0):
    """Как в приложении: Tk крутит mainloop в главном потоке, работа идёт в рабочем — оттуда окна зовут
    start(), и оттуда же проверяем. Без mainloop оверлей с master не строится («main thread is not in
    main loop»)."""
    box = {}

    def run():
        try:
            box["result"] = work()
        except Exception as e:  # noqa: BLE001
            box["error"] = e
        finally:
            root.after(0, root.quit)

    threading.Thread(target=run, daemon=True).start()
    guard = root.after(int(limit * 1000), root.quit)
    root.mainloop()
    root.after_cancel(guard)
    if "error" in box:
        raise box["error"]
    return box.get("result", 1)


def check_configs() -> int:
    s, d = load_config("config-stream.yaml").overlay, load_config("config-discord.yaml").overlay
    return ok((s.state_file, s.stack, d.state_file, d.stack) == ("overlay_state.json", 0, "overlay_state_discord.json", 1),
              f"место стрима — overlay_state.json, место Discord — overlay_state_discord.json и выше на одно окно "
              f"({s.state_file} {s.stack}, {d.state_file} {d.stack})")


def check_geometry(tk) -> int:
    root = tk.Tk()
    first = {}

    def place_first():
        bad = 0
        s = SubtitleOverlay.from_config(load_config("config-stream.yaml").overlay, master=root)
        d = SubtitleOverlay.from_config(load_config("config-discord.yaml").overlay, master=root)
        s.start(); d.start()
        hs, hd = s._height(), d._height()
        bad += ok(s.alive and d.alive and d._y + hd <= s._y,
                  f"первый запуск: субтитры Discord над субтитрами стрима, не перекрывают (Discord {d._y}–{d._y + hd}, "
                  f"стрим {s._y}–{s._y + hs})")
        d._x, d._y = d._x + 40, d._y - 30          # перетащил субтитры Discord
        d._save_state()
        saved = json.loads(Path("overlay_state_discord.json").read_text(encoding="utf-8"))
        bad += ok(saved.get("x") == d._x and not Path("overlay_state.json").exists(),
                  "перетащил Discord — запомнено в его файле, место стрима не тронуто")
        first.update(s=(s._x, s._y), d=(d._x, d._y))
        s.stop(); d.stop()
        time.sleep(0.5)
        return bad

    def place_again():
        bad = 0
        s2 = SubtitleOverlay.from_config(load_config("config-stream.yaml").overlay, master=root)
        d2 = SubtitleOverlay.from_config(load_config("config-discord.yaml").overlay, master=root)
        s2.start(); d2.start()
        bad += ok((d2._x, d2._y) == first["d"] and (s2._x, s2._y) == first["s"],
                  "следующий запуск: каждое окно встало на своё запомненное место")
        d2.recenter()
        wait(lambda: d2._y != first["d"][1], 3.0)
        bad += ok(d2._y + d2._height() <= s2._y, "«На главный экран» для Discord — снова над стримом, а не поверх")
        s2.stop(); d2.stop()
        time.sleep(0.5)
        return bad

    bad = in_mainloop(root, place_first) + in_mainloop(root, place_again)
    root.destroy()
    for f in ("overlay_state.json", "overlay_state_discord.json"):
        Path(f).unlink(missing_ok=True)
    return bad


def check_discord_window() -> int:
    """Окно Discord при Старте строит субтитры по конфигу Discord — со своим файлом места."""
    import live_transcriber.app_discord as appd
    import live_transcriber.discord_bot as bot

    class VT:
        def __init__(self, cfg, **kw):
            self.player = None

        def start(self):
            pass

        def stop(self):
            pass

    def run_local(cfg, vt, stop=None):
        stop.wait(10)

    saved = bot.VoiceTranslator, bot.run_local
    bot.VoiceTranslator, bot.run_local = VT, run_local
    try:
        app = appd.DiscordApp()
        app.v_overlay.set(True)

        def work():
            app.root.after(0, app._on_start)
            wait(lambda: app._overlay is not None and app._overlay.alive)
            ov = app._overlay
            res = ok(ov is not None and ov.state_path is not None
                     and ov.state_path.name == "overlay_state_discord.json" and ov.stack == 1,
                     f"окно Discord: субтитры со своим местом ({getattr(ov, 'state_path', None)}, "
                     f"выше на {getattr(ov, 'stack', None)})")
            app.root.after(0, app._on_stop)
            wait(lambda: not app.running and not app.starting)
            return res

        res = in_mainloop(app.root, work)
        app.root.destroy()
    finally:
        bot.VoiceTranslator, bot.run_local = saved
    return res


def check_stream_window() -> int:
    """Окно стрима при Старте строит субтитры по конфигу стрима — место в overlay_state.json, у края."""
    import live_transcriber.app as appm
    import live_transcriber.pipeline as pl

    class FakePipeline:
        def __init__(self, cfg, overlay=None, **kw):
            self.overlay, self.stats = overlay, None

        def start(self):
            if self.overlay is not None:
                self.overlay.start()

        def stop(self):
            pass

    saved = pl.Pipeline
    pl.Pipeline = FakePipeline
    try:
        app = appm.App()
        app.v_overlay.set(True)

        def work():
            app.root.after(0, app._on_start)
            wait(lambda: app.overlay is not None and app.overlay.alive)
            ov = app.overlay
            return ok(ov is not None and ov.state_path is not None and ov.state_path.name == "overlay_state.json"
                      and ov.stack == 0,
                      f"окно стрима: субтитры на своём месте ({getattr(ov, 'state_path', None)}, "
                      f"выше на {getattr(ov, 'stack', None)})")

        res = in_mainloop(app.root, work)
        app.root.destroy()
    finally:
        pl.Pipeline = saved
    return res


def check_console() -> int:
    """Без окон: консольный стрим и DiscordLocal.bat тоже берут место субтитров из конфига."""
    import live_transcriber.discord_bot as bot
    import live_transcriber.pipeline as pl
    bad = 0

    class Cap:
        def __init__(self, on_audio=None, **kw):
            self.device_name = "fake"

        def start(self):
            pass

        def stop(self):
            pass

    class ASR:
        def load(self):
            pass

    # Окно не поднимаем: консольный оверлей строит свой Tk в отдельном потоке, и при выходе процесса Tcl
    # падает («async handler deleted by the wrong thread»). Проверяется только, что место взято из конфига
    saved = pl.AudioCapture, pl.make_transcriber, pl.SileroVAD, SubtitleOverlay.start
    SubtitleOverlay.start = lambda self: None
    pl.AudioCapture, pl.make_transcriber = Cap, (lambda c: ASR())
    pl.SileroVAD = lambda **kw: types.SimpleNamespace(short_dropped_s=0.0, short_dropped=0, min_speech_s=0.3)
    try:
        cfg = load_config("config-stream.yaml")
        cfg.overlay.enabled, cfg.translation.enabled, cfg.twitch.enabled = True, False, False
        cfg.speaker.enabled, cfg.speaker.profile = False, ""
        cfg.overlay.state_file, cfg.overlay.stack = "overlay_state_test.json", 2
        cfg.output.dir = tempfile.mkdtemp()
        cfg.output.console = cfg.output.rich_console = False
        p = pl.Pipeline(cfg, keyboard=False, on_status=lambda m: None)
        p.start()
        ov = p._overlay
        bad += ok(ov is not None and ov.state_path is not None and ov.state_path.name == "overlay_state_test.json"
                  and ov.stack == 2, f"консольный стрим: место субтитров из конфига ({getattr(ov, 'state_path', None)})")
        p.stop()
    finally:
        pl.AudioCapture, pl.make_transcriber, pl.SileroVAD, SubtitleOverlay.start = saved

    seen = {}

    class VT:
        def __init__(self, cfg, overlay=None, **kw):
            seen["overlay"] = overlay

        def start(self):
            pass

        def stop(self):
            pass

    saved = bot.VoiceTranslator, bot.run_local, sys.argv
    bot.VoiceTranslator, bot.run_local = VT, (lambda cfg, vt, stop=None: None)
    sys.argv = ["discord_bot", "-c", "config-discord.yaml", "--local"]
    try:
        bot.main()
    finally:
        bot.VoiceTranslator, bot.run_local, sys.argv = saved
    ov = seen.get("overlay")
    bad += ok(ov is not None and ov.state_path is not None and ov.state_path.name == "overlay_state_discord.json"
              and ov.stack == 1, f"DiscordLocal.bat: субтитры со своим местом ({getattr(ov, 'state_path', None)})")
    return bad


def main() -> int:
    try:
        import tkinter as tk
        tk.Tk().destroy()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP нет экрана для окон ({e})")
        return 0
    bad = check_configs() + check_geometry(tk) + check_discord_window() + check_stream_window() + check_console()
    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
