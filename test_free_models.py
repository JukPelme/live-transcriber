"""Тест: на Стопе переводчики отпускают модели, а видеокарта получает память обратно.

Зачем. 01.11 Дима: «после пары включений подряд забивается память». Части переводчика ссылаются
друг на друга по кругу (поток собеседника → колбэк переводчика Discord; захват звука и
незапущенный поток клавиш → колбэк конвейера стрима). Такие связки освобождает только полный
проход сборщика мусора, а при загруженном torch он идёт редко: whisper, клон и детекторы оставались
в видеопамяти, и каждый новый Старт грузил рядом ещё один комплект. Сборщик здесь выключен, как в
живом процессе, где полного прохода можно не дождаться. Окно держит объект переводчика до своего
события «остановлено», поэтому модели должны уйти уже на самом Стопе.

Запуск: python test_free_models.py   (torch, faster-whisper, звук и модели подменены заглушками)
"""

from __future__ import annotations

import gc
import importlib.machinery
import sys
import tempfile
import threading
import time
import types
import weakref
from pathlib import Path

ROOT = Path(__file__).parent


def stub(name: str, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


class FakeCuda:
    """torch.cuda: запоминает, что из моделей было живо, когда кэш отдавали видеокарте."""

    def __init__(self):
        self.reset(available=False, initialized=False)

    def reset(self, available: bool, initialized: bool, watch=()):
        self.available, self.initialized, self.watch = available, initialized, list(watch)
        self.emptied, self.asked = [], 0

    def is_available(self):
        return self.available

    def is_initialized(self):
        return self.initialized

    def empty_cache(self):
        self.emptied.append(sorted(name for name, ref in self.watch if ref() is not None))

    def mem_get_info(self):
        self.asked += 1
        return 9.5 * 2**30, 16 * 2**30


CUDA = FakeCuda()
stub("torch", hub=types.SimpleNamespace(load=lambda *a, **k: (None, None)), cuda=CUDA)
stub("faster_whisper", WhisperModel=object)
sys.path.insert(0, str(ROOT / "src"))


class FakeVAD:
    def __init__(self, **kw):
        self.kw = kw

    def process_frame(self, frame):
        return None

    def flush(self):
        return None


import live_transcriber.vad as vad_mod  # noqa: E402

vad_mod.SileroVAD = FakeVAD                 # подменяем до импорта discord_bot и pipeline
import live_transcriber.discord_bot as bot  # noqa: E402
import live_transcriber.llm_translator as llm_mod  # noqa: E402
import live_transcriber.pipeline as pl  # noqa: E402
from live_transcriber.config import load_config  # noqa: E402

bot.SileroVAD = pl.SileroVAD = FakeVAD
gc.disable()


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


class Model:
    """Модель в видеопамяти: важно только, жива ли она. У настоящих внутри бывают связки по кругу
    (их отпускает только сборщик мусора), поэтому и эта ссылается сама на себя."""

    def __init__(self):
        self.me = self


def alive(refs) -> list:
    return sorted(name for name, ref in refs if ref() is not None)


# ------------------------------------------------------------------ стрим
def stream_pipeline(lines: list):
    """Конвейер стрима как у Димы: whisper, перевод через OpenRouter, фильтр голоса стримера."""
    refs = []

    class Capture:
        def __init__(self, on_audio=None, **kw):
            self.on_audio, self.device_name = on_audio, "fake loopback"

        def start(self):
            pass

        def stop(self):
            pass

    class Whisper:
        def __init__(self):
            self.model = Model()
            refs.append(("whisper", weakref.ref(self.model)))

        def load(self):
            pass

    class LLM:
        def __init__(self, **kw):
            self.model, self.provider, self.base_url, self.last_error = "fake", "", "", ""
            self.client = Model()
            refs.append(("перевод", weakref.ref(self.client)))

        def load(self):
            pass

    class Embedder:
        features = "numpy"

        def __init__(self, **kw):
            self.model = Model()
            refs.append(("голос стримера", weakref.ref(self.model)))

        def load(self):
            pass

    pl.AudioCapture, pl.SpeakerEmbedder, llm_mod.LLMTranslator = Capture, Embedder, LLM
    pl.make_transcriber = lambda cfg: Whisper()
    cfg = load_config(str(ROOT / "config-stream.yaml"))
    cfg.translation.enabled, cfg.translation.backend = True, "llm"
    cfg.overlay.enabled, cfg.twitch.enabled = False, False
    cfg.speaker.enabled, cfg.speaker.profile = True, ""
    cfg.output.dir = tempfile.mkdtemp()
    cfg.output.console = cfg.output.rich_console = False
    p = pl.Pipeline(cfg, keyboard=False, on_status=lines.append)
    p.start()
    return p, refs


def check_stream_frees_models() -> int:
    lines = []
    p, refs = stream_pipeline(lines)
    loaded = alive(refs)
    p.stop()                             # окно ещё держит p: его «остановлено» придёт позже
    left = alive(refs)
    return ok(len(loaded) == 3 and not left,
              f"стрим: на Стопе отпущены whisper, перевод и голос стримера (остались: {left or 'ничего'})")


# ------------------------------------------------------------------ Discord
def discord_vt(lines: list):
    """Переводчик Discord после разговора: потоки собеседника и мой держат колбэки переводчика,
    а мой ещё и детектор конца фразы (он только на своей речи)."""
    vt = bot.VoiceTranslator(load_config(str(ROOT / "config-discord.yaml")), on_status=lines.append,
                             on_debug=lambda m: None)
    refs = []
    for attr, name in (("_transcriber", "whisper"), ("_translator", "перевод субтитров"),
                       ("_to_ja", "перевод ru→ja"), ("_tts", "клон голоса"),
                       ("_diar", "различение голосов"), ("_turn", "детектор конца фразы")):
        m = Model()
        setattr(vt, attr, m)
        refs.append((name, weakref.ref(m)))
    del m
    for uid, name, lang in ((bot.LOCAL_PEER_ID, "собеседник", "ja"), (bot.LOCAL_ME_ID, "я", "ru")):
        vt.streams[uid] = bot._UserStream(vt.cfg, uid, name, lang, turn_detector=vt._turn,
                                          on_tentative=vt._on_tentative, on_interim=vt._on_interim)
    return vt, refs


def check_discord_frees_models() -> int:
    vt, refs = discord_vt([])
    vt.stop()
    left = alive(refs)
    return ok(not left, f"Discord: на Стопе отпущены все шесть моделей (остались: {left or 'ничего'})")


# ------------------------------------------------------------------ видеокарта
def check_gpu_line() -> int:
    bad = 0
    lines = []
    p, refs = stream_pipeline(lines)
    CUDA.reset(available=True, initialized=True, watch=refs)
    p.stop()
    bad += ok("Видеокарта: свободно 9.5 из 16 ГБ" in lines and CUDA.emptied == [[]],
              f"стрим: кэш отдан видеокарте после моделей ({CUDA.emptied}), в логе свободная память")
    lines = []
    vt, refs = discord_vt(lines)
    CUDA.reset(available=True, initialized=True, watch=refs)
    vt.stop()
    bad += ok("Видеокарта: свободно 9.5 из 16 ГБ" in lines and CUDA.emptied == [[]],
              f"Discord: кэш отдан видеокарте после моделей ({CUDA.emptied}), в логе свободная память")
    CUDA.reset(available=False, initialized=False)
    return bad


def check_no_cuda_context() -> int:
    """CUDA в процессе не поднималась (озвучка VOICEVOX, whisper на CPU): вопрос о памяти создал бы
    контекст видеокарты, а это сотни мегабайт ради одной строки лога."""
    lines = []
    vt, _ = discord_vt(lines)
    CUDA.reset(available=True, initialized=False)
    vt.stop()
    quiet = not any("Видеокарта" in s for s in lines) and CUDA.asked == 0 and not CUDA.emptied
    CUDA.reset(available=False, initialized=False)
    return ok(quiet, f"CUDA не поднята: видеокарту не трогаем (вопросов о памяти {CUDA.asked})")


# ------------------------------------------------------------------ поздний рабочий поток
def check_late_worker_silent() -> int:
    """Стоп не дождался фразы (перевод висит дольше STOP_WAIT_S), модели уже отпущены, и фраза
    падает на них: это не ошибка сессии, в лог после «остановлено» она не идёт. А ошибка во время
    работы видна, как раньше."""
    bad = 0
    lines = []
    vt, _ = discord_vt(lines)
    go = threading.Event()

    def stuck(job):
        go.wait(5)
        raise AttributeError("'NoneType' object has no attribute 'last_error'")

    vt._process = stuck
    vt._thread = threading.Thread(target=vt._worker, daemon=True)
    vt._thread.start()
    vt._q.put(types.SimpleNamespace())
    time.sleep(0.05)
    wait, bot.STOP_WAIT_S = bot.STOP_WAIT_S, 0.2
    try:
        vt.stop()
    finally:
        bot.STOP_WAIT_S = wait
    go.set()
    vt._thread.join(2)
    late = [s for s in lines if "ошибка обработки" in s]
    bad += ok(not late and not vt._thread.is_alive(), f"фраза, упавшая после Стопа, в лог не попала ({late})")

    lines = []
    vt, _ = discord_vt(lines)

    def broken(job):
        raise RuntimeError("сломалось")

    vt._process = broken
    vt._thread = threading.Thread(target=vt._worker, daemon=True)
    vt._thread.start()
    vt._q.put(types.SimpleNamespace())
    time.sleep(0.2)
    vt.stop()
    bad += ok("ошибка обработки: сломалось" in lines, "ошибка во время работы по-прежнему в логе")
    return bad


def main() -> int:
    bad = check_stream_frees_models() + check_discord_frees_models()
    bad += check_gpu_line() + check_no_cuda_context() + check_late_worker_silent()
    print(f"\n{'ВСЁ OK' if not bad else f'ПРОВАЛОВ: {bad}'}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
