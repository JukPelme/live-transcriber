"""Тест промежуточных субтитров: оверлей заменяет строку по ключу, бот показывает начало длинной фразы
собеседника, не оставляя следов, и не даёт позднему куску затереть итог.

Зачем. 09.10 больше половины японской речи шло кусками от 4.5 до 10 с, и субтитр появлялся только
после конца куска («у меня затягивается перевод» — Дима японцам). Теперь начало видно сразу, но
промежуточный субтитр — лучшее усилие: не задерживает настоящие фразы и не портит память переводчика,
whisper и различения голосов.

Запуск: python test_interim.py   (torch, tkinter, faster-whisper подменены заглушками)
"""

from __future__ import annotations

import importlib.machinery
import queue
import sys
import threading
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
tk = stub("tkinter", Tk=object, Toplevel=object, Label=object, StringVar=object)
stub("tkinter.font")
tk.font = sys.modules["tkinter.font"]
sys.path.insert(0, str(ROOT / "src"))

import live_transcriber.discord_bot as bot  # noqa: E402
from live_transcriber.config import load_config  # noqa: E402
from live_transcriber.overlay import SubtitleOverlay  # noqa: E402


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


class FakeLabel:
    def __init__(self):
        self.opts = {}

    def configure(self, **kw):
        self.opts.update(kw)


def check_overlay() -> int:
    bad = 0
    ov = SubtitleOverlay(lines=3, state_file=None)
    ov._merge(("собеседник: Начало фразы", "最初", 1.0, ("p", 3.0), True))
    ov._merge(("я → こんにちは", "Привет", 2.0, None, False))
    ov._merge(("собеседник:2: Начало фразы и её конец", "最初と最後", 3.0, ("p", 3.0), False))
    items = list(ov._items)
    bad += ok(len(items) == 2 and items[0][0].endswith("её конец") and items[0][4] is False
              and items[1][0].startswith("я →"),
              f"итог встал на место промежуточного, строк {len(items)} (ждём 2)")
    ov._merge(("старый вызов без ключа", "", 4.0))
    bad += ok(len(ov._items) == 3 and len(ov._items[-1]) == 5, "push по-старому (3 поля) работает как раньше")

    ov2 = SubtitleOverlay(lines=2, show_original=False, state_file=None)
    ov2._labels = [(None, FakeLabel()), (None, FakeLabel())]
    ov2._merge(("собеседник: Начало", "", 1.0, ("p", 1.0), True))
    ov2._render()
    lab = ov2._labels[1][1].opts
    bad += ok(lab.get("text") == "собеседник: Начало …" and lab.get("fg") == "#b4b4b4",
              f"промежуточный — с «…» и тусклый: {lab.get('text')!r} {lab.get('fg')}")
    ov2._merge(("собеседник: Начало и конец", "", 2.0, ("p", 1.0), False))
    ov2._render()
    lab = ov2._labels[1][1].opts
    bad += ok(lab.get("text") == "собеседник: Начало и конец" and lab.get("fg") == "#ffffff",
              f"итоговый — обычный: {lab.get('text')!r} {lab.get('fg')}")
    return bad


class FakeOverlay:
    alive = True

    def __init__(self):
        self.pushed = []

    def push(self, translation, original="", key=None, interim=False):
        self.pushed.append((translation, key, interim))


class FakeASR:
    """С тем же фильтром повторов, что у настоящего: текст целиком внутри прошлого — выкинуть."""

    def __init__(self):
        self.language, self.beam_size, self.initial_prompt, self._last_text = "ja", 3, None, ""
        self.calls = 0

    def transcribe(self, audio, sample_rate, start_time, end_time):
        self.calls += 1
        self.lens = getattr(self, "lens", []) + [len(audio)]
        text = "まず左" if len(audio) < 50000 else "まず左を切って"
        if self._last_text and text in self._last_text:
            self._last_text = ""
            return None
        self._last_text = text
        return types.SimpleNamespace(text=text, confidence=-0.3, start_time=start_time,
                                     end_time=end_time, language="ja")


class FakeTr:
    def __init__(self):
        self.calls = []

    def translate(self, text, commit=True):
        self.calls.append((text, commit))
        return {"まず左": "Сначала левый", "まず左を切って": "Сначала режь левый"}.get(text, "?")


class FakeDiar:
    def __init__(self):
        self.calls = 0
        self.last_ms = 1.0

    def speakers(self, audio):
        self.calls += 1
        return [1], None


def make_vt(cfg):
    vt = bot.VoiceTranslator.__new__(bot.VoiceTranslator)
    vt.cfg, vt.debug = cfg, False
    vt._on_status = vt._on_debug = lambda *a: None
    vt._q = queue.Queue()
    vt._overlay = FakeOverlay()
    vt._transcriber, vt._translator, vt._diar = FakeASR(), FakeTr(), FakeDiar()
    vt._output, vt._on_line = None, (lambda e: None)
    vt._interim_done, vt.interims_shown = set(), 0
    vt._warned_no_tr = vt._warned_slow = True
    vt.stats = None
    return vt


def check_bot() -> int:
    bad = 0
    cfg = load_config(str(ROOT / "config-discord.yaml"))
    bad += ok(cfg.discord.peer_interim_s == 2.5, f"в пресете включено: peer_interim_s={cfg.discord.peer_interim_s}")

    # Проводка: промежуточные куски — только собеседнику
    made = []

    class FakeVAD:
        def __init__(self, **kw):
            made.append(kw)
    saved_vad = bot.SileroVAD
    bot.SileroVAD = FakeVAD
    try:
        cb = lambda st, seg: None  # noqa: E731
        bot._UserStream(cfg, bot.LOCAL_PEER_ID, "собеседник", "ja", on_interim=cb)
        peer_kw = made[-1]
        bot._UserStream(cfg, bot.LOCAL_ME_ID, "я", "ru", on_interim=cb)
        mine_kw = made[-1]
    finally:
        bot.SileroVAD = saved_vad
    bad += ok(peer_kw.get("interim_every_s") == 2.5 and callable(peer_kw.get("on_interim"))
              and not mine_kw.get("interim_every_s") and mine_kw.get("on_interim") is None,
              "куски — собеседнику, своей речи — нет")

    tone = (np.sin(np.arange(16000 * 6) * 0.05) * 0.3).astype(np.float32)
    st = types.SimpleNamespace(user_id=bot.LOCAL_PEER_ID, name="собеседник", lang="ja")
    part = bot.SpeechSegment(audio=tone[: 16000 * 2], start_time=7.0, end_time=9.0,
                             pre_audio=tone[:4800].copy())          # запас 0.3 с до начала (vad.pre_roll_s)
    final = bot.SpeechSegment(audio=tone, start_time=7.0, end_time=13.0, tail_s=0.5)

    # Очередь: кусок встаёт, только если рабочий поток свободен
    vt = make_vt(cfg)
    vt._on_interim(st, part)
    first = vt._q.qsize()
    vt._on_interim(st, part)                       # в очереди уже есть дело — второй кусок пропускаем
    bad += ok(first == 1 and vt._q.qsize() == 1 and vt._q.queue[0].interim, "кусок в очередь — только при свободном потоке")
    vt._overlay = None
    vt._q = queue.Queue()
    vt._on_interim(st, part)
    bad += ok(vt._q.empty(), "без оверлея кусков нет")

    # Кусок: субтитр на экран, без следов в памяти whisper, переводчика и диаризатора
    vt = make_vt(cfg)
    vt._transcriber._last_text = "прошлая фраза"
    vt._process(bot.UserJob(st.user_id, st.name, st.lang, part, interim=True))
    p = vt._overlay.pushed
    bad += ok(p == [("собеседник: Сначала левый", (bot.LOCAL_PEER_ID, 7.0), True)],
              f"на экране промежуточный: {p}")
    bad += ok(vt._transcriber._last_text == "прошлая фраза" and vt._translator.calls == [("まず左", False)]
              and vt._diar.calls == 0,
              "память whisper откатана, перевод без записи в контекст, голоса не различались")
    bad += ok(vt._transcriber.lens == [16000 * 2 + 4800], f"в whisper кусок с запасом до начала ({vt._transcriber.lens})")

    # Итог той же фразы: тот же ключ, обычный субтитр, и после него поздний кусок не пишется
    vt._process(bot.UserJob(st.user_id, st.name, st.lang, final))
    p = vt._overlay.pushed
    bad += ok(len(p) == 2 and p[1][1] == (bot.LOCAL_PEER_ID, 7.0) and p[1][2] is False
              and p[1][0].endswith("Сначала режь левый") and vt._translator.calls[-1] == ("まず左を切って", True),
              f"итог встал на место куска: {p[1] if len(p) > 1 else None}")
    vt._process(bot.UserJob(st.user_id, st.name, st.lang, part, interim=True))
    bad += ok(len(vt._overlay.pushed) == 2, "поздний кусок той же фразы итог не затирает")

    # Кусок, который дождался своей очереди, когда за ним уже стоит итог, — не считается вовсе
    vt = make_vt(cfg)
    vt._q.put(bot.UserJob(st.user_id, st.name, st.lang, final))
    vt._process(bot.UserJob(st.user_id, st.name, st.lang, part, interim=True))
    bad += ok(vt._transcriber.calls == 0 and not vt._overlay.pushed, "занят — кусок выброшен, whisper не звали")
    return bad


def main() -> int:
    bad = check_overlay() + check_bot()
    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
