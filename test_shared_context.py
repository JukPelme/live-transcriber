"""Тест общего контекста разговора: перевод моей речи видит последние слова собеседников, перевод
собеседников — мои, и ничего лишнего не попадает ни в историю переводчика, ни в общую ленту.

Зачем. Каждый переводчик помнил только свою сторону: короткий ответ Димы («второй», «лист»)
переводился без японского вопроса, на который он отвечал. Блок <context> идёт только в текущий
запрос; черновики и промежуточные субтитры переводятся с ним, но в ленту не пишутся.

Запуск: python test_shared_context.py   (torch, tkinter, faster-whisper подменены заглушками)
"""

from __future__ import annotations

import importlib.machinery
import queue
import sys
import threading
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
tk = stub("tkinter", Tk=object, Toplevel=object, Label=object, StringVar=object)
stub("tkinter.font")
tk.font = sys.modules["tkinter.font"]
sys.path.insert(0, str(ROOT / "src"))

import live_transcriber.discord_bot as bot  # noqa: E402
import live_transcriber.llm_translator as lt  # noqa: E402
from live_transcriber.config import load_config  # noqa: E402
from live_transcriber.session_stats import SessionStats  # noqa: E402


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


# ------------------------------------------------------------------ переводчик
def make_tr(**kw):
    """Переводчик без сети: запоминаем, что ушло в запрос, отвечаем «out:<реплика>»."""
    t = lt.LLMTranslator(base_url="http://localhost:1234/v1", model="stub", **kw)
    t.sent = []

    def fake_request(messages, max_tokens):
        t.sent.append(messages)
        return "out:" + messages[-1]["content"].rsplit("\n", 1)[-1]

    t._request = fake_request
    return t


def check_translator() -> int:
    bad = 0
    t = make_tr()
    out = t.translate("Нижнюю.", context="собеседник: どのボタン？")
    last = t.sent[-1][-1]["content"]
    bad += ok(last == "<context>\nсобеседник: どのボタン？\n</context>\nНижнюю." and out == "out:Нижнюю.",
              f"контекст — блоком перед репликой: {last!r}")
    t.translate("Да, красную, она одна.")
    hist = [m["content"] for m in t.sent[-1][1:-1]]
    bad += ok(hist == ["Нижнюю.", "out:Нижнюю."] and t._history[0] == ("Нижнюю.", "out:Нижнюю."),
              f"в историю ушла сама реплика, без блока: {hist}")
    bad += ok(t.sent[-1][-1]["content"] == "Да, красную, она одна.",
              "без контекста реплика уходит как раньше, слово в слово")
    t.translate("И что дальше делаем?", context="  \n ")
    bad += ok(t.sent[-1][-1]["content"] == "И что дальше делаем?", "пустой контекст — как без него")

    # Повтор короткой реплики — из кэша, как раньше, даже если контекст другой
    t = make_tr()
    t.translate("Второй.", context="собеседник: どっち？")
    t.translate("Второй.", context="собеседник: 誰？")
    bad += ok(len(t.sent) == 1 and t.cache_hits == 1, f"короткий повтор из кэша: запросов {len(t.sent)} (ждём 1)")

    # Эхо блока в ответе вырезается — в субтитр и в озвучку оно попасть не должно
    for join in (False, True):
        t = make_tr()
        t.join_lines = join
        t._request = lambda m, mt: "<context>\nсобеседник: どのボタン？\n</context>\n下のやつ。"
        got = t.translate("Нижнюю.", context="собеседник: どのボタン？")
        bad += ok(got == "下のやつ。", f"эхо блока вырезано (join_lines={join}): {got!r}")
    t = make_tr()
    t._request = lambda m, mt: "Нижнюю</context>"
    bad += ok(t._clean("Нижнюю</context>") == "Нижнюю", "одинокий тег тоже вырезан")

    # Правило о блоке — в подсказке только по флагу; стрим и Discord без флага — прежние
    base = dict(base_url="http://localhost:1234/v1", glossary={"わらび": "Вараби"}, names="わらび")
    stream = lt.LLMTranslator(**base)._system
    voice = lt.LLMTranslator(**base, chat_tag=False)._system
    voice_ctx = lt.LLMTranslator(**base, chat_tag=False, shared_context=True)._system
    bad += ok("<context>" not in stream and "<context>" not in voice, "без флага правила о контексте нет")
    bad += ok(lt.CONTEXT_RULE in voice_ctx and voice_ctx.endswith("/no_think")
              and voice_ctx.replace(lt.CONTEXT_RULE, "") == voice,
              "с флагом — ровно одно правило, остальное слово в слово")
    plain = bot.TO_JA_PROMPT.format(domain="D", terms="", context="")
    full = bot.TO_JA_PROMPT.format(domain="D", terms="", context=bot.TO_JA_CONTEXT)
    bad += ok("<context>" not in plain and bot.TO_JA_CONTEXT in full and full.endswith("/no_think"),
              "ru→ja: правило о контексте только при включённом контексте")
    return bad


# ------------------------------------------------------------------ бот
class FakeASR:
    """Отдаёт заранее заданный текст: vt._transcriber.next = «…» перед каждой фразой."""

    def __init__(self):
        self.language, self.beam_size, self.initial_prompt, self._last_text = "ja", 3, None, ""
        self.next = ""

    def transcribe(self, audio, sample_rate, start_time, end_time):
        self._last_text = self.next
        return types.SimpleNamespace(text=self.next, confidence=-0.3, start_time=start_time,
                                     end_time=end_time, language=self.language)


class FakeTr:
    """Переводчик в обе стороны: запоминает (текст, commit, контекст или None, если его не передали)."""

    def __init__(self, prefix):
        self.prefix, self.calls, self.remembered = prefix, [], []
        self.cache_hits, self.last_error = 0, ""

    def translate(self, text, commit=True, **kw):
        self.calls.append((text, commit, kw.get("context")))
        return self.prefix + text

    def remember(self, text, out):
        self.remembered.append((text, out))


class FakeOverlay:
    alive = True

    def __init__(self):
        self.pushed = []

    def push(self, translation, original="", key=None, interim=False):
        self.pushed.append((translation, key, interim))


def make_vt(cfg, n=4, voice=None):
    vt = bot.VoiceTranslator.__new__(bot.VoiceTranslator)
    vt.cfg, vt.debug = cfg, False
    cfg.discord.subtitle_context, cfg.discord.voice_context = n, (n if voice is None else voice)
    vt._on_status = vt._on_debug = lambda *a: None
    vt._q, vt._speak_q = queue.Queue(), queue.Queue()
    vt._spec, vt._spec_lock = {}, threading.Lock()
    vt.spec_drafts = vt.spec_used = 0
    vt._transcriber = FakeASR()
    vt._translator, vt._to_ja = FakeTr("ru:"), FakeTr("ja:")
    vt._diar, vt._overlay, vt._output, vt._on_line = None, None, None, (lambda e: None)
    vt._tts = object()
    vt._interim_done, vt.interims_shown = set(), 0
    vt._warned_no_tr = vt._warned_slow = vt._warned_quiet = True
    vt.stats = SessionStats()
    vt._dialog = bot.deque(maxlen=40)
    return vt


TONE = (np.sin(np.arange(16000) * 0.05) * 0.3).astype(np.float32)


def seg(start=1.0):
    return bot.SpeechSegment(audio=TONE.copy(), start_time=start, end_time=start + 1.0, tail_s=0.5)


def peer(vt, text, name="собеседник", start=1.0):
    vt._transcriber.next = text
    vt._process(bot.UserJob(bot.LOCAL_PEER_ID, name, "ja", seg(start)))


def mine(vt, text, start=1.0):
    vt._transcriber.next = text
    vt._process(bot.UserJob(bot.LOCAL_ME_ID, "я", "ru", seg(start)))


def check_bot() -> int:
    bad = 0
    cfg = load_config(str(ROOT / "config-discord.yaml"))
    bad += ok(cfg.discord.subtitle_context == 4 and cfg.discord.voice_context == 0,
              f"в пресете: субтитры с контекстом ({cfg.discord.subtitle_context}), голос без ({cfg.discord.voice_context})")
    cfg.discord.speak, cfg.discord.my_user_id = True, 0

    # 1. Мой ответ переводится со словами японца перед ним, его ответ — с моими
    vt = make_vt(cfg)
    peer(vt, "どのボタン？", name="собеседник:2")
    mine(vt, "Нижнюю.")
    peer(vt, "これ？")
    ja_ctx = vt._to_ja.calls[-1][2]
    ru_ctx = vt._translator.calls[-1][2]
    bad += ok(ja_ctx == "собеседник 2: どのボタン？", f"ru→ja видит японца (подпись без второго двоеточия): {ja_ctx!r}")
    bad += ok(ru_ctx == "Нижнюю.", f"ja→ru видит мои слова, без своих: {ru_ctx!r}")
    bad += ok(vt._translator.calls[0][2] is None, "первая реплика без контекста — вызов как раньше")
    bad += ok(vt.stats.mine[-1].get("ctx") == 1 and vt.stats.peer[-1].get("ctx") == 1
              and vt.stats.peer[0].get("ctx") == 0, "в итогах у фразы — сколько строк контекста")
    d = vt.stats.as_dict()
    bad += ok(d["mine"]["ctx"] == 1 and d["peer"]["ctx"] == 1
              and any("в контексте" in s for s in vt.stats.summary()), "итог сессии считает фразы с контекстом")

    # 2. Не больше N строк, только свежие, только чужая сторона
    vt = make_vt(cfg, n=2)
    for i, text in enumerate(["一", "二", "三"]):
        peer(vt, text, start=float(i))
    mine(vt, "Первая моя.")
    mine(vt, "Вторая моя.")
    bad += ok(vt._to_ja.calls[-1][2] == "собеседник: 二\nсобеседник: 三",
              f"последние 2 реплики японцев, своих в контексте нет: {vt._to_ja.calls[-1][2]!r}")
    old = time.time() - bot.DIALOG_WINDOW_S - 1
    for i, (t, m, who, text) in enumerate(list(vt._dialog)):
        if not m:
            vt._dialog[i] = (old, m, who, text)
    mine(vt, "Третья моя.")
    bad += ok(vt._to_ja.calls[-1][2] is None, "реплики старше минуты в контекст не идут")

    # 3. Выключено — переводчики зовутся ровно как раньше, без аргумента context
    vt = make_vt(cfg, n=0)
    peer(vt, "どのボタン？")
    mine(vt, "Нижнюю.")
    peer(vt, "これ？")
    bad += ok(all(c[2] is None for c in vt._to_ja.calls + vt._translator.calls), "оба 0 — без контекста")

    # 3б. Как в пресете: субтитры видят меня, перевод моей речи японцев не видит
    vt = make_vt(cfg, n=4, voice=0)
    peer(vt, "どのボタン？")
    mine(vt, "Нижнюю.")
    peer(vt, "これ？")
    bad += ok(vt._to_ja.calls[-1][2] is None and vt._translator.calls[-1][2] == "Нижнюю."
              and vt.stats.mine[-1].get("ctx") == 0, "voice_context: 0 — голос без контекста, субтитры с ним")

    # 4. Черновик своей фразы — с контекстом, но в ленту идёт только подтверждённый итог, один раз
    vt = make_vt(cfg)
    peer(vt, "何色？")
    st = types.SimpleNamespace(user_id=bot.LOCAL_ME_ID, name="я", lang="ru")
    vt._transcriber.next = "Красный."
    vt._on_tentative(st, seg(5.0))
    while not vt._q.empty():
        vt._process(vt._q.get_nowait())
    draft_call = vt._to_ja.calls[-1]
    n_before = len(vt._dialog)
    vt._process(bot.UserJob(bot.LOCAL_ME_ID, "я", "ru", seg(5.0)))
    mine_lines = [x for x in vt._dialog if x[1]]
    bad += ok(draft_call == ("Красный.", False, "собеседник: 何色？") and n_before == 1,
              f"черновик переведён с контекстом и в ленту не попал: {draft_call}")
    bad += ok(len(vt._to_ja.calls) == 1 and vt._to_ja.remembered == [("Красный.", "ja:Красный.")]
              and [x[3] for x in mine_lines] == ["Красный."], "подтвердился — в ленте один раз, без второго запроса")

    # 5. Промежуточный субтитр — с моими словами в контексте, но следов в ленте не оставляет
    vt = make_vt(cfg)
    vt._overlay = FakeOverlay()
    mine(vt, "Режь левый.")
    vt._transcriber.next = "まず左を"
    vt._interim(bot.UserJob(bot.LOCAL_PEER_ID, "собеседник", "ja", seg(9.0), interim=True))
    bad += ok(vt._translator.calls[-1] == ("まず左を", False, "Режь левый.") and len(vt._dialog) == 1
              and vt._overlay.pushed and vt._overlay.pushed[-1][2] is True,
              f"промежуточный: контекст есть, в ленте {len(vt._dialog)} (ждём 1)")

    # 6. Своя речь, которую не озвучиваем (translate_me), — тоже моя сторона ленты
    vt = make_vt(cfg)
    cfg.discord.speak, cfg.discord.translate_me = False, True
    try:
        mine(vt, "Я тут.")
        peer(vt, "了解")
    finally:
        cfg.discord.speak, cfg.discord.translate_me = True, False
    bad += ok(vt._dialog[0][1] is True and vt._translator.calls[-1][2] == "Я тут.",
              "translate_me: моя реплика в ленте как моя")
    return bad


def main() -> int:
    bad = check_translator() + check_bot()
    print(f"\n{'ВСЁ OK' if not bad else f'ПРОВАЛОВ: {bad}'}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
