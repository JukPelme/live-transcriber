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
    bad += check_speculate_wiring(bot, cfg)
    bad += check_speculation(bot, cfg)
    bad += check_silence_gate(bot, cfg)
    bad += check_session_report(bot, cfg)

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
            seen["n"] = len(kw["audio"])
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
    seg = bot.SpeechSegment(audio=np.zeros(1600, dtype=np.float32), start_time=0.0, end_time=0.1,
                            pre_audio=np.ones(800, dtype=np.float32), post_audio=np.ones(400, dtype=np.float32))
    vt._process_mine(types.SimpleNamespace(segment=seg, lang="ru", name="я", user_id=bot.LOCAL_ME_ID))
    ok_pad = seen.get("n") == 2800
    print(f"{'OK  ' if ok_pad else 'FAIL'} своя речь: в whisper фраза с запасом до и после ({seen.get('n')} сэмплов, ждём 2800)")

    ok_wide = seen.get("beam") == cfg.discord.mine_beam_size
    ok_back = vt._transcriber.beam_size == 3
    ok_prompt = seen.get("prompt") is None and seen.get("lang") == "ru" and ok_pad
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


def check_speculate_wiring(bot, cfg) -> int:
    """Черновики заводим только своей речи, которую озвучиваем, и только при speculate: true."""
    got = []
    cb = lambda st, seg: got.append((st, seg))
    bad = 0

    FakeVAD.made.clear()
    st = bot._UserStream(cfg, bot.LOCAL_ME_ID, "я", "ru", turn_detector=object(), on_tentative=cb)
    kw = FakeVAD.made[-1]
    ok = callable(kw.get("on_tentative")) and kw.get("speculate_silence_s") == cfg.vad.turn_check_silence_s
    if ok:
        kw["on_tentative"]("SEG")
        ok = got == [(st, "SEG")]
    print(f"{'OK  ' if ok else 'FAIL'} своя речь: черновик на паузе {kw.get('speculate_silence_s')} с, "
          f"колбэк получает свой поток")
    bad += not ok

    bot._UserStream(cfg, bot.LOCAL_PEER_ID, "собеседник", "ja", turn_detector=object(), on_tentative=cb)
    kw = FakeVAD.made[-1]
    ok = kw.get("on_tentative") is None and not kw.get("speculate_silence_s")
    print(f"{'OK  ' if ok else 'FAIL'} собеседник: без черновиков")
    bad += not ok

    cfg.discord.speculate = False
    try:
        bot._UserStream(cfg, bot.LOCAL_ME_ID, "я", "ru", turn_detector=object(), on_tentative=cb)
        ok = FakeVAD.made[-1].get("on_tentative") is None
    finally:
        cfg.discord.speculate = True
    print(f"{'OK  ' if ok else 'FAIL'} speculate: false — черновиков нет")
    return bad + (not ok)


class FakeASR:
    """Расшифровщик с тем же фильтром эха, что у настоящего: текст целиком внутри прошлого — выкинуть."""

    def __init__(self, text):
        self.text, self.calls = text, 0
        self.language, self.beam_size, self.initial_prompt = "ru", 3, None
        self._last_text = ""

    def transcribe(self, audio, sample_rate, start_time, end_time):
        self.calls += 1
        self.lens = getattr(self, "lens", []) + [len(audio)]
        if self._last_text and self.text in self._last_text:
            self._last_text = ""
            return None
        self._last_text = self.text
        return types.SimpleNamespace(text=self.text, confidence=-0.3, start_time=start_time,
                                     end_time=end_time, language="ru")


class FakeJa:
    def __init__(self, fail_draft=False):
        self.calls, self.remembered = [], []
        self.cache_hits, self.last_error, self.fail_draft = 0, "", fail_draft

    def translate(self, text, commit=True):
        self.calls.append((text, commit))
        return "" if (self.fail_draft and not commit) else "ja:" + text

    def remember(self, text, out):
        self.remembered.append((text, out))


def check_speculation(bot, cfg) -> int:
    """Спекулятивный старт: черновик считается заранее и подменяет работу итога, только если звук тот же.

    Главная ловушка — фильтр эха расшифровщика. Запомни он черновик «Иду.», а человек после паузы
    лишь кашлянет: итоговое «Иду.» целиком внутри прошлого текста и ушло бы в мусор молча."""
    import queue
    import threading

    def make_vt(asr, ja):
        vt = bot.VoiceTranslator.__new__(bot.VoiceTranslator)
        vt.cfg, vt.debug = cfg, True
        log = []
        vt._on_status = vt._on_debug = log.append
        vt._q, vt._speak_q = queue.Queue(), queue.Queue()
        vt._spec, vt._spec_lock = {}, threading.Lock()
        vt.spec_drafts = vt.spec_used = 0
        vt._transcriber, vt._to_ja = asr, ja
        vt._output = vt._overlay = None
        vt._tts = object()
        vt._warned_quiet = vt._warned_slow = True
        return vt, log

    def drain(vt):
        while not vt._q.empty():
            vt._process(vt._q.get_nowait())

    def spoken(vt):
        out = []
        while not vt._speak_q.empty():
            item = vt._speak_q.get_nowait()
            out.append(item[0] if isinstance(item, tuple) else item)     # (текст, запись для итогов)
        return out

    st = types.SimpleNamespace(user_id=bot.LOCAL_ME_ID, name="я", lang="ru")
    tone = (np.sin(np.arange(16000) * 0.05) * 0.3).astype(np.float32)
    seg = lambda n, start=5.0: bot.SpeechSegment(audio=tone[:n].copy(), start_time=start,
                                                 end_time=start + n / 16000)
    final_job = lambda s: bot.UserJob(st.user_id, st.name, st.lang, s)
    bad = 0

    # 1. Не договорил: черновик посчитан заранее, итог берёт готовое — без второго whisper и запроса
    asr, ja = FakeASR("Иду на точку."), FakeJa()
    vt, log = make_vt(asr, ja)
    vt._on_tentative(st, seg(16000))
    drain(vt)
    ok_pre = (asr.calls == 1 and ja.calls == [("Иду на точку.", False)] and not spoken(vt)
              and asr._last_text == "")
    vt._q.put(final_job(seg(16000)))
    drain(vt)
    said = spoken(vt)
    ok = (ok_pre and asr.calls == 1 and len(ja.calls) == 1 and said == ["ja:Иду на точку."]
          and ja.remembered == [("Иду на точку.", "ja:Иду на точку.")] and asr._last_text == "Иду на точку."
          and any("черновик пригодился" in str(m) for m in log))
    print(f"{'OK  ' if ok else 'FAIL'} черновик подтвердился: whisper {asr.calls}, перевод {len(ja.calls)} "
          f"(ждём по 1), в контекст после подтверждения, озвучено {said}")
    bad += not ok

    # 2. Договорил после паузы (кашлянул): черновик выброшен, итог распознан заново и НЕ съеден фильтром эха
    asr, ja = FakeASR("Иду."), FakeJa()
    vt, _ = make_vt(asr, ja)
    vt._on_tentative(st, seg(8000))
    drain(vt)
    vt._on_tentative(st, None)
    vt._q.put(final_job(seg(16000)))
    drain(vt)
    said = spoken(vt)
    ok = asr.calls == 2 and said == ["ja:Иду."] and ja.calls[-1] == ("Иду.", True) and ja.remembered == []
    print(f"{'OK  ' if ok else 'FAIL'} договорил после паузы: итог распознан заново и озвучен {said} "
          f"(фильтр эха не съел), черновик в контекст не попал")
    bad += not ok

    # 3. Договорил раньше, чем черновик дошёл до whisper — его и не считаем
    asr, ja = FakeASR("Иду."), FakeJa()
    vt, _ = make_vt(asr, ja)
    vt._on_tentative(st, seg(8000))
    vt._on_tentative(st, None)
    drain(vt)
    ok = asr.calls == 0 and ja.calls == []
    print(f"{'OK  ' if ok else 'FAIL'} устаревший черновик в очереди пропущен (whisper {asr.calls}, ждём 0)")
    bad += not ok

    # 4. Перевод черновика не удался (сеть мигнула) — на итоге переводим ещё раз, как обычно
    asr, ja = FakeASR("Прикрой."), FakeJa(fail_draft=True)
    vt, _ = make_vt(asr, ja)
    vt._on_tentative(st, seg(16000))
    drain(vt)
    vt._q.put(final_job(seg(16000)))
    drain(vt)
    said = spoken(vt)
    ok = asr.calls == 1 and ja.calls == [("Прикрой.", False), ("Прикрой.", True)] and said == ["ja:Прикрой."]
    print(f"{'OK  ' if ok else 'FAIL'} перевод черновика не удался: повтор на итоге, озвучено {said}")
    bad += not ok

    # 5. Тишину черновиком не считаем — итог отсеется тем же порогом
    asr, ja = FakeASR("…"), FakeJa()
    vt, _ = make_vt(asr, ja)
    vt._on_tentative(st, bot.SpeechSegment(audio=np.zeros(16000, dtype=np.float32), start_time=1.0, end_time=2.0))
    ok = vt._q.empty() and vt.spec_drafts == 0 and not vt._spec
    print(f"{'OK  ' if ok else 'FAIL'} тихий черновик не берём")
    bad += not ok

    # 6. Отмена черновика не дошла, а итог длиннее: звук другой — черновик не годится, озвучиваем итог.
    # Иначе клон сказал бы только начало фразы («Иду.» вместо «Иду на точку.»)
    asr, ja = FakeASRByLen({8000: "Иду.", 16000: "Иду на точку."}), FakeJa()
    vt, _ = make_vt(asr, ja)
    vt._on_tentative(st, seg(8000))
    drain(vt)
    vt._q.put(final_job(seg(16000)))
    drain(vt)
    said = spoken(vt)
    ok = said == ["ja:Иду на точку."] and asr.calls == 2
    print(f"{'OK  ' if ok else 'FAIL'} черновик по другому звуку не берём: озвучено {said}")
    return bad + (not ok)


class FakeASRByLen(FakeASR):
    """Текст по длине звука: черновик (начало фразы) и итог звучат по-разному."""

    def __init__(self, texts):
        super().__init__("")
        self.texts = texts

    def transcribe(self, audio, sample_rate, start_time, end_time):
        self.text = self.texts[len(audio)]
        return super().transcribe(audio, sample_rate, start_time, end_time)


def check_silence_gate(bot, cfg) -> int:
    """Почти тишину (щелчок, звук уведомления) в whisper не отдаём: он сочиняет на ней слова из подсказки."""
    import queue

    vt = bot.VoiceTranslator.__new__(bot.VoiceTranslator)
    vt.cfg, vt.debug, vt._q = cfg, False, queue.Queue()
    vt._on_status = vt._on_debug = lambda m: None
    st = types.SimpleNamespace(user_id=bot.LOCAL_PEER_ID, name="собеседник", lang="ja")
    tone = (np.sin(np.arange(16000) * 0.05) * 0.3).astype(np.float32)
    vt._enqueue(st, bot.SpeechSegment(audio=tone * 0.002, start_time=1.0, end_time=2.0))     # около −67 дБ
    quiet_left = vt._q.qsize()
    vt._enqueue(st, bot.SpeechSegment(audio=tone, start_time=3.0, end_time=4.0))
    ok = quiet_left == 0 and vt._q.qsize() == 1
    print(f"{'OK  ' if ok else 'FAIL'} щелчок не идёт в whisper, речь идёт (в очереди {vt._q.qsize()} из 1)")
    return 0 if ok else 1


def check_session_report(bot, cfg) -> int:
    """Итоги сессии: время считается от конца речи, голос клона и субтитр отмечаются, итог — в JSON.

    Раньше цифры жили только в отладочном логе, и после теста их собирали со скриншотов."""
    import queue
    import threading
    import time
    from live_transcriber.session_stats import SessionStats

    bad = 0
    tone = (np.sin(np.arange(16000) * 0.05) * 0.3).astype(np.float32)

    # --- своя речь: whisper → перевод → озвучка целиком, отметка голоса
    vt = bot.VoiceTranslator.__new__(bot.VoiceTranslator)
    vt.cfg, vt.debug = cfg, False
    log = []
    vt._on_status = vt._on_debug = log.append
    vt._q, vt._speak_q = queue.Queue(), queue.Queue()
    vt._spec, vt._spec_lock = {}, threading.Lock()
    vt.spec_drafts = vt.spec_used = 0
    vt._stop, vt._stop_lock = threading.Event(), threading.Lock()
    vt._lock, vt.streams = threading.Lock(), {}     # Стоп отпускает потоки собеседников и модели
    vt._speaker_thread = vt._thread = None
    vt._transcriber, vt._to_ja = FakeASR("Иду на точку."), FakeJa()
    vt._output = vt._overlay = None
    vt._warned_quiet = vt._warned_slow = True
    vt.stats = SessionStats()
    vt.get_vc = lambda: None
    vt.cfg.discord.tts_streaming = False

    class FakeTTS:
        last_error = ""
        def synth(self, text):
            time.sleep(0.05)
            return b"\x00" * 4800
    vt._tts = FakeTTS()
    vt.player = None
    played = []
    vt.play_local = played.append

    seg = bot.SpeechSegment(audio=tone.copy(), start_time=3.0, end_time=4.0, tail_s=0.8)
    job = bot.UserJob(bot.LOCAL_ME_ID, "я", "ru", seg)
    job.queued_at = time.perf_counter()
    time.sleep(0.02)
    job.picked_at = time.perf_counter()
    vt._process(job)
    vt._speak_q.put(None)
    vt._speak_loop(None)

    rec = vt.stats.mine[0] if vt.stats.mine else {}
    ok = (len(played) == 1 and rec.get("tts") == "целиком" and rec.get("wait_s") == 0.8
          and rec.get("voice_s", 0) >= 0.8 + 0.05 and rec.get("queue_s", 0) >= 0.02
          and rec.get("asr_s") is not None and rec.get("tr_s") is not None)
    print(f"{'OK  ' if ok else 'FAIL'} своя фраза: голос через {rec.get('voice_s', 0):.2f}с от конца речи "
          f"(пауза {rec.get('wait_s')}, очередь {rec.get('queue_s', 0):.2f}, синтез {rec.get('synth_s', 0):.2f}, "
          f"{rec.get('tts')})")
    bad += not ok

    # --- собеседник: whisper → перевод → субтитр, номер голоса
    class FakeTr:
        def translate(self, text): return "ru:" + text
    vt._translator, vt._on_line = FakeTr(), (lambda e: None)
    vt._diar = None
    vt._transcriber = FakeASR("いくよ")
    vt._label_speaker = lambda j: "собеседник:2"
    pseg = bot.SpeechSegment(audio=tone.copy(), start_time=9.0, end_time=10.0, tail_s=0.5,
                             pre_audio=tone[:4800].copy(), post_audio=tone[:4800].copy())
    pjob = bot.UserJob(bot.LOCAL_PEER_ID, "собеседник", "ja", pseg)
    vt._process(pjob)
    prec = vt.stats.peer[0] if vt.stats.peer else {}
    ok = (prec.get("label") == "собеседник:2" and prec.get("shown_s", 0) >= 0.5 and prec.get("tr_s") is not None
          and vt._transcriber.lens == [len(tone) + 9600])
    print(f"{'OK  ' if ok else 'FAIL'} собеседник: субтитр через {prec.get('shown_s', 0):.2f}с от конца речи, "
          f"голос {prec.get('label')}, в whisper с запасом ({vt._transcriber.lens} сэмплов)")
    bad += not ok

    # --- остановка: итог в лог один раз и в JSON сессии
    class FakeOut:
        def __init__(self): self.meta, self.finalized = {}, 0
        def finalize(self): self.finalized += 1
    vt._output = FakeOut()
    log.clear()
    vt.stop()
    vt.stop()
    head = [m for m in log if str(m).startswith("ИТОГИ СЕССИИ")]
    st = vt._output.meta.get("stats", {})
    ok = (len(head) == 1 and vt._output.finalized == 1 and st.get("mine", {}).get("phrases") == 1
          and st.get("peer", {}).get("voices") == {"собеседник:2": 1}
          and all(not k.startswith("_") for r in st.get("mine_phrases", []) for k in r)
          and any("От конца фразы до голоса клона" in str(m) for m in log))
    print(f"{'OK  ' if ok else 'FAIL'} остановка: итог напечатан {len(head)} раз, в JSON "
          f"{st.get('mine', {}).get('phrases')} своя фраза и {st.get('peer', {}).get('phrases')} чужая, "
          f"без служебных полей")
    bad += not ok
    for line in log:
        print("      " + str(line))
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
