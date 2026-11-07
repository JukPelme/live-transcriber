"""Тест стримового перевода: итоги сессии (куда делась речь, задержка субтитра) и промежуточные субтитры.

Зачем. Стрим 09.10 показал ~45% сказанного (115 русских символов в минуту против 262 в полных
переводах её стримов), а где терялось остальное, не видно: VAD, фильтры чата и голоса, очередь и
whisper выкидывали речь молча. Теперь каждая причина считается в секундах и попадает в итог и в JSON.
Промежуточные субтитры — как в Discord: треть речи стримерши шла кусками от 4.5 до 10 с.

Запуск: python test_stream_report.py   (torch, tkinter, faster-whisper подменены заглушками)
"""

from __future__ import annotations

import importlib.machinery
import queue
import sys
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


class _Scalar:
    def __init__(self, v): self._v = v
    def item(self): return self._v


class FakeSilero:
    """Вероятность речи по сценарию, по одному значению на окно 512 сэмплов."""

    def __init__(self, probs): self.probs, self.i = probs, 0

    def __call__(self, chunk, sr):
        p = self.probs[self.i] if self.i < len(self.probs) else 0.0
        self.i += 1
        return _Scalar(p)

    def eval(self): return self
    def reset_states(self): pass


SILERO = {"m": FakeSilero([])}
stub("torch", hub=types.SimpleNamespace(load=lambda *a, **k: (SILERO["m"], None), get_dir=lambda: "/nonexistent-torch-hub"),
     from_numpy=lambda x: types.SimpleNamespace(float=lambda: x),
     cuda=types.SimpleNamespace(is_available=lambda: False))
stub("faster_whisper", WhisperModel=object)
tk = stub("tkinter", Tk=object, Toplevel=object, Label=object, StringVar=object)
stub("tkinter.font")
tk.font = sys.modules["tkinter.font"]
sys.path.insert(0, str(ROOT / "src"))

import live_transcriber.pipeline as pl  # noqa: E402
import live_transcriber.transcriber as trm  # noqa: E402
from live_transcriber.config import load_config  # noqa: E402
from live_transcriber.session_stats import SessionStats  # noqa: E402
from live_transcriber.vad import SileroVAD, SpeechSegment  # noqa: E402

SR = 16000
TONE = (np.sin(np.arange(SR * 10) * 0.05) * 0.3).astype(np.float32)


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


def seg(start: float, dur: float, tail: float = 0.5, quiet: bool = False) -> SpeechSegment:
    audio = np.zeros(int(dur * SR), dtype=np.float32) if quiet else TONE[:int(dur * SR)].copy()
    return SpeechSegment(audio=audio, start_time=start, end_time=start + dur, tail_s=tail)


# ------------------------------------------------------------------ whisper: причины
class WSeg:
    def __init__(self, text, lp, start, end):
        self.text, self.avg_logprob, self.start, self.end = text, lp, start, end


class WModel:
    def __init__(self): self.segs = []

    def transcribe(self, audio, **kw):
        return iter(self.segs), types.SimpleNamespace(language="ja")


def check_whisper() -> int:
    bad = 0
    tr = trm.WhisperTranscriber(model_name="x", device="cpu", language="ja",
                                initial_prompt="配信、アンチ、クロヱ。", rolling_context=False)
    tr._model = WModel()
    audio = np.zeros(SR, dtype=np.float32)

    def run(*segs):
        tr._model.segs = list(segs)
        return tr.transcribe(audio, SR, 0.0, 1.0)

    r = run()
    bad += ok(r is None and tr.last_reject == trm.REJECT_EMPTY, f"пусто → «{tr.last_reject}»")
    r = run(WSeg("あー", -1.4, 0.0, 1.5), WSeg("うーん", -1.2, 1.5, 2.0))
    bad += ok(r is None and tr.last_reject == trm.REJECT_LOWCONF
              and abs(tr.last_drops.get(trm.REJECT_LOWCONF, 0) - 2.0) < 1e-6,
              f"всё с низкой уверенностью → «{tr.last_reject}», {tr.last_drops}")
    r = run(WSeg("えっと", -1.3, 0.0, 1.5), WSeg("ナイス、ガーディアン折れた", -0.3, 1.5, 4.0))
    bad += ok(r is not None and r.text == "ナイス、ガーディアン折れた" and tr.last_reject == ""
              and tr.last_drops == {trm.REJECT_LOWCONF: 1.5},
              f"кусок с низкой уверенностью отсеян, фраза осталась: {tr.last_drops}")
    r = run(WSeg("はい はい はい はい", -0.2, 0.0, 2.0))
    bad += ok(r is None and tr.last_reject == trm.REJECT_LOOP, f"петля → «{tr.last_reject}»")
    r = run(WSeg("字幕：わらび", -0.2, 0.0, 1.0))
    bad += ok(r is None and tr.last_reject == trm.REJECT_HALLUCINATION, f"титры → «{tr.last_reject}»")
    run(WSeg("今日はミッド行くわ、よろしく", -0.2, 0.0, 2.0))
    r = run(WSeg("よろしく", -0.2, 0.0, 1.0))
    bad += ok(r is None and tr.last_reject == trm.REJECT_ECHO, f"кусок прошлой фразы → «{tr.last_reject}»")
    r = run(WSeg("配信、アンチ、クロヱ", -0.7, 0.0, 1.0))
    bad += ok(r is None and tr.last_reject == trm.REJECT_PROMPT_ECHO, f"подсказка неуверенно → «{tr.last_reject}»")
    return bad


# ------------------------------------------------------------------ VAD: обрывки
def check_vad_short() -> int:
    n_speech = int(0.2 * SR / 512)          # 0.2 с речи — короче min_speech_s 0.3
    SILERO["m"] = FakeSilero([0.9] * n_speech + [0.0] * 40)
    vad = SileroVAD(threshold=0.2, min_speech_s=0.3, silence_s=0.5, soft_cut_s=0.0, max_speech_s=0.0,
                    sample_rate=SR)
    out = [vad.process_frame(TONE[i * 512:(i + 1) * 512]) for i in range(n_speech + 40)]
    return ok(all(s is None for s in out) and vad.short_dropped == 1 and 0.15 < vad.short_dropped_s < 0.25,
              f"обрывок {vad.short_dropped_s:.2f} с выкинут и посчитан ({vad.short_dropped})")


# ------------------------------------------------------------------ пайплайн
class FakeASR:
    def __init__(self):
        self.script, self.calls = [], []
        self._last_text, self.last_reject, self.last_drops = "", "", {}

    def transcribe(self, audio, sample_rate, start_time, end_time):
        self.lens = getattr(self, "lens", []) + [len(audio)]
        text, reject, drops = self.script.pop(0) if self.script else ("テスト", "", {})
        if text == "BOOM":
            raise RuntimeError("cuda упала")
        self.calls.append((round(start_time, 2), round(end_time, 2)))
        self.last_reject, self.last_drops = reject, dict(drops)
        if text is None:
            return None
        self._last_text = text
        return types.SimpleNamespace(text=text, language="ja", start_time=start_time, end_time=end_time,
                                     confidence=-0.3)


class FakeTr:
    def __init__(self): self.calls, self.last_error = [], ""
    def translate(self, text, commit=True): self.calls.append((text, commit)); return "ru:" + text
    def remember(self, text, out): pass


class FakeNLLB:
    def __init__(self): self.calls = []
    def translate(self, text): self.calls.append(text); return "nllb:" + text


class FakeOverlay:
    alive = True

    def __init__(self): self.pushed = []
    def push(self, translation, original="", key=None, interim=False):
        self.pushed.append((translation, key, interim))


class FakeOutput:
    def __init__(self): self.meta, self.segments, self._rich_console, self.finalized = {}, [], None, 0
    def add_segment(self, s): self.segments.append(s)
    def finalize(self): self.finalized += 1; return "sessions/stream_test.json"
    @property
    def segment_count(self): return len(self.segments)


class FakeEmb:
    def embed(self, audio): return np.ones(4, dtype=np.float32)


class FakeProfile:
    threshold = 0.35

    def __init__(self, answer): self.answer, self.calls = answer, 0

    def trim(self, embedder, audio, thr):
        self.calls += 1
        return self.answer(audio)


class FakeEnroller:
    seconds, min_seconds, done = 0.0, 20.0, False

    def __init__(self): self.added = 0
    def add(self, audio, sr): self.added += 1


def make(cfg):
    p = pl.Pipeline.__new__(pl.Pipeline)
    p.config = cfg
    p._running, p._paused, p._debug = True, False, False
    p.log = []
    p._on_status = p.log.append
    p._on_segment = None
    p._last_mt_error = ""
    p._audio_queue, p._speech_queue = queue.Queue(maxsize=500), queue.Queue(maxsize=50)
    p._chat, p._t0_wall = None, 0.0
    p._embedder = p._profile = p._enroller = None
    p.chat_hits = p.dropped_segments = 0
    p._transcriber, p._translator, p._diarizer = FakeASR(), FakeTr(), None
    p._overlay, p._output = FakeOverlay(), FakeOutput()
    p.stats, p._lost_frames_s = SessionStats(), 0.0
    p._interim_done, p.interims_shown = set(), 0
    p._vad = None
    return p


def check_report(cfg) -> int:
    bad = 0
    # 1. Обычная фраза: задержка по этапам от конца речи, субтитр с ключом фразы
    p = make(cfg)
    t0 = time.perf_counter()
    s1 = seg(5.0, 2.0, tail=0.5)
    s1.pre_audio, s1.post_audio = TONE[:4800].copy(), TONE[:4800].copy()     # запас 0.3 с (vad.pre_roll_s)
    p._process_segment(s1, queued_at=t0, picked_at=t0 + 0.02)
    rec = p.stats.peer[0] if p.stats.peer else {}
    bad += ok(getattr(p._transcriber, "lens", None) == [2 * SR + 9600] and rec.get("dur") == 2.0,
              f"в whisper фраза с запасом до и после ({getattr(p._transcriber, 'lens', None)}), в итогах — только речь "
              f"({rec.get('dur')} с)")
    bad += ok(rec.get("wait_s") == 0.5 and abs(rec.get("queue_s", 0) - 0.02) < 1e-6 and rec.get("dur") == 2.0
              and rec.get("asr_s") is not None and rec.get("tr_s") is not None and rec.get("shown_s", 0) >= 0.5,
              f"фраза: пауза {rec.get('wait_s')}, очередь {rec.get('queue_s', 0):.2f}, показ через {rec.get('shown_s', 0):.2f} с")
    bad += ok(p._overlay.pushed == [("ru:テスト", ("stream", 5.0), False)] and len(p._output.segments) == 1,
              "субтитр с ключом фразы, реплика в файле сессии")

    # 2. Whisper выкинул фразу целиком и кусок фразы
    p._transcriber.script = [(None, trm.REJECT_HALLUCINATION, {}), ("ナイス", "", {trm.REJECT_LOWCONF: 1.5})]
    p._process_segment(seg(10.0, 3.0))
    p._process_segment(seg(20.0, 4.0))
    d = p.stats.drops
    bad += ok(d.get(trm.REJECT_HALLUCINATION) == (1, 3.0) and d.get(trm.REJECT_LOWCONF) == (1, 1.5)
              and p.stats.peer[-1]["dur"] == 2.5,
              f"whisper: целиком {d.get(trm.REJECT_HALLUCINATION)}, кусок {d.get(trm.REJECT_LOWCONF)}, показано 2.5 из 4 с")

    # 3. Фильтр голоса: выкинул чужой голос; обрезал края — ключ фразы прежний (по началу до обрезки)
    p = make(cfg)
    cfg.speaker.enabled = True
    try:
        p._embedder, p._profile = FakeEmb(), FakeProfile(lambda a: (None, 0.0, 0.0, 0.12))
        p._process_segment(seg(30.0, 3.0))
        bad += ok(p.stats.drops.get("чужой голос") == (1, 3.0) and p.dropped_segments == 1
                  and not p._transcriber.calls and any("пропуск" in m for m in p.log),
                  f"чужой голос выкинут до whisper: {p.stats.drops.get('чужой голос')}")
        p._profile = FakeProfile(lambda a: (a[SR:3 * SR], 1.0, 3.0, 0.6))
        p._process_segment(seg(40.0, 4.0))
        bad += ok(p.stats.drops.get("чужой голос по краям") == (1, 2.0)
                  and p._transcriber.calls[-1] == (41.0, 43.0)
                  and p._overlay.pushed[-1][1] == ("stream", 40.0),
                  f"края обрезаны (2 с), whisper получил 41–43 с, ключ субтитра по началу 40.0")
        # Окна похожести по 1.5 с с шагом 0.5 — края своей же фразы бывают «чужими» на полсекунды.
        # Такую мелочь не режем: обрезка меньше 0.8 с съедала бы концы слов стримерши
        p._profile = FakeProfile(lambda a: (a[SR // 4:], 0.25, 3.0, 0.6))
        p._process_segment(seg(50.0, 3.0))
        bad += ok(p._transcriber.calls[-1] == (50.0, 53.0) and p.stats.drops.get("чужой голос по краям") == (1, 2.0),
                  f"«чужие» 0.25 с на краю не режутся: whisper получил {p._transcriber.calls[-1]}")
    finally:
        cfg.speaker.enabled = False

    # 4. Озвучка чата без профиля голоса — выкинута и посчитана
    p = make(cfg)
    p._t0_wall = 1000.0
    p._chat = types.SimpleNamespace(recent=lambda a, b: [types.SimpleNamespace(t_wall=1000.0 + 50.0 - cfg.twitch.delay_s,
                                                                                text="こんにちは")])
    p._process_segment(seg(50.0, 2.0))
    bad += ok(p.stats.drops.get("озвучка чата") == (1, 2.0) and p.chat_hits == 1 and not p._transcriber.calls,
              f"озвучка чата: {p.stats.drops.get('озвучка чата')}")

    # 5. Очередь переполнена — фраза пропадает, но уже не молча
    p = make(cfg)
    p._speech_queue = queue.Queue(maxsize=1)
    p._speech_queue.put(pl._Job(seg(1.0, 1.0)))
    p._enqueue(seg(2.0, 1.5))
    bad += ok(p.stats.drops.get("очередь переполнена") == (1, 1.5), "переполненная очередь посчитана")

    # 6. Пауза и потерянные кадры
    p = make(cfg)
    p._paused = True
    p._on_audio_frame(np.zeros(480, dtype=np.float32))
    p._paused = False
    p._audio_queue = queue.Queue(maxsize=1)
    p._on_audio_frame(np.zeros(480, dtype=np.float32))
    p._on_audio_frame(np.zeros(480, dtype=np.float32))
    bad += ok(abs(p.stats.paused_s - 0.03) < 1e-9 and abs(p._lost_frames_s - 0.03) < 1e-9,
              f"пауза {p.stats.paused_s:.2f} с, потеряно кадров {p._lost_frames_s:.2f} с")

    # 7. Итог: в лог и в JSON, с обрывками VAD и потерянными кадрами
    p = make(cfg)
    p._process_segment(seg(1.0, 6.0))
    p._transcriber.script = [(None, trm.REJECT_EMPTY, {})]
    p._process_segment(seg(9.0, 2.0))
    p._vad = types.SimpleNamespace(short_dropped=3, short_dropped_s=0.6, min_speech_s=0.3)
    p._lost_frames_s = 0.5
    p._report()
    st = p._output.meta.get("stats", {})
    sp = st.get("speech", {})
    bad += ok(sp.get("shown_s") == 6.0 and sp.get("dropped_s") == 3.1 and sp.get("shown_share") == round(6 / 9.1, 3)
              and set(st.get("dropped", {})) == {trm.REJECT_EMPTY, "обрывки короче 0.3 с", "кадры не влезли в очередь"},
              f"JSON: показано {sp.get('shown_s')} с, выкинуто {sp.get('dropped_s')} с, доля {sp.get('shown_share')}")
    bad += ok(any(m.startswith("Речь стрима:") for m in p.log) and any("до субтитров дошло 6 с из 9" in m for m in p.log),
              "итог в логе: «Речь стрима», «до субтитров дошло 6 с из 9»")
    for m in p.log:
        print("      " + m)
    return bad


def check_interim(cfg) -> int:
    bad = 0
    # 1. Кусок в очередь — только когда оверлей жив, очередь пуста, звук не тишина и не пауза
    p = make(cfg)
    p._on_interim(seg(5.0, 2.5))
    queued = p._speech_queue.qsize()
    p._on_interim(seg(5.0, 5.0))                     # очередь уже не пуста
    p2 = make(cfg)
    p2._on_interim(seg(5.0, 2.5, quiet=True))
    p2._overlay.alive = False
    p2._on_interim(seg(5.0, 2.5))
    p2._overlay.alive, p2._paused = True, True
    p2._on_interim(seg(5.0, 2.5))
    job = p._speech_queue.get_nowait()
    bad += ok(queued == 1 and p._speech_queue.empty() and job.interim and p2._speech_queue.empty(),
              "в очередь только при живом оверлее, пустой очереди, речи и без паузы")

    # 2. Промежуточный субтитр: без следов в памяти whisper, контексте перевода, файле и итогах
    p = make(cfg)
    p._transcriber._last_text = "前のフレーズ"
    p._transcriber.script = [("まず左を", "", {})]
    s2 = seg(5.0, 2.5)
    s2.pre_audio = TONE[:4800].copy()                       # запас 0.3 с до начала (vad.pre_roll_s)
    p._interim(s2)
    bad += ok(getattr(p._transcriber, "lens", None) == [int(2.5 * SR) + 4800],
              f"в whisper промежуточный кусок с запасом до начала ({getattr(p._transcriber, 'lens', None)})")
    bad += ok(p._overlay.pushed == [("ru:まず左を", ("stream", 5.0), True)] and p._translator.calls == [("まず左を", False)]
              and p._transcriber._last_text == "前のフレーズ" and not p._output.segments and not p.stats.peer
              and p.interims_shown == 1,
              "промежуточный: тусклый субтитр, commit=False, память whisper откатана, в файл и итоги не попал")

    # 3. Итог встаёт на место промежуточного, поздний кусок итог не затирает
    p._transcriber.script = [("まず左を切って", "", {})]
    p._process_segment(seg(5.0, 6.0))
    p._transcriber.script = [("まず左", "", {})]
    p._interim(seg(5.0, 2.5))
    bad += ok(p._overlay.pushed[-1] == ("ru:まず左を切って", ("stream", 5.0), False) and len(p._overlay.pushed) == 2,
              "итог заменил промежуточный по ключу, поздний кусок не показан")

    # 4. Фильтр голоса отверг кусок — субтитра нет, в итоги и лог не пишется
    p = make(cfg)
    cfg.speaker.enabled = True
    try:
        p._embedder, p._profile = FakeEmb(), FakeProfile(lambda a: (None, 0.0, 0.0, 0.1))
        p._interim(seg(5.0, 2.5))
        bad += ok(not p._overlay.pushed and not p.stats.drops and p.dropped_segments == 0 and not p.log
                  and not p._transcriber.calls, "чужой голос в куске: не показан и не посчитан")
        # 5. Пока пишется голос стримера — промежуточных нет, запись их не видит
        p._profile, p._enroller = None, FakeEnroller()
        p._interim(seg(9.0, 2.5))
        bad += ok(not p._overlay.pushed and p._enroller.added == 0, "во время записи голоса промежуточных нет")
    finally:
        cfg.speaker.enabled = False

    # 6. Переводчик NLLB (без commit) — промежуточный всё равно переведён
    p = make(cfg)
    p._translator = FakeNLLB()
    p._interim(seg(5.0, 2.5))
    bad += ok(p._overlay.pushed and p._overlay.pushed[0][0] == "nllb:テスト", "NLLB: промежуточный переведён")

    # 7. Рабочий поток: ошибка одной фразы поток не убивает; промежуточный уходит в _interim, а не в итог
    p = make(cfg)
    p._transcriber.script = [("BOOM", "", {}), ("いくよ、ミッド", "", {})]
    seen = []
    p._interim = lambda s: seen.append(s.start_time)
    p._speech_queue.put(pl._Job(seg(1.0, 1.0)))
    p._speech_queue.put(pl._Job(seg(3.0, 2.5), interim=True))
    p._speech_queue.put(pl._Job(seg(3.0, 4.0)))
    p._speech_queue.put(None)
    p._worker_loop()
    bad += ok(any("ошибка обработки фразы" in m for m in p.log) and seen == [3.0] and len(p.stats.peer) == 1
              and p._overlay.pushed[-1] == ("ru:いくよ、ミッド", ("stream", 3.0), False),
              "поток пережил ошибку, кусок ушёл в промежуточные, итог показан")
    # ...а сам промежуточный уступает: в очереди ждёт итог — кусок не распознаём
    p = make(cfg)
    p._speech_queue.put(pl._Job(seg(3.0, 4.0)))
    p._interim(seg(3.0, 2.5))
    bad += ok(not p._overlay.pushed and not p._transcriber.calls, "итог в очереди — промежуточный пропущен")
    return bad


def check_translator_crash(cfg) -> int:
    """Переводчик упал ошибкой кода: субтитр идёт оригиналом, причина — в лог один раз.

    Ошибки сети переводчик ловит сам (last_error), сюда долетают только баги — раньше без --debug
    их глотали молча, и субтитры просто шли по-японски."""
    p = make(cfg)

    class BrokenTr:
        last_error = ""

        def translate(self, text, commit=True):
            raise TypeError("translate() got an unexpected keyword argument")

    p._translator = BrokenTr()
    p._process_segment(seg(60.0, 2.0))
    p._process_segment(seg(63.0, 2.0))
    said = [m for m in p.log if "Перевод упал" in m]
    return ok(len(said) == 1 and "TypeError" in said[0] and p._overlay.pushed[-1][0] == "テスト",
              f"сбой переводчика виден в логе один раз ({len(said)}), субтитр оригиналом")


def check_diarization_off() -> int:
    """Диаризация выключена (пресет стрима: один говорящий) — монитор источников не опрашивает Windows зря."""
    started = []

    class Monitor:
        def __init__(self, poll_interval=1.0): pass
        def start(self): started.append("монитор")
        def stop(self): pass

    class Diarizer:
        def __init__(self, **kw): started.append("диаризация")

    real = pl.SourceMonitor, pl.HybridDiarizer
    pl.SourceMonitor, pl.HybridDiarizer = Monitor, Diarizer
    try:
        cfg = load_config(str(ROOT / "config-stream.yaml"))
        cfg.output.console = False
        p = pl.Pipeline(cfg, keyboard=False, on_status=lambda m: None)
        p._start_diarization()
        off = (list(started), p._source_monitor, p._diarizer)
        cfg.diarization.enabled = True
        p._start_diarization()
        on = list(started)
    finally:
        pl.SourceMonitor, pl.HybridDiarizer = real
    return ok(off == ([], None, None) and on == ["монитор", "диаризация"],
              f"диаризация выкл — монитор не запущен ({off[0]}), вкл — запущен ({on})")


class ItemsTr(FakeTr):
    """Как LLMTranslator: extra_system — добавка в конец подсказки только этого запроса."""
    def translate(self, text, commit=True, extra_system=""):
        self.calls.append((text, commit, extra_system))
        return "ru:" + text


def check_game_items(cfg) -> int:
    """Предметы и способности из данных игры — в запрос той фразы, где прозвучали: и итог, и промежуточный.
    Обычная фраза — запрос как раньше. Весь список (12.7 тыс. знаков) в каждом запросе стоил на qwen3.5-9b
    ~$0.4 в час стрима вместо ~$0.1: повтор подсказки там не кэшируется (07.11)."""
    from live_transcriber.game_terms import load_game_terms
    from live_transcriber.llm_translator import GAME_ITEMS
    p = make(cfg)
    p._game, p._translator = load_game_terms("deadlock"), ItemsTr()
    p._transcriber.script = [("テスラバレット積んだ", "", {}), ("今日はありがとう", "", {}), ("ホロウポイント", "", {})]
    p._process_segment(seg(5.0, 2.0))
    p._process_segment(seg(9.0, 2.0))
    p._interim(seg(13.0, 2.5))
    calls, head = p._translator.calls, GAME_ITEMS.split("{")[0].strip()
    return ok(len(calls) == 3 and head in calls[0][2] and "テスラバレット = Тесла-пули" in calls[0][2]
              and calls[1][2] == "" and calls[2][1] is False and "ホロウポイント = Разрывник" in calls[2][2],
              "предмет — в конец подсказки своей фразы (и промежуточной), обычная фраза — без добавки: "
              f"{[(c[0], c[1], c[2].strip()[:70]) for c in calls]}")


def check_game_wiring() -> int:
    """Старт окна стрима: переводчику в подсказку — ручной словарь (герои, сокращения), а данные игры
    остаются в конвейере для фраз; в логе видно, как словарь подключён."""
    import tempfile
    import live_transcriber.llm_translator as lt
    made, log = [], []

    class Tr(ItemsTr):
        def __init__(self, **kw):
            super().__init__()
            self.kw, self.model, self.provider, self.base_url = kw, kw.get("model", ""), "", kw.get("base_url", "")
            made.append(self)

        def load(self): pass

    class Cap:
        def __init__(self, **kw): self.device_name, self.alive = "test", True
        def start(self): pass
        def stop(self): pass

    saved = pl.AudioCapture, pl.make_transcriber, pl.SileroVAD, lt.LLMTranslator
    pl.AudioCapture, pl.make_transcriber = Cap, (lambda c: types.SimpleNamespace(load=lambda: None))
    pl.SileroVAD = lambda **kw: types.SimpleNamespace(short_dropped_s=0.0, short_dropped=0, min_speech_s=0.3)
    lt.LLMTranslator = Tr
    try:
        cfg = load_config(str(ROOT / "config-stream.yaml"))
        cfg.overlay.enabled = cfg.twitch.enabled = cfg.speaker.enabled = cfg.diarization.enabled = False
        cfg.speaker.profile = ""
        cfg.output.dir, cfg.output.console, cfg.output.rich_console = tempfile.mkdtemp(), False, False
        p = pl.Pipeline(cfg, keyboard=False, on_status=log.append)
        p.start()
        game = getattr(p, "_game", None)
        p.stop()
    finally:
        pl.AudioCapture, pl.make_transcriber, pl.SileroVAD, lt.LLMTranslator = saved
    terms = made[0].kw.get("game_terms", "") if made else ""
    bad = ok("ヘイズ = Хейз" in terms and "呪いの遺物/カース = Проклятая реликвия" in terms and "テスラバレット" not in terms
             and len(terms) < 1700, f"в подсказке стрима герои и сокращения, без данных игры ({len(terms)} знаков)")
    bad += ok(game is not None and game.from_game_data > 300 and "Тесла-пули" in game.subtitle_terms("テスラバレット"),
              "данные игры — у конвейера, для фраз")
    said = [m for m in log if "Словарь игры" in str(m)]
    bad += ok(len(said) == 1 and "deadlock" in said[0] and "где прозвучали" in said[0], f"в логе: {said}")
    return bad


def check_config() -> int:
    s, d = load_config(str(ROOT / "config-stream.yaml")), load_config(str(ROOT / "config-discord.yaml"))
    return ok(s.overlay.interim_s == 2.5 and d.overlay.interim_s == 0.0,
              f"пресеты: стрим interim_s={s.overlay.interim_s}, Discord {d.overlay.interim_s} (там свой peer_interim_s)")


def main() -> int:
    cfg = load_config(str(ROOT / "config-stream.yaml"))
    cfg.diarization.enabled = False
    cfg.output.console = False
    cfg.speaker.enabled = False
    bad = check_whisper() + check_vad_short() + check_report(cfg) + check_interim(cfg) + check_config()
    bad += check_translator_crash(cfg) + check_diarization_off() + check_game_items(cfg) + check_game_wiring()
    print(f"\n{'ВСЁ OK' if not bad else f'ПРОВАЛОВ: {bad}'}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
