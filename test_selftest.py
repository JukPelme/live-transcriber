"""Тест самопроверки (selftest_discord.py): расчёты вердикта и сухой прогон всего сценария.

Сухой прогон: настоящие VoiceTranslator, его потоки, итоги и файл сессии, а вместо моделей —
заглушки (whisper, перевод, клон) и простой VAD по громкости. Так ошибка в самом скрипте не
всплывёт впервые на машине человека после минуты загрузки моделей.

Запуск: python test_selftest.py   (torch, faster-whisper, tkinter подменены заглушками)
"""

from __future__ import annotations

import importlib.machinery
import io
import os
import sys
import tempfile
import time
import types
import wave
from contextlib import redirect_stdout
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


def tone(sec: float, sr: int = 16000) -> np.ndarray:
    return (np.sin(np.arange(int(sec * sr)) * 0.05) * 0.3).astype(np.float32)


# Диалог-заглушка: две «реплики» по 1 с на местах первых двух реплик настоящего файла
def fake_decode(path, sampling_rate=16000):
    x = np.zeros(int(7.0 * sampling_rate), dtype=np.float32)
    for a, b in ((0.5, 2.15), (3.15, 6.67)):
        x[int(a * sampling_rate):int(b * sampling_rate)] = tone(b - a, sampling_rate)[: int(b * sampling_rate) - int(a * sampling_rate)]
    return x


stub("torch", hub=types.SimpleNamespace(load=lambda *a, **k: (None, None)),
     cuda=types.SimpleNamespace(is_available=lambda: False))
stub("faster_whisper", WhisperModel=object, decode_audio=fake_decode)
tk = stub("tkinter", Tk=object, Toplevel=object, Label=object, StringVar=object)
stub("tkinter.font")
tk.font = sys.modules["tkinter.font"]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import selftest_discord as st  # noqa: E402


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


def check_helpers() -> int:
    bad = 0
    bad += ok(st.similarity(["Иду на мид."], ["иду на мид"]) == 1.0 and st.similarity(["а"], []) == 0.0,
              "сверка текста: регистр и знаки не важны, пусто = 0")
    hits = dict(st.dict_hits(["Рэт Кинг на миде", "Я возьму рифт", "Мид-босс скоро", "Мало душ"]))
    bad += ok(hits["Рэт Кинг"] and hits["рифт"] and hits["мидбосс"] and hits["души"] and not hits["Хейз"],
              f"словарь в субтитрах: {sum(hits.values())} из {len(hits)} (ждём 4)")
    # Номера голосов модель выбирает сама: A мог стать «:2» — сопоставление обязано это учесть
    labeled = [(0.5, "собеседник:2"), (3.2, "собеседник:1"), (7.7, "собеседник:2"), (10.3, "собеседник:2")]
    hit, total, mapping = st.diar_accuracy(labeled)
    bad += ok(hit == 3 and total == 4 and mapping == {"собеседник:1": "B", "собеседник:2": "A"},
              f"голоса: верно {hit} из {total}, номера {mapping}")
    bad += ok(st.line_of(0.2) == 0 and st.line_of(3.0) == 1 and st.line_of(40.0) == -1, "фраза → реплика по времени")
    x = st.to_16k_mono(np.zeros(4800 * 2, dtype=np.int16).tobytes())
    bad += ok(x.shape == (1600,) and x.dtype == np.float32, f"48 кГц стерео → 16 кГц моно: {x.shape}")

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.wav"
        clone = (np.full((48000, 2), 8000, dtype=np.int16)).tobytes()     # 1 с «голоса клона»
        dur = st.timeline_wav(p, [(0.0, tone(1.0))], [(2.0, clone)])
        with wave.open(str(p)) as w:
            y = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2)
        left_on = np.abs(y[: 48000, 0]).max() > 1000 and np.abs(y[: 48000, 1]).max() == 0
        right_on = np.abs(y[96000:144000, 1]).max() > 1000 and np.abs(y[96000:144000, 0]).max() == 0
        bad += ok(abs(dur - 3.5) < 0.01 and left_on and right_on,
                  f"WAV: {dur:.1f} с, слева сказанное (0–1 с), справа клон (2–3 с)")

    head = (ROOT / "selftest" / "ja_dialog.ogg").read_bytes()[:4]
    size = (ROOT / "selftest" / "ja_dialog.ogg").stat().st_size
    bad += ok(head == b"OggS" and 20_000 < size < 200_000, f"японский диалог на месте: {size} байт, Ogg")
    bad += ok(len(st.DIALOG_LINES) == 7 and {w for w, *_ in st.DIALOG_LINES} == {"A", "B"},
              "диалог: 7 реплик двух голосов")
    return bad


class EnergyVAD:
    """VAD по громкости вместо Silero: речь — громче порога, фраза закрыта после silence_s тишины."""

    def __init__(self, silence_s=0.5, min_speech_s=0.3, sample_rate=16000, **kw):
        self.silence_s, self.min_speech_s, self.sr = silence_s, min_speech_s, sample_rate
        self.turn_detector, self.turn_cuts = None, 0
        self._speech_start, self._buf, self._sil, self._n = None, [], 0, 0

    def process_frame(self, frame):
        t = self._n / self.sr
        self._n += len(frame)
        loud = float(np.sqrt((frame * frame).mean())) > 0.02
        if loud:
            if self._speech_start is None:
                self._speech_start = t
            self._buf.append(frame)
            self._sil = 0
            return None
        if self._speech_start is None:
            return None
        self._buf.append(frame)
        self._sil += len(frame)
        if self._sil / self.sr >= self.silence_s:
            return self.flush()
        return None

    def flush(self):
        if self._speech_start is None:
            return None
        from live_transcriber.vad import SpeechSegment
        audio = np.concatenate(self._buf)[: -self._sil or None]
        seg = SpeechSegment(audio=audio, start_time=self._speech_start,
                            end_time=self._speech_start + len(audio) / self.sr, tail_s=self._sil / self.sr)
        self._speech_start, self._buf, self._sil = None, [], 0
        return seg if len(audio) / self.sr >= self.min_speech_s else None


def check_dry_run(diar: bool = False) -> int:
    """diar=True: в конфиге включено различение голосов собеседников (модель — заглушка)."""
    import live_transcriber.config as cfg_mod
    import live_transcriber.discord_bot as bot
    import live_transcriber.llm_translator as lt
    import live_transcriber.tts_qwen as tq
    import live_transcriber.turn_detector as td

    class FakeASR:
        language, beam_size, initial_prompt, _last_text = "ja", 3, None, ""

        def load(self):
            pass

        def transcribe(self, audio, sample_rate, start_time, end_time):
            text = "Иду на мид." if self.language == "ru" else "ラットキングがミッドに来てるよ！"
            return types.SimpleNamespace(text=text, confidence=-0.3, start_time=start_time, end_time=end_time,
                                         language=self.language)

    class FakeLLM:
        def __init__(self, base_url="", model="", provider="", **kw):
            self.base_url, self.model, self.provider = base_url, model, provider
            self.api_key, self.last_error, self.cache_hits, self.cache_max_chars = "k", "", 0, 24
            self.tgt = kw.get("tgt_lang", "ru")

        def load(self):
            pass

        def translate(self, text, commit=True):
            time.sleep(0.05)
            return ("ja:" if self.tgt == "ja" else "Рэт Кинг на миде: ") + text

        def remember(self, text, out):
            pass

    class FakeTTS:
        can_stream, env_note, last_error, engine = False, "", "", "faster"

        def __init__(self, *a, **k):
            self.lang, self.resolved_name = "Japanese", "клон"

        def load(self):
            return True

        def synth(self, text):
            time.sleep(0.05)
            x = (np.sin(np.arange(int(0.6 * 48000)) * 0.05) * 9000).astype(np.int16)
            return np.repeat(x, 2).tobytes()

    class FakeDiar:
        """Различение голосов: реплики по очереди первому и второму голосу."""
        last_ms = 1.0

        def __init__(self, **kw):
            self.n = 0

        def load(self):
            pass

        def speakers(self, audio):
            self.n += 1
            return [self.n % 2], None

    saved = (bot.SileroVAD, bot.make_transcriber, bot.probe_connection, lt.LLMTranslator, tq.QwenCloneTTS,
             td.make_turn_detector, st.MINE, st.wait_quiet)
    saved_cfg, saved_dn = cfg_mod.load_config, sys.modules.get("live_transcriber.diarizer_nemotron")
    if diar:
        def load_with_diar(*a, **k):
            c = saved_cfg(*a, **k)
            c.discord.peer_diarization = True
            return c

        cfg_mod.load_config = load_with_diar
        stub("live_transcriber.diarizer_nemotron", NemotronDiarizer=FakeDiar)
    bot.SileroVAD = EnergyVAD
    bot.make_transcriber = lambda cfg_t: FakeASR()
    bot.probe_connection = lambda *a, **k: {"host": "openrouter.ai", "connect_s": 0.01, "dns_s": 0.0,
                                            "tcp_s": 0.0, "tls_s": 0.01}
    lt.LLMTranslator = FakeLLM
    tq.QwenCloneTTS = FakeTTS
    td.make_turn_detector = lambda vad_cfg, log=None: None
    st.MINE = [("Иду на мид.", 1.2), ("Прикрой.", 1.2)]
    fast_wait = saved[7]
    st.wait_quiet = lambda vt, player, quiet_s=4.0, limit_s=90.0: fast_wait(vt, player, quiet_s=1.5, limit_s=30)

    bad = 0
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        argv = sys.argv
        sys.argv = ["selftest_discord.py", "-c", str(ROOT / "config-discord.yaml"), "--no-window-settings"]
        buf = io.StringIO()
        t0 = time.time()
        try:
            with redirect_stdout(buf):
                code = st.main()
        except Exception as e:  # noqa: BLE001
            code = f"{type(e).__name__}: {e}"
        finally:
            sys.argv = argv
            os.chdir(cwd)
            (bot.SileroVAD, bot.make_transcriber, bot.probe_connection, lt.LLMTranslator, tq.QwenCloneTTS,
             td.make_turn_detector, st.MINE, st.wait_quiet) = saved
            cfg_mod.load_config = saved_cfg
            if saved_dn is not None:
                sys.modules["live_transcriber.diarizer_nemotron"] = saved_dn
            else:
                sys.modules.pop("live_transcriber.diarizer_nemotron", None)
        text = buf.getvalue()
        files = sorted(p.name for p in (Path(d) / "sessions").glob("*")) if (Path(d) / "sessions").exists() else []
        bad += ok(code == 0, f"сухой прогон завершился: код {code}, {time.time() - t0:.0f} с")
        bad += ok(any(f.startswith("selftest_") and f.endswith(".wav") for f in files)
                  and any(f.startswith("selftest_") and f.endswith(".json") for f in files),
                  f"файлы: {files}")
        bad += ok("ИТОГИ СЕССИИ" in text and "САМОПРОВЕРКА — ВЕРДИКТ" in text, "итоги и вердикт напечатаны")
        bad += ok("клон заговорил на 2 из 2" in text, "клон заговорил на обе свои фразы")
        if diar:
            # Стоп отпускает модели (память, 01.11): включено ли различение, вердикт знает и после него
            bad += ok("голоса собеседников: верно" in text and "различение голосов выключено" not in text,
                      "различение голосов включено: вердикт считает верные номера голосов")
        else:
            bad += ok("различение голосов выключено" in text and "словарь игры в субтитрах" in text,
                      "вердикт по собеседникам: словарь и различение голосов")
        if bad or os.environ.get("SHOW_SELFTEST"):     # SHOW_SELFTEST=1 — показать вывод целиком
            print(text[-4000:])
    return bad


def main() -> int:
    bad = check_helpers() + check_dry_run() + check_dry_run(diar=True)
    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
