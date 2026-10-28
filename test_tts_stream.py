"""Тест потокового синтеза: клон начинает говорить, не дожидаясь конца фразы.

Без модели и без звуковой карты — синтез и устройство подменены. Проверяем ровно те места,
где потоковый путь может незаметно сломаться:
1. буфер перед стартом — без него при просадке видеокарты фраза заикается;
2. весь звук доходит до устройства, ничего не теряется на последнем куске;
3. усиление внутри фразы ПОСТОЯННО (иначе голос «дышит» посреди реплики);
4. выключенный режим и рантайм без стриминга откатываются на обычный синтез.

Запуск: python test_tts_stream.py
"""

from __future__ import annotations

import importlib.machinery
import sys
import threading
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

SR_BYTES = 48000 * 4          # байт на секунду звука (48 кГц, стерео, int16)


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def load_bot():
    stub("torch", hub=types.SimpleNamespace(load=lambda *a, **k: (None, None)),
         cuda=types.SimpleNamespace(is_available=lambda: False))
    stub("faster_whisper", WhisperModel=object)
    stub("tkinter", Tk=object, Toplevel=object, Label=object, StringVar=object)
    stub("tkinter.font")
    sys.modules["tkinter"].font = sys.modules["tkinter.font"]
    import live_transcriber.discord_bot as bot
    return bot


class FakeTTS:
    """Отдаёт куски по 0.25 с: первый тихий, остальные громкие — как реальная фраза."""

    def __init__(self, chunks=4, can_stream=True):
        self.chunks, self._can = chunks, can_stream
        self.stream_chunk = 6
        self.first_chunk_ms = 42.0
        self.last_error = ""
        self.calls_plain = 0

    @property
    def can_stream(self):
        return self._can

    def synth_stream(self, text):
        for i in range(self.chunks):
            level = 0.08 if i == 0 else 0.5          # начало тише — проверяем фиксацию усиления
            n = int(0.25 * 48000)
            mono = np.full(n, int(32767 * level), dtype=np.int16)
            yield np.repeat(mono, 2).tobytes()

    def synth(self, text):
        self.calls_plain += 1
        return np.repeat(np.full(48000, 1000, dtype=np.int16), 2).tobytes()


def make_player():
    from live_transcriber.local_audio import OutputPlayer, PLAY_SR
    p = OutputPlayer.__new__(OutputPlayer)
    p.volume, p.target_db, p.max_gain, p._sr = 1.0, -3.0, 20.0, PLAY_SR
    p.peak_db, p.last_gain, p.clipped, p._stream_gain = -120.0, 1.0, False, None
    p._lock = threading.Lock()
    p.written = []
    p._stream = type("S", (), {"write": lambda self, b: p.written.append(b)})()
    return p


def make_vt(bot, tts, player, streaming=True):
    from live_transcriber.config import load_config
    cfg = load_config(str(ROOT / "config-discord.yaml"))
    cfg.discord.tts_streaming = streaming
    cfg.discord.tts_prebuffer_s = 0.6
    vt = bot.VoiceTranslator.__new__(bot.VoiceTranslator)
    vt.cfg, vt._tts, vt.player = cfg, tts, player
    vt.debug = False
    vt._on_status = lambda *a: None
    vt._on_debug = lambda *a: None
    vt.play_local = player.play
    return vt


def main() -> int:
    bot = load_bot()
    import time
    bad = 0

    # --- 1. буфер и целостность звука
    tts, player = FakeTTS(chunks=4), make_player()
    vt = make_vt(bot, tts, player)
    gains = []
    orig_play = player.play

    def spy(pcm):
        orig_play(pcm)
        gains.append(player.last_gain)

    vt.play_local = spy
    handled = vt._stream_speech("テスト", time.perf_counter())

    played_s = sum(len(b) for b in player.written) / SR_BYTES
    ok_handled = handled is True
    ok_total = abs(played_s - 1.0) < 0.01          # 4 куска по 0.25 с
    ok_first = len(gains) >= 1 and len(player.written) > 0
    print(f"{'OK  ' if ok_handled else 'FAIL'} потоковый путь сработал (вернул {handled})")
    print(f"{'OK  ' if ok_total else 'FAIL'} доиграли всю фразу: {played_s:.2f} с (ждём 1.00)")
    bad += (not ok_handled) + (not ok_total) + (not ok_first)

    # --- 2. усиление внутри фразы не меняется
    ok_steady = len(set(round(g, 3) for g in gains)) == 1
    print(f"{'OK  ' if ok_steady else 'FAIL'} усиление постоянно внутри фразы: {[round(g, 2) for g in gains]}")
    bad += not ok_steady

    # --- 3. буфер: до 0.6 с звука играть не начинаем
    tts2, player2 = FakeTTS(chunks=4), make_player()
    vt2 = make_vt(bot, tts2, player2)
    sizes = []
    vt2.play_local = lambda pcm: (sizes.append(len(pcm) / SR_BYTES), player2.play(pcm))
    vt2._stream_speech("テスト", time.perf_counter())
    ok_prebuf = bool(sizes) and sizes[0] >= 0.6 - 1e-6
    print(f"{'OK  ' if ok_prebuf else 'FAIL'} первый выход после буфера: {sizes[0] if sizes else 0:.2f} с (ждём ≥0.60)")
    bad += not ok_prebuf

    # --- 3b. итоги сессии: голос отмечается в момент, когда ушёл первый буфер, а не в конце фразы
    tts6, player6 = FakeTTS(chunks=4), make_player()
    vt6 = make_vt(bot, tts6, player6)
    first_out = {}
    vt6.play_local = lambda pcm: (first_out.setdefault("t", time.perf_counter()), player6.play(pcm))
    t0 = time.perf_counter()
    rec = {"_end": t0 - 0.8}                      # «конец речи» за 0.8 с до начала синтеза
    vt6._stream_speech("テスト", t0, rec)
    lag = first_out.get("t", 0) - (rec["_end"] + rec.get("voice_s", 0))
    ok_mark = rec.get("tts") == "поток" and rec.get("voice_s", 0) >= 0.8 and abs(lag) < 0.05
    print(f"{'OK  ' if ok_mark else 'FAIL'} итоги: голос отмечен по первому буферу "
          f"(через {rec.get('voice_s', 0):.2f} с от конца речи, расхождение с выходом звука {lag * 1000:.0f} мс)")
    bad += not ok_mark

    # --- 4. после фразы потоковый режим плеера снят
    ok_ended = player2._stream_gain is None
    print(f"{'OK  ' if ok_ended else 'FAIL'} режим потока закрыт после фразы")
    bad += not ok_ended

    # --- 4b. генерация не ждёт воспроизведения
    # Воспроизведение блокирующее: пока кусок играет, в ОДНОМ потоке генератор стоит, и на стыках
    # появляются паузы — клиент услышал это как прерывания. Проверяем, что генератор успевает
    # отдать всё, пока проигрывается первый кусок.
    class SlowPlayer(FakeTTS):
        pass

    tts5, player5 = FakeTTS(chunks=4), make_player()
    vt5 = make_vt(bot, tts5, player5)
    gen_done = {}
    orig_stream = tts5.synth_stream

    def timed_stream(text):
        for c in orig_stream(text):
            yield c
        gen_done["t"] = time.perf_counter()

    tts5.synth_stream = timed_stream
    vt5.play_local = lambda pcm: time.sleep(0.25)     # «устройство» играет медленно
    start = time.perf_counter()
    vt5._stream_speech("テスト", start)
    total = time.perf_counter() - start
    gen_at = gen_done.get("t", start) - start
    ok_parallel = gen_at < total * 0.7
    print(f"{'OK  ' if ok_parallel else 'FAIL'} генерация шла параллельно игре: "
          f"закончила на {gen_at * 1000:.0f} мс из {total * 1000:.0f} мс")
    bad += not ok_parallel

    # --- 5. откаты
    tts3, player3 = FakeTTS(chunks=2), make_player()
    vt3 = make_vt(bot, tts3, player3, streaming=False)
    ok_off = vt3._stream_speech("テスト", time.perf_counter()) is False
    tts4, player4 = FakeTTS(chunks=2, can_stream=False), make_player()
    vt4 = make_vt(bot, tts4, player4, streaming=True)
    ok_nostream = vt4._stream_speech("テスト", time.perf_counter()) is False
    print(f"{'OK  ' if ok_off else 'FAIL'} выключенный режим уходит на обычный синтез")
    print(f"{'OK  ' if ok_nostream else 'FAIL'} рантайм без стриминга уходит на обычный синтез")
    bad += (not ok_off) + (not ok_nostream)

    # --- 6. громкость поверх нормализации не уводит в хрип: у Димы вышло x60 при пике −30 дБ
    player7 = make_player()
    player7.volume = 3.0
    loud = (np.sin(np.arange(48000) * 0.05) * 0.5 * 32767).astype(np.int16)
    player7.play(np.repeat(loud, 2).tobytes())
    out = np.frombuffer(b"".join(player7.written), dtype=np.int16).astype(np.int32)
    rails = int((np.abs(out) >= 32700).sum())
    ok_clip = rails == 0 and player7.clipped and np.abs(out).max() / 32768 <= 0.996
    print(f"{'OK  ' if ok_clip else 'FAIL'} громкость x3 на громкой фразе: пик {np.abs(out).max() / 32768:.3f}, "
          f"сэмплов в потолке {rails}, подрезка отмечена {player7.clipped}")
    bad += not ok_clip

    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
