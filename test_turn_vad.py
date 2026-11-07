"""Тест врезки Smart Turn в VAD на поддельном Silero: ловим логику, а не качество модели.

Проверяем три сценария на одном и том же звуке (1 с речи → тишина):
  детектор говорит «закончено»     → сегмент выходит на короткой паузе (turn_check_silence_s)
  детектор говорит «не закончено»  → сегмент выходит по старому таймеру (silence_s)
  детектора нет / отказал (None)   → поведение ровно как до правки

Запуск: python test_turn_vad.py   (torch не нужен — Silero подменён заглушкой)
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

SR = 16000
CHUNK = 512          # Silero работает окнами по 512 сэмплов = 32 мс


class _Scalar:
    def __init__(self, v): self._v = v
    def item(self): return self._v


class FakeSilero:
    """Отдаёт вероятность речи по заранее заданному сценарию, по одному значению на окно."""

    def __init__(self, probs): self.probs, self.i = probs, 0

    def __call__(self, chunk, sr):
        p = self.probs[self.i] if self.i < len(self.probs) else 0.0
        self.i += 1
        return _Scalar(p)

    def eval(self): return self
    def reset_states(self): pass


def _load_vad_module():
    """Импортируем vad.py с заглушкой вместо torch (в CI/песочнице torch может не быть)."""
    fake_model = {}
    torch_stub = types.ModuleType("torch")
    # get_dir — папка без кэша: vad._load_silero пойдёт в hub.load (заглушка), а не в настоящий кэш
    torch_stub.hub = types.SimpleNamespace(load=lambda *a, **k: (fake_model["m"], None),
                                           get_dir=lambda: "/nonexistent-torch-hub")
    torch_stub.from_numpy = lambda x: types.SimpleNamespace(float=lambda: x)
    sys.modules.setdefault("torch", torch_stub)
    path = Path(__file__).parent / "src" / "live_transcriber" / "vad.py"
    spec = importlib.util.spec_from_file_location("lt_vad", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lt_vad"] = mod          # @dataclass внутри ищет свой модуль в sys.modules
    spec.loader.exec_module(mod)
    return mod, fake_model, torch_stub


VAD, FAKE, TORCH_STUB = _load_vad_module()


class StubTurn:
    """Подделка SmartTurn: отвечает фиксированно и запоминает, что ей дали."""

    def __init__(self, answer): self.answer, self.calls, self.last_len = answer, 0, 0

    def is_complete(self, audio):
        self.calls += 1
        self.last_len = len(audio)
        return self.answer


def run(answer, silence_s=0.8, check_s=0.25, speech_s=1.0, tail_s=1.5):
    """Гоняем «речь → тишина» и возвращаем, через сколько секунд тишины закрылся сегмент."""
    n_speech = int(speech_s * SR / CHUNK)
    n_tail = int(tail_s * SR / CHUNK)
    FAKE["m"] = FakeSilero([0.9] * n_speech + [0.0] * n_tail)
    turn = StubTurn(answer) if answer is not None else None
    vad = VAD.SileroVAD(threshold=0.2, min_speech_s=0.3, silence_s=silence_s,
                        soft_cut_s=0.0, soft_cut_prob=0.7, max_speech_s=0.0,
                        sample_rate=SR, turn_detector=turn, turn_check_silence_s=check_s)
    tone = np.sin(np.arange(CHUNK) * 0.1).astype(np.float32) * 0.3
    quiet = np.zeros(CHUNK, dtype=np.float32)
    for i in range(n_speech + n_tail):
        seg = vad.process_frame(tone if i < n_speech else quiet)
        if seg is not None:
            silence_at = (i - n_speech + 1) * CHUNK / SR
            return silence_at, seg, turn, vad
    return None, None, turn, vad


def main() -> int:
    bad = 0

    # 1. «Закончено» → режем на короткой паузе, а не через silence_s
    at, seg, turn, vad = run(True)
    ok = at is not None and 0.24 <= at <= 0.32 and turn.calls == 1 and vad.turn_cuts == 1
    print(f"{'OK  ' if ok else 'FAIL'} «закончено»: срез на {at} с тишины (ждём ~0.26), "
          f"вызовов детектора {turn.calls}, срезов {vad.turn_cuts}")
    bad += not ok
    if seg is not None:
        # В сегмент должна попасть речь без хвостовой тишины
        dur = len(seg.audio) / SR
        ok = 0.9 <= dur <= 1.05
        print(f"{'OK  ' if ok else 'FAIL'} длина сегмента {dur:.2f} с (ждём ~1.0, хвост тишины обрезан)")
        bad += not ok
        # Детектору отдаём речь + накопленную паузу
        ok = 1.2 * SR <= turn.last_len <= 1.35 * SR
        print(f"{'OK  ' if ok else 'FAIL'} детектору отдали {turn.last_len / SR:.2f} с (ждём ~1.26)")
        bad += not ok

    # 2. «Не закончено» → досиживаем старый таймер
    at, seg, turn, vad = run(False)
    ok = at is not None and 0.78 <= at <= 0.85 and turn.calls == 1 and vad.turn_cuts == 0
    print(f"{'OK  ' if ok else 'FAIL'} «не закончено»: срез на {at} с (ждём ~0.80 = silence_s), "
          f"вызовов {turn.calls}, срезов {vad.turn_cuts}")
    bad += not ok

    # 3. Детектор отказал (None) и детектора нет вовсе — старое поведение
    at_none, _, turn, _ = run(None)
    ok = at_none is not None and 0.78 <= at_none <= 0.85 and turn is None
    print(f"{'OK  ' if ok else 'FAIL'} без детектора: срез на {at_none} с (ждём ~0.80)")
    bad += not ok

    turn_none = StubTurn(None)
    at2, _, _, _ = run(True)           # контроль: тот же звук с рабочим детектором режется раньше
    ok = at2 < at_none
    print(f"{'OK  ' if ok else 'FAIL'} выигрыш: {at_none - at2:.2f} с на фразу "
          f"({at_none} → {at2})")
    bad += not ok

    # 4. Детектор, вернувший None (ошибка инференса), не ломает сегментацию
    n_speech, n_tail = int(1.0 * SR / CHUNK), int(1.5 * SR / CHUNK)
    FAKE["m"] = FakeSilero([0.9] * n_speech + [0.0] * n_tail)
    vad = VAD.SileroVAD(threshold=0.2, min_speech_s=0.3, silence_s=0.8, soft_cut_s=0.0,
                        soft_cut_prob=0.7, max_speech_s=0.0, sample_rate=SR,
                        turn_detector=turn_none, turn_check_silence_s=0.25)
    tone = np.sin(np.arange(CHUNK) * 0.1).astype(np.float32) * 0.3
    quiet = np.zeros(CHUNK, dtype=np.float32)
    got = None
    for i in range(n_speech + n_tail):
        seg = vad.process_frame(tone if i < n_speech else quiet)
        if seg is not None:
            got = (i - n_speech + 1) * CHUNK / SR
            break
    ok = got is not None and 0.78 <= got <= 0.85 and turn_none.calls == 1 and vad.turn_cuts == 0
    print(f"{'OK  ' if ok else 'FAIL'} детектор вернул None: срез на {got} с (ждём ~0.80), "
          f"спросили {turn_none.calls} раз")
    bad += not ok

    # 5. Короткий хрюк (0.2 с) детектор не трогаем — его всё равно отфильтрует min_speech_s
    at, seg, turn, vad = run(True, speech_s=0.2)
    ok = turn.calls == 0 and seg is None
    print(f"{'OK  ' if ok else 'FAIL'} обрывок 0.2 с: детектор не спрошен ({turn.calls} вызовов), "
          f"сегмента нет")
    bad += not ok

    bad += check_drafts()
    bad += check_interim()
    bad += check_frames_480()

    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


def drive(pattern, answer=False, silence_s=0.8, check_s=0.25):
    """Гоняем звук по сценарию [(речь?, секунды), ...] с черновиками. События — в порядке появления:
    ("draft", t, сегмент) / ("cancel", t, None) / ("final", t, сегмент), t — секунды от начала."""
    frames = [is_speech for is_speech, sec in pattern for _ in range(int(sec * SR / CHUNK))]
    FAKE["m"] = FakeSilero([0.9 if s else 0.0 for s in frames])
    events = []
    clock = {"i": 0}
    turn = StubTurn(answer) if answer is not None else None
    vad = VAD.SileroVAD(threshold=0.2, min_speech_s=0.3, silence_s=silence_s,
                        soft_cut_s=0.0, soft_cut_prob=0.7, max_speech_s=0.0,
                        sample_rate=SR, turn_detector=turn, turn_check_silence_s=check_s,
                        speculate_silence_s=check_s,
                        on_tentative=lambda seg: events.append(
                            ("draft" if seg is not None else "cancel", clock["i"] * CHUNK / SR, seg)))
    tone = np.sin(np.arange(CHUNK) * 0.1).astype(np.float32) * 0.3
    quiet = np.zeros(CHUNK, dtype=np.float32)
    for i, s in enumerate(frames):
        clock["i"] = i + 1
        seg = vad.process_frame(tone if s else quiet)
        if seg is not None:
            events.append(("final", (i + 1) * CHUNK / SR, seg))
    return events


def check_drafts() -> int:
    """Черновик для спекулятивного старта: отдаётся на короткой паузе, совпадает с итогом до сэмпла,
    отменяется при продолжении речи и не появляется, когда детектор закрыл фразу сам."""
    bad = 0
    kinds = lambda ev: [k for k, _, _ in ev]

    # 1. Детектор сомневается: черновик на ~0.25 с паузы, итог на ~0.8 с, звук один и тот же
    ev = drive([(True, 1.0), (False, 1.5)], answer=False)
    ok = kinds(ev) == ["draft", "final"]
    print(f"{'OK  ' if ok else 'FAIL'} черновик до итога: события {kinds(ev)} (ждём draft, final)")
    bad += not ok
    if ok:
        (_, t_d, d), (_, t_f, f) = ev
        lead = t_f - t_d
        ok = 0.5 <= lead <= 0.6
        print(f"{'OK  ' if ok else 'FAIL'} черновик раньше итога на {lead:.2f} с (ждём ~0.55)")
        bad += not ok
        ok = np.array_equal(d.audio, f.audio) and d.start_time == f.start_time and d.end_time == f.end_time
        print(f"{'OK  ' if ok else 'FAIL'} звук черновика и итога совпал до сэмпла "
              f"({len(d.audio)} и {len(f.audio)} сэмплов)")
        bad += not ok

    # Отчёт о задержке считает от конца речи: сегмент знает, сколько тишины VAD прождал
    if ok:
        ok = abs(f.tail_s - 0.8) < 0.05 and abs(d.tail_s - 0.25) < 0.05
        print(f"{'OK  ' if ok else 'FAIL'} прождённая тишина: итог {f.tail_s:.2f} с, черновик {d.tail_s:.2f} с "
              f"(ждём ~0.8 и ~0.25)")
        bad += not ok

    # 2. Детектор уверен: фраза закрыта сразу, черновик не нужен
    ev = drive([(True, 1.0), (False, 1.5)], answer=True)
    ok = kinds(ev) == ["final"]
    print(f"{'OK  ' if ok else 'FAIL'} детектор закрыл фразу сам: события {kinds(ev)} (ждём только final)")
    bad += not ok

    # 3. Пауза, черновик, но человек договорил: отмена, новый черновик на новой паузе, итог = новый
    ev = drive([(True, 1.0), (False, 0.4), (True, 0.5), (False, 1.5)], answer=False)
    ok = kinds(ev) == ["draft", "cancel", "draft", "final"]
    print(f"{'OK  ' if ok else 'FAIL'} договорил после паузы: события {kinds(ev)} "
          f"(ждём draft, cancel, draft, final)")
    bad += not ok
    if ok:
        first, second, final = ev[0][2], ev[2][2], ev[3][2]
        ok = len(first.audio) < len(final.audio) and np.array_equal(second.audio, final.audio)
        print(f"{'OK  ' if ok else 'FAIL'} старый черновик короче итога ({len(first.audio)} < {len(final.audio)}), "
              f"новый совпал с итогом")
        bad += not ok

    # 4. Без детектора черновик тоже работает: остаток паузы ждём всё равно
    ev = drive([(True, 1.0), (False, 1.5)], answer=None)
    ok = kinds(ev) == ["draft", "final"]
    print(f"{'OK  ' if ok else 'FAIL'} без детектора: события {kinds(ev)} (ждём draft, final)")
    bad += not ok

    # 5. Обрывок короче min_speech_s: ни черновика, ни итога. (Два обрывка с паузой 0.3 с между
    # ними — уже одна фраза: внутренняя пауза входит в сегмент, и он проходит по длине)
    ev = drive([(True, 0.2), (False, 1.5)], answer=False)
    ok = ev == []
    print(f"{'OK  ' if ok else 'FAIL'} обрывок 0.2 с: событий {kinds(ev) or 'нет'} (ждём нет)")
    bad += not ok
    return bad


def check_interim() -> int:
    """Промежуточные куски длинной фразы: каждые 2.5 с речи — всё сказанное с начала; итог начинается
    в тот же момент (по нему субтитр и заменяется); в паузах кусков нет; новая фраза — счёт заново."""
    bad = 0
    frames = [True] * int(6.0 * SR / CHUNK) + [False] * int(1.5 * SR / CHUNK) + \
             [True] * int(1.0 * SR / CHUNK) + [False] * int(1.5 * SR / CHUNK)
    FAKE["m"] = FakeSilero([0.9 if f else 0.0 for f in frames])
    parts, finals = [], []
    vad = VAD.SileroVAD(threshold=0.2, min_speech_s=0.3, silence_s=0.8, soft_cut_s=0.0, soft_cut_prob=0.7,
                        max_speech_s=0.0, sample_rate=SR, interim_every_s=2.5, on_interim=parts.append)
    tone = np.sin(np.arange(CHUNK) * 0.1).astype(np.float32) * 0.3
    quiet = np.zeros(CHUNK, dtype=np.float32)
    for f in frames:
        seg = vad.process_frame(tone if f else quiet)
        if seg is not None:
            finals.append(seg)
    lens = [round(len(p.audio) / SR, 1) for p in parts]
    ok = len(finals) == 2 and lens == [2.5, 5.0]
    print(f"{'OK  ' if ok else 'FAIL'} промежуточные куски: {lens} с (ждём [2.5, 5.0]), итогов {len(finals)} (ждём 2)")
    bad += not ok
    ok = len(finals) == 2 and all(p.start_time == finals[0].start_time for p in parts)
    print(f"{'OK  ' if ok else 'FAIL'} кусок и итог начинаются в один момент — по нему итог заменит субтитр")
    bad += not ok

    FAKE["m"] = FakeSilero([0.9] * int(6.0 * SR / CHUNK) + [0.0] * int(1.5 * SR / CHUNK))
    vad = VAD.SileroVAD(threshold=0.2, min_speech_s=0.3, silence_s=0.8, soft_cut_s=0.0, soft_cut_prob=0.7,
                        max_speech_s=0.0, sample_rate=SR)
    got = [vad.process_frame(tone) for _ in range(int(6.0 * SR / CHUNK))]
    ok = not any(got)
    print(f"{'OK  ' if ok else 'FAIL'} без on_interim всё как раньше")
    return bad + (not ok)


def check_frames_480() -> int:
    """Кадры по 480 сэмплов — так их отдают и стрим, и Discord. Silero берёт ровно 512, и раньше кадр
    дополнялся нулями, а кусок С НУЛЯМИ уходил в речь: whisper слышал 2 мс тишины каждые 30 мс
    (25.10: совпадение с эталоном 73.0% → 67.6%). Теперь хвост кадра ждёт следующего."""
    bad = 0
    rng = np.random.default_rng(7)
    audio = (rng.standard_normal(SR * 4) * 0.1).astype(np.float32)
    audio[audio == 0] = 1e-4                         # ни одного нуля в исходном звуке
    k1, k2 = 20, 60                                  # речь — куски 512 с 20-го по 59-й
    n_chunks = len(audio) // CHUNK
    FAKE["m"] = FakeSilero([0.9 if k1 <= j < k2 else 0.0 for j in range(n_chunks)])
    vad = VAD.SileroVAD(threshold=0.2, min_speech_s=0.3, silence_s=0.5, soft_cut_s=0.0, soft_cut_prob=0.7,
                        max_speech_s=0.0, sample_rate=SR)
    segs = [s for i in range(0, len(audio), 480) if (s := vad.process_frame(audio[i:i + 480])) is not None]
    a = k1 * CHUNK
    seg = segs[0] if segs else None
    ok = (len(segs) == 1 and len(seg.audio) == (k2 - k1) * CHUNK
          and np.array_equal(seg.audio, audio[a:a + len(seg.audio)]))
    print(f"{'OK  ' if ok else 'FAIL'} кадры по 480: в сегменте ровно исходный звук, нулей не вставлено "
          f"({len(seg.audio) if seg else 0} сэмплов, ждём {(k2 - k1) * CHUNK})")
    bad += not ok
    ok = (seg is not None and seg.start_time == a / SR and seg.end_time == k2 * CHUNK / SR
          and abs(seg.tail_s - 16 * CHUNK / SR) < 1e-9)
    print(f"{'OK  ' if ok else 'FAIL'} время фразы настоящее: {seg.start_time if seg else None}–"
          f"{seg.end_time if seg else None} с (ждём {a / SR}–{k2 * CHUNK / SR}), пауза {seg.tail_s if seg else None}")
    bad += not ok
    ok = FAKE["m"].i == n_chunks and vad._carry.size == len(audio) - n_chunks * CHUNK
    print(f"{'OK  ' if ok else 'FAIL'} модель видела каждый кусок один раз: {FAKE['m'].i} (ждём {n_chunks})")
    bad += not ok

    # Большой кадр: фраза закрылась посередине — неразобранный хвост ждёт следующего вызова
    b1, b2 = 80, 100                                 # пауза между фразами 0.64 с > silence_s
    FAKE["m"] = FakeSilero([0.9 if (k1 <= j < k2 or b1 <= j < b2) else 0.0 for j in range(n_chunks)])
    vad = VAD.SileroVAD(threshold=0.2, min_speech_s=0.3, silence_s=0.5, soft_cut_s=0.0, soft_cut_prob=0.7,
                        max_speech_s=0.0, sample_rate=SR)
    first = vad.process_frame(audio)
    second = vad.process_frame(np.zeros(0, dtype=np.float32))
    ok = (first is not None and second is not None and second.start_time == b1 * CHUNK / SR
          and np.array_equal(second.audio, audio[b1 * CHUNK:b2 * CHUNK]))
    print(f"{'OK  ' if ok else 'FAIL'} весь звук одним кадром: вторая фраза не потеряна "
          f"({second.start_time if second else None} с, ждём {b1 * CHUNK / SR})")
    return bad + (not ok)


if __name__ == "__main__":
    raise SystemExit(main())
