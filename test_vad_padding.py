"""Тест запаса звука вокруг фразы (vad.pre_roll_s / post_roll_s) на поддельном Silero.

Зачем. Детектор начинает фразу с куска, где уже уверен в речи, и срезает всю тишину в конце: тихое
начало слова выпадает. Замер 05.11 (whisper small, фразы от самого детектора): «ヘイズのウルト» без запаса
распознавалось «ページ…» (Хейз → Пейдж), с запасом 0.3 с — правильно; диалог самопроверки 73.6% → 75.6%.
Идея — VRCT и deadlock-jimaku (держат 0.16–0.3 с до начала речи и не режут хвост).

Запас живёт отдельно (pre_audio, post_audio) и идёт только в распознавание (asr_audio): сама фраза
(audio, start_time) прежняя — по ней фильтр тишины, фильтр голоса стримера, итоги сессии и ключ
черновика. Здесь проверяется: запас — ровно исходный звук рядом с фразой, на соседнюю фразу не залезает,
короткие щелчки по-прежнему не проходят, черновик и итог совпадают по ключу.

Запуск: python test_vad_padding.py   (torch не нужен — Silero подменён заглушкой)
"""

from __future__ import annotations

import numpy as np

from test_turn_vad import FAKE, VAD, FakeSilero  # noqa: E402  (заглушка torch и загрузка vad.py)

SR, C = 16000, 512
PAD = int(0.3 * SR)                      # 4800 сэмплов


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


def run(plan, pre=0.3, post=0.3, silence_s=0.5, max_speech_s=0.0, **kw):
    """plan — [(кусков, вероятность речи)]. Звук — пила с уникальными значениями: срез сверяется до сэмпла."""
    probs = [p for n, p in plan for _ in range(n)]
    FAKE["m"] = FakeSilero(probs)
    x = ((np.arange(len(probs) * C) % 997) / 997 * 0.2 + 0.01).astype(np.float32)
    vad = VAD.SileroVAD(threshold=0.2, min_speech_s=0.3, silence_s=silence_s, soft_cut_s=0.0, soft_cut_prob=0.7,
                        max_speech_s=max_speech_s, sample_rate=SR, pre_roll_s=pre, post_roll_s=post, **kw)
    segs = [s for i in range(len(probs)) if (s := vad.process_frame(x[i * C:(i + 1) * C])) is not None]
    return x, segs


def span(x, seg) -> tuple[int, int]:
    """Где в исходном звуке лежит то, что уйдёт в распознавание (asr_audio), — по точному совпадению."""
    a = round(seg.start_time * SR) - len(seg.pre_audio if seg.pre_audio is not None else [])
    asr = seg.asr_audio()
    return (a, a + len(asr)) if np.array_equal(asr, x[a:a + len(asr)]) else (-1, -1)


def check_basic() -> int:
    bad = 0
    x, segs = run([(20, 0.0), (31, 0.9), (30, 0.0)])
    s = segs[0] if segs else None
    bad += ok(len(segs) == 1, f"одна фраза ({len(segs)})")
    if s is None:
        return bad + 1
    bad += ok(np.array_equal(s.audio, x[20 * C:51 * C]) and abs(s.start_time - 20 * C / SR) < 1e-9,
              "сама фраза прежняя: с первого речевого куска, без хвостовой тишины")
    bad += ok(span(x, s) == (20 * C - PAD, 51 * C + PAD),
              f"в распознавание — 0.3 с исходного звука до и 0.3 с после, без пропусков ({span(x, s)})")
    bad += ok(0.49 <= s.tail_s <= 0.55, f"прождённая тишина для итогов прежняя ({s.tail_s:.2f} с)")
    return bad


def check_neighbours() -> int:
    """Две фразы через короткую паузу: запас второй не залезает на звук первой (и её хвостовой запас)."""
    x, segs = run([(20, 0.0), (31, 0.9), (18, 0.0), (31, 0.9), (30, 0.0)])
    if len(segs) != 2:
        return ok(False, f"две фразы ({len(segs)})")
    (a1, b1), (a2, b2) = span(x, segs[0]), span(x, segs[1])
    return ok(a1 >= 0 and a2 >= b1 and a2 > 51 * C,
              f"запасы не перекрываются: первая до {b1}, вторая с {a2} (речь с {69 * C})")


def check_cut() -> int:
    """Фраза разрезана по длине посреди речи: у следующей нет запаса до — это был бы конец предыдущей."""
    x, segs = run([(20, 0.0), (80, 0.9), (30, 0.0)], max_speech_s=1.0)
    if len(segs) < 2:
        return ok(False, f"разрез по длине ({len(segs)} фраз)")
    pre2 = segs[1].pre_audio
    post1 = segs[0].post_audio
    return ok((pre2 is None or len(pre2) == 0) and (post1 is None or len(post1) == 0)
              and span(x, segs[1])[0] == round(segs[1].start_time * SR),
              "после разреза по длине: ни хвостового запаса у первой, ни запаса до у второй")


def check_short() -> int:
    """Щелчок короче min_speech_s не проходит, хоть с запасом он и стал бы длиннее."""
    _, segs = run([(20, 0.0), (3, 0.9), (30, 0.0)])
    return ok(not segs, f"щелчок 0.1 с не стал фразой ({len(segs)})")


def check_off() -> int:
    x, segs = run([(20, 0.0), (31, 0.9), (30, 0.0)], pre=0.0, post=0.0)
    return ok(len(segs) == 1 and np.array_equal(segs[0].asr_audio(), segs[0].audio),
              "запас 0 — в распознавание ровно то, что раньше")


def check_draft() -> int:
    """Черновик (спекулятивный старт) и итог: ключ (начало, длина) совпадает — черновик пригодится."""
    drafts = []
    x, segs = run([(20, 0.0), (31, 0.9), (40, 0.0)], silence_s=0.8, speculate_silence_s=0.25,
                  on_tentative=lambda s: drafts.append(s))
    d = next((s for s in drafts if s is not None), None)
    if d is None or len(segs) != 1:
        return ok(False, f"черновик и итог ({len(drafts)}, {len(segs)})")
    f = segs[0]
    return ok((d.start_time, len(d.audio)) == (f.start_time, len(f.audio)) and np.array_equal(d.pre_audio, f.pre_audio),
              "черновик и итог: то же начало, та же длина фразы, тот же запас до")


def check_interim() -> int:
    """Промежуточный кусок длинной фразы: тоже с запасом до и с тем же началом, что у итога."""
    parts = []
    x, segs = run([(20, 0.0), (120, 0.9), (30, 0.0)], interim_every_s=1.0, on_interim=lambda s: parts.append(s))
    if not parts or len(segs) != 1:
        return ok(False, f"промежуточные и итог ({len(parts)}, {len(segs)})")
    p = parts[0]
    return ok(p.start_time == segs[0].start_time and span(x, p)[0] == 20 * C - PAD,
              "промежуточный кусок: запас до есть, начало то же, что у итога")


def main() -> int:
    bad = check_basic() + check_neighbours() + check_cut() + check_short() + check_off() + check_draft() + check_interim()
    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
