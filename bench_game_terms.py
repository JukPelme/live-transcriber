"""Замер словаря Deadlock из данных игры: перевод с ним и без него на игровых фразах, плюс задержка.

Зачем. glossaries/game_data/deadlock.yaml (update_deadlock_glossary.py) добавляет к подсказкам обоих
переводов 347 предметов и способностей: строка словаря растёт с ~1 тыс. до ~11 тыс. символов. Польза —
официальные названия («拡マガ» → «Увеличенный магазин», «тесла-пули» → テスラバレット), цена — запрос
длиннее. Риск — обычные слова, совпавшие с названием («袋叩きにされた» — не ульта Мо и Крилла «Комбо»,
«я в ярости» — не предмет «Ярость»): для них проверки «чего быть не должно». Ловушки TRAPS из
bench_context — что вопросы собеседникам по-прежнему переводятся вопросами.

Субтитрам — весь список, своей речи — только предметы, что прозвучали в реплике (VoiceTranslator._translate):
весь список в подсказке голоса ломал ловушки-вопросы. Каждый запрос — с чистой историей и без кэша; порядок
«без данных игры / с ними» чередуется.
Запуск: python bench_game_terms.py [-c config-my-discord.yaml] [--rounds 3] [--traps 2]
"""

from __future__ import annotations

import argparse
import re
import statistics
import time
from collections import deque
from pathlib import Path

from bench_context import TRAPS, make_translators, still_question  # noqa: E402  (подменяет torch, если нет)
from live_transcriber import game_terms
from live_transcriber.config import load_config
from live_transcriber.discord_bot import VoiceTranslator

ROOT = Path(__file__).resolve().parent

# (фраза, что должно быть — регулярки, чего быть не должно). Регулярки — по основам: падеж не важен
SUBS = [
    ("拡マガ買った？", [r"увелич", r"магазин"], []),
    ("カースは最終盤に取りたいよね", [r"проклят\w* реликв"], []),
    ("エコシャで二回撃って", [r"оскол"], []),
    ("テスラバレットとホロウポイント積んだ", [r"тесла", r"разрывник"], []),
    ("ヘイズのバレットダンスに気をつけて", [r"тан[её]?ц\w* пуль"], []),
    ("サイレンサー持ってるからスキル封じられるよ", [r"глушител"], []),
    ("回復はヒーリングリチュアルでいい", [r"обряд\w* лечени"], []),
    ("スプリントブーツで逃げた", [r"беговы\w* ботин"], []),
    ("エクストラスピリット先に買う", [r"добавочн\w* спиритизм"], []),
    ("ホリデイのスピリットラッソに捕まった", [r"спиритическ\w* лассо"], []),
    ("袋叩きにされた、助けて", [], [r"комбо"]),                       # обычное «запинали», не ульта
    ("ちょっとおてつだいしようか？", [], [r"помощник"]),             # «помочь», не способность Рем
]
VOICE = [
    ("Купи увеличенный магазин", ["基礎拡張マガジン"], []),
    ("У меня уже тесла-пули", ["テスラバレット"], []),
    ("Бери осколок эха", ["エコーシャード"], []),
    ("Осторожно, у Хейз танец пуль", ["バレットダンス"], []),
    ("Он собирает проклятую реликвию", ["呪いの遺物"], []),
    ("Возьми беговые ботинки, чтобы убегать", ["スプリントブーツ"], []),
    ("У него глушитель, не прожимай способности", ["サイレンサー"], []),
    ("Мне нужен обряд лечения", ["ヒーリングリチュアル"], []),
    ("Купи разрывник", ["ホロウポイント"], []),
    ("Добавочный спиритизм возьму первым", ["エクストラスピリット"], []),
    ("Я в ярости, нас опять убили", [], ["フレンジー"]),                 # обычная злость, не предмет
    ("Дай ему пинка", [], ["ブーツキック"]),
    ("Нет патронов, перезаряжаюсь", [], ["マガジン"]),
    ("Это была кара за жадность", [], ["スカージ"]),
]


def found(text: str, pat: str, regex: bool) -> bool:
    return bool(re.search(pat, text, re.I)) if regex else pat in text


def ask(vt, tr, text: str, mine: bool) -> tuple[str, float]:
    """Как в переводчике: через VoiceTranslator._translate — своей речи он добавляет предметы, что прозвучали."""
    tr._history = deque(maxlen=tr.context_lines)
    t0 = time.perf_counter()
    out = vt._translate(tr, text, mine=mine, commit=False)[0] or f"— пусто ({tr.last_error})"
    return out, time.perf_counter() - t0


def run_cases(name, cases, trs, vts, rounds, regex, mine):
    """trs, vts = (без данных игры, с ними). Возвращает попадания, нарушения и времена по половинам."""
    hits, viol, times = [0, 0], [0, 0], [[], []]
    need = sum(len(must) for _, must, _ in cases) * rounds
    bad_n = sum(len(nope) for _, _, nope in cases) * rounds
    print(f"\n=== {name}", flush=True)
    for i, (text, must, nope) in enumerate(cases if rounds > 0 else []):
        outs = [[], []]
        for r in range(rounds):
            for j in ((1, 0) if (i + r) % 2 else (0, 1)):
                out, dt = ask(vts[j], trs[j], text, mine)
                outs[j].append(out)
                times[j].append(dt)
                hits[j] += sum(found(out, p, regex) for p in must)
                viol[j] += sum(found(out, p, regex) for p in nope)
        print(f"{text}\n    без: {' | '.join(outs[0])}\n    со:  {' | '.join(outs[1])}", flush=True)
    return hits, viol, times, need, bad_n


def main() -> int:
    ap = argparse.ArgumentParser(description="Словарь из данных игры: перевод с ним и без")
    ap.add_argument("-c", "--config", default="", help="конфиг (по умолчанию личный поверх пресета)")
    ap.add_argument("--rounds", type=int, default=3, help="запросов на фразу в каждой половине")
    ap.add_argument("--traps", type=int, default=2, metavar="N", help="ловушки TRAPS по N попыток (0 — без них)")
    a = ap.parse_args()

    cfg_path = Path(a.config) if a.config else ROOT / "config-my-discord.yaml"
    if not cfg_path.exists():
        cfg_path = ROOT / "config-discord.yaml"
    cfg = load_config(cfg_path)
    cfg.translation.game = "deadlock"
    full = game_terms.load_game_terms
    vts = (VoiceTranslator(cfg, on_status=lambda m: None), VoiceTranslator(cfg, on_status=lambda m: None))
    game_terms.load_game_terms = lambda g, base_dir=None: full(g, base_dir, game_data=False)
    terms_old = vts[0]._translation_terms()
    game_terms.load_game_terms = full
    terms_new = vts[1]._translation_terms()
    peer_a, ja_a = make_translators(cfg, terms_old, None)
    peer_b, ja_b = make_translators(cfg, terms_new, None)
    subs, voice = (peer_a(), peer_b()), (ja_a(), ja_b())
    print(f"Конфиг {cfg_path.name}: ja→ru {subs[0].model}, ru→ja {voice[0].model}; строка словаря ja→ru "
          f"{len(terms_old[1])} → {len(terms_new[1])} символов, ru→ja {len(terms_old[2])} → {len(terms_new[2])}",
          flush=True)

    res = {"субтитры ja→ru": run_cases("субтитры ja→ru", SUBS, subs, vts, a.rounds, True, False),
           "голос ru→ja": run_cases("голос ru→ja", VOICE, voice, vts, a.rounds, False, True)}

    kept, trap_n = [0, 0], 0
    for i, (text, is_q) in enumerate(TRAPS if a.traps > 0 else []):
        outs = [[], []]
        for k in range(a.traps):
            for j in ((1, 0) if (i + k) % 2 else (0, 1)):
                out, dt = ask(vts[j], voice[j], text, True)
                outs[j].append(out)
                res["голос ru→ja"][2][j].append(dt)
                if is_q:
                    kept[j] += still_question(out)
        trap_n += a.traps if is_q else 0
        print(f"[ловушка] {text}\n    без: {' | '.join(outs[0])}\n    со:  {' | '.join(outs[1])}", flush=True)

    print("\nИТОГ (без словаря из данных игры → с ним)", flush=True)
    for name, (hits, viol, times, need, bad_n) in res.items():
        if not need and not bad_n:
            continue                        # --rounds 0: только ловушки
        p90 = [sorted(t)[int(0.9 * (len(t) - 1))] for t in times]
        print(f"  {name}: названия нашлись {hits[0]} → {hits[1]} из {need}; обычные слова стали названием "
              f"{viol[0]} → {viol[1]} из {bad_n}; время медиана {statistics.median(times[0]):.2f} → "
              f"{statistics.median(times[1]):.2f} с, p90 {p90[0]:.2f} → {p90[1]:.2f} с", flush=True)
    if trap_n:
        print(f"  ловушки-вопросы: вопросом остался перевод {kept[0]} → {kept[1]} из {trap_n}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
