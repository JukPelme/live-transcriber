"""Замер словаря игры в окне стрима: весь список в каждом запросе против предметов «по фразе».

Зачем. С 05.11 окно стрима слало в каждый запрос все предметы и способности Deadlock из данных игры:
подсказка 3 → 12.7 тыс. знаков, на qwen3.5-9b (OpenRouter не кэширует повтор) это ~$0.4 в час стрима
вместо ~$0.1. Теперь в подсказке ручной словарь (герои, сокращения), а из данных игры — только похожее на
слова фразы (GameTerms.subtitle_terms, Pipeline._mt). Цена — искажённое название, у которого с настоящим
нет трёх знаков подряд, модель может не узнать. Здесь видно, сколько так теряется:
- фразы замера SUBS из bench_game_terms (что должно быть в переводе и чего быть не должно);
- настоящие фразы стрима из файла сессии: названия из данных игры в переводе «весь список» и «по фразе».
  Со всем списком переводятся фразы с катаканой (там прячутся искажённые названия), по фразе — те, где
  у одного из двух вариантов нашлось название. Остальные по фразе идут без добавки, как без словаря.

Каждый запрос — с чистой историей и без кэша. Порядок вариантов в SUBS чередуется.
Замер 07.11 (qwen3.5-9b, стримы 09.10 и 07.11, 378 фраз с катаканой): SUBS — названия 25 → 30 из 36, обычные
слова в названия 3 → 3 из 6 («袋叩き» модель считает «Комбо» при любом словаре); на настоящих фразах верные
названия не потерялись (из трёх «пропаж» две — обычное слово, одна — ложное «Танцующие пули» за «サンダー玉»),
новые — «ковёр-самолёт» ×2 и «Спиритическое переполнение»; медиана 0.74 → 0.67 с; запрос ~5.5 → ~1.3 тыс. токенов.
Запуск: python bench_stream_terms.py [sessions/stream_*.json ...] [--model qwen/qwen3.5-9b] [--rounds 3]
        [--limit N] [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import types
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench_game_terms import SUBS, found  # noqa: E402  (bench_context подменяет torch, если его нет)

ROOT = Path(__file__).resolve().parent
try:
    import faster_whisper  # noqa: F401  — нужен распознаванию, а не переводу: где его нет, подменяем
except ImportError:
    sys.modules["faster_whisper"] = types.ModuleType("faster_whisper")
    sys.modules["faster_whisper"].WhisperModel = object

from live_transcriber import game_terms as gt  # noqa: E402
from live_transcriber.config import load_config  # noqa: E402
from live_transcriber.llm_translator import LLMTranslator  # noqa: E402
from live_transcriber.pipeline import Pipeline  # noqa: E402

KATA = re.compile(r"[ァ-ヺー]{3,}")


def make(cfg, a, terms: str) -> LLMTranslator:
    t = cfg.translation
    tr = LLMTranslator(base_url=a.base_url, model=a.model, api_key_env=a.key_env, src_lang=t.src_lang,
                       tgt_lang=t.tgt_lang, glossary=t.glossary, domain=t.domain, names=cfg.transcription.initial_prompt,
                       game_terms=terms, provider=a.provider, context_lines=t.llm_context_lines,
                       temperature=t.llm_temperature, timeout_s=t.llm_timeout_s)
    tr.cache_max_chars = 0
    return tr


def ask(tr, text: str, game) -> tuple[str, float]:
    """game — словарь «по фразе» (как в окне стрима: Pipeline._mt), None — весь список уже в подсказке."""
    t0 = time.perf_counter()
    out = Pipeline._mt(types.SimpleNamespace(_game=game), tr, text, commit=False)
    return out or f"— пусто ({tr.last_error})", time.perf_counter() - t0


def names_in(out: str, data: list) -> set:
    """Названия из данных игры в переводе. Короткие из одного слова («Кол», «Поток», «Порка») не считаем:
    по началу слова они находятся в «количестве», «потому», «пора»."""
    words = gt._words(out)
    return {en for en, ru, _ in data
            if any(gt._mentioned(r, words) for r in ru if len(gt._words(r)) > 1 or len(r) >= 6)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Словарь игры в окне стрима: весь список против «по фразе»")
    ap.add_argument("sessions", nargs="*", help="файлы sessions/stream_*.json с настоящими фразами")
    ap.add_argument("-c", "--config", default="", help="конфиг (по умолчанию личный поверх пресета стрима)")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--model", default="qwen/qwen3.5-9b")
    ap.add_argument("--provider", default=None, help="по умолчанию из конфига")
    ap.add_argument("--key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--rounds", type=int, default=3, help="запросов на фразу SUBS в каждом варианте")
    ap.add_argument("--limit", type=int, default=0, help="не больше N настоящих фраз (0 — все с катаканой)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    cfg_path = Path(a.config) if a.config else ROOT / "config-my-stream.yaml"
    if not cfg_path.exists():
        cfg_path = ROOT / "config-stream.yaml"
    cfg = load_config(cfg_path)
    if a.provider is None:
        a.provider = getattr(cfg.translation, "llm_provider", "")
    game = gt.load_game_terms("deadlock")
    data = game.entries[len(game._hand()):]
    full, per = make(cfg, a, game.ja_ru()), make(cfg, a, game.ja_ru(game_data=False))
    print(f"Конфиг {cfg_path.name}, {a.model} через {a.provider or 'кого угодно'}; подсказка: весь список "
          f"{len(full._system)} знаков, по фразе {len(per._system)} + добавка", flush=True)
    variants = ((full, None), (per, game))
    pool = ThreadPoolExecutor(max(1, a.workers))
    times = [[], []]

    # 1. Фразы замера: что должно быть и чего быть не должно
    hits, viol = [0, 0], [0, 0]
    need = sum(len(m) for _, m, _ in SUBS) * a.rounds
    bad_n = sum(len(n) for _, _, n in SUBS) * a.rounds
    jobs = [(i, r, j) for i in range(len(SUBS)) for r in range(a.rounds)
            for j in ((1, 0) if (i + r) % 2 else (0, 1))]
    res = list(pool.map(lambda job: ask(variants[job[2]][0], SUBS[job[0]][0], variants[job[2]][1]), jobs))
    outs = {}
    for (i, r, j), (out, dt) in zip(jobs, res):
        text, must, nope = SUBS[i]
        outs.setdefault(i, ([], []))[j].append(out)
        times[j].append(dt)
        hits[j] += sum(found(out, p, True) for p in must)
        viol[j] += sum(found(out, p, True) for p in nope)
    print("\n=== фразы замера (SUBS)", flush=True)
    for i, (text, _, _) in enumerate(SUBS):
        print(f"{text}\n    весь:     {' | '.join(outs[i][0])}\n    по фразе: {' | '.join(outs[i][1])}", flush=True)

    # 2. Настоящие фразы стрима
    texts = []
    for f in a.sessions:
        texts += [s["text"] for s in json.loads(Path(f).read_text(encoding="utf-8"))["segments"] if s.get("text")]
    cand = [t for t in dict.fromkeys(texts) if KATA.search(unicodedata.normalize("NFKC", t))]
    if a.limit:
        cand = cand[:a.limit]
    lost, gained, kept, in_full, extra_chars = [], [], 0, 0, []
    if cand:
        print(f"\n=== настоящие фразы: {len(texts)}, с катаканой {len(cand)}", flush=True)
        res_full = list(pool.map(lambda t: ask(full, t, None), cand))
        second = [k for k, t in enumerate(cand)
                  if names_in(res_full[k][0], data) or game.subtitle_terms(t)]
        res_per = dict(zip(second, pool.map(lambda k: ask(per, cand[k], game), second)))
        for k, t in enumerate(cand):
            times[0].append(res_full[k][1])
            items = game.subtitle_terms(t)
            extra_chars.append(len(items))
            nf = names_in(res_full[k][0], data)
            if k not in res_per:
                continue
            out_p, dt = res_per[k]
            times[1].append(dt)
            np_ = names_in(out_p, data)
            in_full += len(nf)
            kept += len(nf & np_)
            if nf - np_:
                lost.append((t, res_full[k][0], out_p, sorted(nf - np_)))
            if np_ - nf:
                gained.append((t, res_full[k][0], out_p, sorted(np_ - nf)))
        for title, rows in (("название было со всем списком, по фразе пропало", lost),
                            ("название появилось только по фразе", gained)):
            print(f"\n--- {title}: {len(rows)}", flush=True)
            for t, o_f, o_p, ens in rows:
                print(f"{t}\n    весь:     {o_f}\n    по фразе: {o_p}\n    {ens}", flush=True)

    print("\nИТОГ (весь список → по фразе)", flush=True)
    print(f"  фразы замера: названия нашлись {hits[0]} → {hits[1]} из {need}; обычные слова стали названием "
          f"{viol[0]} → {viol[1]} из {bad_n}", flush=True)
    if cand:
        print(f"  настоящие фразы ({len(cand)} с катаканой, по фразе переведено {len(res_per)}): названий из данных "
              f"игры со всем списком {in_full}, по фразе из них осталось {kept}; пропало в {len(lost)} фразах, "
              f"новые в {len(gained)}; добавка по фразе в среднем {statistics.mean(extra_chars):.0f} знаков, "
              f"макс {max(extra_chars)}", flush=True)
    p90 = [sorted(t)[int(0.9 * (len(t) - 1))] if t else 0.0 for t in times]
    print(f"  время запроса: медиана {statistics.median(times[0]):.2f} → {statistics.median(times[1]):.2f} с, "
          f"p90 {p90[0]:.2f} → {p90[1]:.2f} с", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
