"""Сравнение бэкендов перевода ru→ja на твоих фразах: задержка и перевод рядом.

Зачем. Задержка перевода — вторая по размеру после ожидания конца фразы, но «что быстрее»
зависит от ТВОЕЙ сети и железа: из Владивостока до OpenRouter и до локального LM Studio
совсем разные пути. Мои замеры из датацентра тут не показатель — мерить надо у тебя.

Запуск (из папки проекта, venv активирован):
    python bench_translate.py                       # дефолтный набор геймерских фраз
    python bench_translate.py my_phrases.txt        # свои фразы, по одной на строку
    python bench_translate.py --repeat 3            # по 3 прогона на фразу, берём медиану

Что мерит (пропускает недоступные):
  local        — LM Studio на localhost:1234 (модель, которая сейчас загружена)
  flash        — google/gemini-3.8-flash через OpenRouter (как в config-discord.yaml сейчас)
  flash-lite   — google/gemini-3.5-flash-lite через OpenRouter (дешевле и обычно быстрее)

Смотри не только на цифры, но и на сами переводы: нам нужен разговорный геймерский японский
(«ミッド行くからカバー頼む»), а не вежливо-письменный («私はミッドに行きました。私を守ってください»).
Специализированные MT-движки (HY-MT, NLLB) в этой задаче проваливаются — проверено 08.10.2026:
они не принимают инструкции о стиле и путают игровые термины (вард → «слова», сыграла → «играла на
инструменте»). Поэтому в списке только инструкт-модели.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import sys
import time
from pathlib import Path

PHRASES = [
    "Я пошёл на мид, прикрой меня",
    "У меня ульта готова, начинай",
    "Сзади трое, отходим",
    "Жди, я куплю вард и поставлю на руну",
    "Молодец, хорошо сыграла",
    "Блин, я умер, воскрешусь через двадцать секунд",
    "Давай пушить верхнюю линию",
    "Можно я заберу этот предмет?",
    "Спасибо, что подождала",
    "Ты где? Я тебя не вижу на карте",
]

BACKENDS = [
    # имя,        base_url,                             модель,                          ключ
    ("local", "http://localhost:1234/v1", "", ""),
    ("flash", "https://openrouter.ai/api/v1", "google/gemini-3.8-flash", "OPENROUTER_API_KEY"),
    ("flash-lite", "https://openrouter.ai/api/v1", "google/gemini-3.5-flash-lite", "OPENROUTER_API_KEY"),
]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phrases", nargs="?", help="файл с фразами (по одной на строку)")
    ap.add_argument("--repeat", type=int, default=1, help="прогонов на фразу (медиана), по умолчанию 1")
    ap.add_argument("--config", default="config-discord.yaml", help="откуда взять системный промпт и домен")
    args = ap.parse_args()

    cfg_mod = _load("lt_cfg", "src/live_transcriber/config.py")
    llm_mod = _load("lt_llm", "src/live_transcriber/llm_translator.py")
    bot_mod_path = Path(__file__).parent / "src" / "live_transcriber" / "discord_bot.py"
    # Промпт ru→ja берём из бота, но сам бот не импортируем (тянет discord.py и torch)
    prompt = ""
    for line in bot_mod_path.read_text(encoding="utf-8").split('TO_JA_PROMPT = """')[1:]:
        prompt = line.split('"""')[0]
    cfg = cfg_mod.load_config(args.config)
    # Все поля шаблона: без terms (добавлен 14ca218) замер падал на KeyError, не дойдя до сети
    system = prompt.format(domain=cfg.discord.to_ja_domain, terms="", context="") if prompt else ""

    phrases = (Path(args.phrases).read_text(encoding="utf-8").strip().split("\n")
               if args.phrases else PHRASES)
    phrases = [p.strip() for p in phrases if p.strip()]
    print(f"Фраз: {len(phrases)}, прогонов на фразу: {args.repeat}\n")

    results = {}
    for name, url, model, key_env in BACKENDS:
        if key_env and not os.environ.get(key_env):
            print(f"[-] {name}: нет {key_env} в переменных окружения, пропускаю\n")
            continue
        tr = llm_mod.LLMTranslator(base_url=url, model=model, api_key_env=key_env,
                                   src_lang="ru", tgt_lang="ja", context_lines=0,
                                   temperature=0.3, timeout_s=30.0, system_prompt=system)
        tr.cache_max_chars = 0          # кэш тут мешает: мерим саму модель, а не попадания
        tr.load()
        if tr.last_error and "не отвечает" in tr.last_error:
            print(f"[-] {name}: {tr.last_error}\n")
            continue
        print(f"=== {name} ({tr.model or url}) ===")
        times, fails = [], 0
        for ph in phrases:
            runs, out = [], ""
            for _ in range(args.repeat):
                t0 = time.perf_counter()
                out = tr.translate(ph)
                runs.append(time.perf_counter() - t0)
            dt = statistics.median(runs)
            times.append(dt)
            if not out:
                fails += 1
                out = f"— пусто ({tr.last_error or 'без ошибки'})"
            print(f"{dt:5.2f}с | {ph}\n        → {out}")
        if times:
            results[name] = statistics.median(times)
            print(f"  медиана {statistics.median(times):.2f}с  мин {min(times):.2f}с  "
                  f"макс {max(times):.2f}с  пустых {fails}\n")

    if len(results) > 1:
        print("--- итог по задержке (медиана на фразу) ---")
        for name, med in sorted(results.items(), key=lambda kv: kv[1]):
            print(f"  {name:12} {med:.2f}с")
        best, worst = min(results.values()), max(results.values())
        print(f"\nРазница между лучшим и худшим: {worst - best:.2f}с на каждой фразе.")
        print("Выбирай по паре «задержка + естественность японского», а не только по секундам.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
