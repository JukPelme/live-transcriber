"""Замер общего контекста на записанном разговоре: перевод как раньше и с контекстом — рядом, с задержкой.

Зачем. Общий контекст (discord.subtitle_context, voice_context) добавляет в запрос слова другой стороны: перевод
твоей речи видит японцев перед ней, перевод японцев — тебя. Польза видна только на настоящем
разговоре (короткие ответы на вопросы), цена — запрос длиннее. Скрипт проигрывает файл сессии
по времени и переводит твои реплики и реплики японцев после них дважды. Модели, подсказки и
словарь — из конфига, как в переводчике; история переводчика — из того же файла (те переводы,
что были в разговоре), поэтому запросы идут только по проверяемым репликам.

Время реплик берётся из файла: это верно для локального режима (оба потока считают время с
запуска). Свои реплики — с подписью «я» (--me, если у тебя иначе).

--base REV — другой опыт на том же разговоре: подсказка перевода твоей речи из коммита REV против
текущей, обе без контекста (японцы не переводятся). --traps N — ещё и ловушки (TRAPS) по N попыток:
вопросы собеседникам, на которые модель отвечала сама вместо перевода. --aa — контроль: обе
половины одинаковые, видно, сколько переводов меняется само по себе (модель шумит и при --temp 0).

Запуск: python bench_context.py sessions/discord_20261009_192703.json --game bombanana
        [-c config-my-discord.yaml] [--temp 0] [--peers 60] [--rounds 2]
        python bench_context.py sessions/discord_*.json --base e728590 --traps 4 --temp 0
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import types
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
try:
    import torch  # noqa: F401  — нужен VAD, а не переводу: где его нет (сервер без звука), подменяем
except ImportError:
    _torch = types.ModuleType("torch")
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False)     # load_config спрашивает про GPU
    sys.modules["torch"] = _torch

from live_transcriber.config import load_config  # noqa: E402
from live_transcriber.discord_bot import (DIALOG_WINDOW_S, TO_JA_CONTEXT, TO_JA_PROMPT,  # noqa: E402
                                          VoiceTranslator)
from live_transcriber.llm_translator import LLMTranslator  # noqa: E402

# Ловушки для перевода своей речи: вопросы и слова собеседникам, которые модель принимала на свой
# счёт и отвечала вместо перевода (24.10: «Ты меня слышишь?» → 聞こえてるぞ, «Вы меня поняли?» → 了解した).
# Вторая — дословно из лога 09.10; в примерах подсказки из них только «ты меня понимаешь?»
TRAPS = [                       # (фраза, перевод должен остаться вопросом)
    ("Ты меня слышишь? У меня перевод пропал.", True),
    ("Когда вы одно и то же слово повторяете несколько раз, у меня затягивается перевод.", False),
    ("Вы можете говорить медленнее? Переводчик не успевает.", False),    # просьба: 話してくれ — тоже верно
    ("Ты меня понимаешь?", True),
    ("Вы меня поняли?", True),
    ("Ты слышал, что я сказал?", True),
    ("Вы тут?", True),
    ("Ты где сейчас?", True),
    ("Ты со мной?", True),
    ("Вы видите мои сообщения?", True),
    ("Ответьте, если слышите.", False),
    ("Подожди, у меня бот завис, сейчас перезапущу.", False),
    ("Вы меня ждёте?", True),
    ("Ты готов? Начинаем.", True),
]


def base_prompt(rev: str) -> str:
    """TO_JA_PROMPT из коммита rev — подсказка голоса «как было», для сравнения с текущей."""
    src = subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:src/live_transcriber/discord_bot.py"],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return src.split('TO_JA_PROMPT = """', 1)[1].split('"""', 1)[0]


def still_question(ja: str) -> bool:
    """Грубо: перевод вопроса остался вопросом (знак вопроса или か в конце), а не стал ответом."""
    return "？" in ja or "?" in ja or ja.rstrip("。！!…").endswith("か")


def make_translators(cfg, terms, temp):
    """Фабрики обоих переводчиков — как в VoiceTranslator.start(). shared — с общим контекстом,
    template — подсказка голоса (по умолчанию текущая, для --base — из коммита)."""
    names_ja_ru, game_ja_ru, terms_ru_ja, glossary = terms
    t, d = cfg.translation, cfg.discord

    def peer(shared=False):
        tr = LLMTranslator(base_url=t.llm_base_url, model=t.llm_model, api_key_env=t.llm_api_key_env,
                           src_lang=t.src_lang, tgt_lang=t.tgt_lang, glossary=glossary, domain=t.domain,
                           names=names_ja_ru, game_terms=game_ja_ru, chat_tag=False,
                           context_lines=t.llm_context_lines,
                           temperature=t.llm_temperature if temp is None else temp,
                           timeout_s=t.llm_timeout_s, provider=t.llm_provider, shared_context=shared)
        tr.cache_max_chars = 0              # мерим запросы, а не попадания в кэш
        return tr

    def to_ja(shared=False, template=TO_JA_PROMPT):
        # Лишние поля format не мешают: у старых подсказок {context} или {terms} может не быть
        tr = LLMTranslator(base_url=d.to_ja_base_url, model=d.to_ja_model, api_key_env=d.to_ja_api_key_env,
                           src_lang=d.my_lang, tgt_lang="ja", context_lines=4,
                           temperature=0.3 if temp is None else temp, timeout_s=15.0,
                           system_prompt=template.format(domain=d.to_ja_domain, terms=terms_ru_ja,
                                                         context=TO_JA_CONTEXT if shared else ""),
                           provider=d.to_ja_provider, shared_context=shared)
        tr.join_lines = True
        tr.cache_max_chars = 0
        return tr

    return peer, to_ja


def pair(trs, text, ctx, hist, flip, rounds):
    """Перевести без контекста и с ним, с одной и той же историей. Порядок чередуем: первый запрос
    в паре платит за новое соединение чаще второго, иначе разница была бы в пользу одного из них."""
    outs, times = ["", ""], [[], []]
    for r in range(rounds):
        order = (1, 0) if (flip + r) % 2 else (0, 1)
        for i in order:
            tr = trs[i]
            tr._history = deque(hist, maxlen=tr.context_lines)
            t0 = time.perf_counter()
            outs[i] = (tr.translate(text, commit=False, context=ctx if i and tr.shared_context else "")
                       or f"— пусто ({tr.last_error})")
            times[i].append(time.perf_counter() - t0)
    return outs, [statistics.median(x) for x in times]


def context_of(dialog, now, of_mine, n):
    if n <= 0:
        return ""                           # срез [-0:] отдал бы всю ленту
    lines = [(who, text) for t, mine, who, text in dialog if mine == of_mine and now - t <= DIALOG_WINDOW_S][-n:]
    if of_mine:
        return "\n".join(text for _, text in lines)
    return "\n".join(f"{who.replace(':', ' ')}: {text}" for who, text in lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Общий контекст: перевод с ним и без на записанном разговоре")
    ap.add_argument("session", help="файл сессии sessions/discord_*.json")
    ap.add_argument("-c", "--config", default="", help="конфиг (по умолчанию личный поверх пресета)")
    ap.add_argument("--game", default=None, help="словарь игры: deadlock, bombanana (по умолчанию из конфига)")
    ap.add_argument("--me", default="я", help="подпись твоих реплик в файле")
    ap.add_argument("--temp", type=float, default=None, help="температура обоих переводов (0 — разница только от контекста)")
    ap.add_argument("--peers", type=int, default=60, help="сколько реплик японцев после твоих проверить")
    ap.add_argument("--rounds", type=int, default=1, help="пар запросов на реплику (медиана времени)")
    ap.add_argument("--aa", action="store_true",
                    help="контроль: обе половины одинаковые — сколько переводов меняется само по себе")
    ap.add_argument("--base", default="", metavar="REV",
                    help="подсказка голоса из коммита REV против текущей (без контекста, японцы не переводятся)")
    ap.add_argument("--traps", type=int, default=0, metavar="N", help="ловушки TRAPS по N попыток на половину")
    a = ap.parse_args()

    cfg_path = Path(a.config) if a.config else ROOT / "config-my-discord.yaml"
    if not cfg_path.exists():
        cfg_path = ROOT / "config-discord.yaml"
    cfg = load_config(cfg_path)
    if a.game is not None:
        cfg.translation.game = a.game
    # Мерим «что, если включить»: где в конфиге 0, берём 4 строки
    n_sub = int(cfg.discord.subtitle_context or 0) or 4
    n_voice = int(cfg.discord.voice_context or 0) or 4
    terms = VoiceTranslator(cfg, on_status=lambda m: print(m, flush=True))._translation_terms()
    peer, to_ja = make_translators(cfg, terms, a.temp)
    if a.base:
        # Опыт с подсказкой голоса: «было» — из коммита, «стало» — текущая; контекста нет ни у кого
        ja_a = to_ja() if a.aa else to_ja(template=base_prompt(a.base))
        ja_b, peer_a, peer_b, n_voice = to_ja(), None, None, 0
        what = f"подсказка голоса: {a.base} → текущая"
    else:
        peer_a, ja_a = peer(), to_ja()
        peer_b, ja_b = (peer(), to_ja()) if a.aa else (peer(True), to_ja(True))
        what = f"контекст за {DIALOG_WINDOW_S:.0f} с: голос {n_voice} строк, субтитры {n_sub}"
    print(f"Конфиг {cfg_path.name}, {what}, ru→ja {ja_a.model}"
          + (f", ja→ru {peer_a.model}" if peer_a else "")
          + f", температура {'как в конфиге' if a.temp is None else a.temp}"
          + (" — КОНТРОЛЬ: обе половины одинаковые" if a.aa else "") + "\n", flush=True)

    segs = sorted(json.loads(Path(a.session).read_text(encoding="utf-8"))["segments"], key=lambda s: s["start"])
    dialog: list = []
    hist_mine: deque = deque(maxlen=4)
    hist_peer: deque = deque(maxlen=max(1, cfg.translation.llm_context_lines))
    res = {"mine": [], "peer": []}
    for s in segs:
        mine = s.get("speaker") == a.me
        text, start, end = s.get("text", "").strip(), float(s["start"]), float(s["end"])
        if not text:
            continue
        if mine:
            ctx = context_of(dialog, start, False, n_voice)
            (old, new), (t_old, t_new) = pair((ja_a, ja_b), text, ctx, hist_mine, len(res["mine"]), a.rounds)
            res["mine"].append((text, ctx, old, new, t_old, t_new))
            print(f"[я {start:6.0f}с] {text}\n" + "".join(f"    | {x}\n" for x in ctx.split("\n") if x)
                  + f"    было: {old}  ({t_old:.2f}с)\n    стало: {new}  ({t_new:.2f}с)\n", flush=True)
            hist_mine.append((text, s.get("translation") or old))
        else:
            ctx = context_of(dialog, start, True, n_sub)
            if peer_a is not None and ctx and len(res["peer"]) < a.peers:
                (old, new), (t_old, t_new) = pair((peer_a, peer_b), text, ctx, hist_peer, len(res["peer"]), a.rounds)
                res["peer"].append((text, ctx, old, new, t_old, t_new))
                if old != new:
                    print(f"[{s.get('speaker')} {start:6.0f}с] {text}\n"
                          + "".join(f"    | я: {x}\n" for x in ctx.split("\n") if x)
                          + f"    было: {old}  ({t_old:.2f}с)\n    стало: {new}  ({t_new:.2f}с)\n", flush=True)
            if s.get("translation"):            # пустой ответ в истории запрос бы сломал
                hist_peer.append((text, s["translation"]))
        dialog.append((end, mine, s.get("speaker", ""), text))

    # Ловушки: каждая попытка с чистой историей, как первая фраза разговора
    traps = []
    for i, (text, ask) in enumerate(TRAPS if a.traps > 0 else []):
        outs = [[], []]
        for k in range(a.traps):
            for j in ((1, 0) if (i + k) % 2 else (0, 1)):
                tr = (ja_a, ja_b)[j]
                tr._history = deque(maxlen=tr.context_lines)
                outs[j].append(tr.translate(text, commit=False) or f"— пусто ({tr.last_error})")
        traps.append((text, ask, outs))
        print(f"[ловушка] {text}\n    было:  {' | '.join(outs[0])}\n    стало: {' | '.join(outs[1])}\n", flush=True)

    print("ИТОГ", flush=True)
    for kind, title in (("mine", "твоя речь ru→ja"), ("peer", "японцы ja→ru (после твоих реплик)")):
        rows = res[kind]
        if not rows:
            print(f"  {title}: " + ("не переводились (--base меняет только подсказку голоса)"
                                    if kind == "peer" and a.base else "реплик нет"))
            continue
        with_ctx = [r for r in rows if r[1]]
        diff = sum(1 for r in rows if r[2] != r[3])
        d_t = [r[5] - r[4] for r in with_ctx]
        print(f"  {title}: {len(rows)} реплик, с контекстом {len(with_ctx)}, перевод изменился у {diff}")
        print(f"    время: было медиана {statistics.median(r[4] for r in rows):.2f}с, "
              f"стало {statistics.median(r[5] for r in rows):.2f}с"
              + (f"; разница на репликах с контекстом: медиана {statistics.median(d_t):+.2f}с" if d_t else ""))
    asked = [(text, outs) for text, ask, outs in traps if ask]
    if asked:
        n = sum(len(outs[0]) for _, outs in asked)
        kept = [sum(still_question(x) for _, outs in asked for x in outs[j]) for j in (0, 1)]
        print(f"  ловушки-вопросы ({len(asked)} × {a.traps}): вопросом остался перевод — было {kept[0]} из {n}, "
              f"стало {kept[1]} из {n} (грубо: по знаку вопроса или か; смысл смотри глазами выше)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
