"""Тест словаря игры и имён в переводе (game_terms.py, обе подсказки, окно Discord).

Зачем. Whisper слышит японские имена героев как попало («ラフトキング» вместо ラットキング),
а без подсказки перевод выдумывает («Рафт-Кинг»). Словарь идёт только в перевод, и здесь
проверяется именно это: он доходит до обоих переводчиков, не трогает распознавание, не ломает
стримовую подсказку и не цепляется к обычным словам (замер 21.10: записи цветных линий
превращали «вторая сверху синяя» в «синюю линию» — их больше нет, и тест это стережёт).

Запуск: python test_game_terms.py   (torch, tkinter, faster-whisper подменены заглушками)
"""

from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path

ROOT = Path(__file__).parent

# Состав Deadlock на 21.10.2026: senseos.gg (43 на сборке 6795) + Nurse Harrow (вышла 20.10)
ROSTER = {
    "Abrams", "Apollo", "Baba", "Bebop", "Billy", "Calico", "Celeste", "Deadman Danny", "Drifter", "Dynamo",
    "Graves", "Grey Talon", "Haze", "Holliday", "Infernus", "Ivy", "Kelvin", "Lady Geist", "Lash", "McGinnis",
    "Mina", "Mirage", "Mo & Krill", "Nurse Harrow", "Paige", "Paradox", "Pocket", "Rat King", "Rem", "Seven",
    "Shiv", "Silver", "Sinclair", "Solomon", "The Doorman", "Venator", "Victor", "Vindicta", "Violet", "Viscous",
    "Vyper", "Warden", "Wraith", "Yamato",
}


def stub(name: str, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def load():
    stub("torch", hub=types.SimpleNamespace(load=lambda *a, **k: (None, None)),
         cuda=types.SimpleNamespace(is_available=lambda: False))
    stub("faster_whisper", WhisperModel=object)
    tk = stub("tkinter", Tk=object, Toplevel=object, Label=object, StringVar=object)
    stub("tkinter.font")
    tk.font = sys.modules["tkinter.font"]
    sys.path.insert(0, str(ROOT / "src"))
    import live_transcriber.discord_bot as bot
    import live_transcriber.game_terms as gt
    import live_transcriber.llm_translator as lt
    return bot, gt, lt


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


def check_dictionary(gt) -> int:
    bad = 0
    t = gt.load_game_terms("deadlock")
    import yaml
    data = yaml.safe_load((ROOT / "glossaries" / "deadlock.yaml").read_text(encoding="utf-8"))
    heroes = set(data["heroes"])
    bad += ok(heroes == ROSTER, f"герои: {len(heroes)} (ждём {len(ROSTER)})"
              + (f", лишние {sorted(heroes - ROSTER)}, нет {sorted(ROSTER - heroes)}" if heroes != ROSTER else ""))

    ja_forms = [j for _, _, ja in t.entries for j in ja]
    ru_forms = [r.lower() for _, ru, _ in t.entries for r in ru]
    dup_ja = sorted({j for j in ja_forms if ja_forms.count(j) > 1})
    dup_ru = sorted({r for r in ru_forms if ru_forms.count(r) > 1})
    bad += ok(not dup_ja and not dup_ru, f"написания не повторяются между записями"
              + (f": ja {dup_ja}, ru {dup_ru}" if dup_ja or dup_ru else ""))

    # Русские формы не должны совпадать с обычными словами цвета: «синяя линия» цеплялась к «синяя»
    import re
    color = re.compile(r"(?<!\w)(син|жёлт|желт|зелён|зелен|красн)(ий|яя|ее|ие|ая|ый|ой|ую|юю|ей)(?!\w)")
    colored = [r for r in ru_forms if color.search(r)]
    bad += ok(not colored, f"нет записей с цветами (ловили «вторая сверху синяя»){': ' + str(colored) if colored else ''}")

    ja_ru, ru_ja = t.ja_ru(), t.ru_ja()
    bad += ok("ラットキング = Рэт Кинг" in ja_ru and "リフト/不安定な裂け目 = рифт" in ja_ru,
              "ja→ru: «ラットキング = Рэт Кинг», «リフト/不安定な裂け目 = рифт»")
    bad += ok("Рэт Кинг/Крысиный король = ラットキング" in ru_ja and "ульта = ウルト" in ru_ja,
              "ru→ja: «Рэт Кинг/Крысиный король = ラットキング», «ульта = ウルト»")
    bad += ok(len(ja_ru) < 1500 and len(ru_ja) < 1500,
              f"подсказка компактная: ja→ru {len(ja_ru)}, ru→ja {len(ru_ja)} символов (замер: на задержку не влияет)")

    bad += ok(gt.load_game_terms("") is None, "пустая игра — без словаря")
    try:
        gt.load_game_terms("no-such-game")
        bad += ok(False, "неизвестная игра должна дать понятную ошибку")
    except ValueError as e:
        bad += ok("deadlock" in str(e), f"неизвестная игра: «{e}»")
    bad += ok({"deadlock", "bombanana"} <= set(gt.list_games()), f"список словарей: {gt.list_games()}")

    # BOMBANANA: роли-обезьяны — как в русской и японской версии игры. Без словаря 09.10:
    # «いわざる» → «Эм, не скажу», «ミザル» → «Мидзару»; со словарём 9 из 11, в трёх прогонах 32 из 33
    b = gt.load_game_terms("bombanana")
    ja_ru, ru_ja = b.ja_ru(), b.ru_ja()
    bad += ok("見猿/見ざる/ミザル = Слепая" in ja_ru and "聞か猿/聞かざる/キカザル = Глухая" in ja_ru
              and "言わ猿/言わざる/イワザル/岩ザル = Немая" in ja_ru,
              "BOMBANANA ja→ru: три роли со всеми написаниями (岩ザル — так whisper слышит 言わざる)")
    bad += ok("Немая/Немая обезьяна = 言わ猿" in ru_ja and "руководство/инструкция/мануал = 爆弾解除マニュアル" in ru_ja,
              "BOMBANANA ru→ja: роли и руководство — как в японской версии")
    return bad


def check_names(gt) -> int:
    bad = 0
    pairs, names = gt.parse_names("わらび=Вараби, クロッくん96、 ボス ,")
    bad += ok(pairs == {"わらび": "Вараби"} and names == ["わらび", "クロッくん96", "ボス"],
              f"поле окна разобрано: {pairs}, {names}")
    line = gt.ru_ja_names({"わらび": "Вараби", "ワラビ": "Вараби", "ボス": "Босс"}, ["わらび", "クロッくん96"])
    bad += ok(line == "Вараби = わらび; Босс = ボス; クロッくん96",
              f"имена для своей речи без повторов: «{line}»")
    return bad


def check_prompts(bot, lt) -> int:
    bad = 0
    # ru→ja: без имён и словаря подсказка ровно прежняя — блок {terms} пустой
    plain = bot.TO_JA_PROMPT.format(domain="D", terms=bot.to_ja_terms("", ""), context="")
    bad += ok("D\nПравила:" in plain and "{" not in plain, "ru→ja без словаря: подсказка прежняя")
    full = bot.TO_JA_PROMPT.format(domain="D", terms=bot.to_ja_terms("Рэт Кинг = ラットキング", "Вараби = わらび"),
                                   context="")
    bad += ok("Вараби = わらび" in full and "Рэт Кинг = ラットキング" in full and "弾がない" in full,
              "ru→ja со словарём: имена, словарь и строка про слова-двойники («нет патронов»)")
    # Вопрос собеседникам — не к переводчику: без этого «Ты меня слышишь?» озвучивалось ответом 聞こえてるぞ
    rule = plain.split("- Не комментируй", 1)[-1].split("\n- ", 1)[0]
    bad += ok("ты не участник разговора" in rule and "俺の言ってること分かる？" in rule and "о переводе" in rule
              and "«вы», «ты» — это они" not in plain,
              "ru→ja: «ты не участник разговора», вопрос — вопросом, без «вы/ты — это они» (давало お前ら)")

    base = dict(base_url="http://localhost:1234/v1", glossary={"わらび": "Вараби"}, domain="X", names="わらび")
    stream = lt.LLMTranslator(**base)._system
    bad += ok("[Чат]" in stream and "живого стрима" in stream and "Названия из игры" not in stream,
              "стрим: правило [Чат] на месте, строки словаря нет")
    voice = lt.LLMTranslator(**base, chat_tag=False, game_terms="ラットキング = Рэт Кинг")._system
    bad += ok("[Чат]" not in voice and "голосового чата" in voice and "стрим" not in voice,
              "разговор в Discord: без правила [Чат] и без слова «стрим»")
    bad += ok("ラットキング = Рэт Кинг" in voice and "не ники" in voice and "положил в карман" in voice,
              "словарь отдельной строкой («не ники» — правило про чат его не спутает) с примером-двойником")
    # Английские слова катаканой: в разговоре переводить по смыслу («Ап, ап, ред ап» 09.10), в стриме — без изменений
    bad += ok("アップ = вверх" in voice and "アップ" not in stream,
              "правило про английские слова катаканой — в разговоре, стрима не касается")
    return bad


def check_wiring(bot) -> int:
    """VoiceTranslator._translation_terms: словарь и имена доходят до переводчиков, whisper не трогают."""
    from live_transcriber.config import load_config
    bad = 0
    cfg = load_config(str(ROOT / "config-discord.yaml"))
    cfg.translation.terms = "クロッくん96=Куро-сан, アスカナ"
    prompt_before = cfg.transcription.initial_prompt
    vt = bot.VoiceTranslator.__new__(bot.VoiceTranslator)
    vt.cfg = cfg
    said = []
    vt._on_status = said.append
    names, game, terms, glossary = vt._translation_terms()
    bad += ok("クロッくん96" in names and "アスカナ" in names, f"имена ja→ru: «{names}»")
    bad += ok("ラットキング = Рэт Кинг" in game, "словарь игры для ja→ru загружен из пресета")
    bad += ok("Куро-сан = クロッくん96" in terms and "ラットキング" in terms and "Вараби = わらび" in terms,
              "блок ru→ja: имена из окна, имена из yaml и словарь игры")
    bad += ok(glossary.get("クロッくん96") == "Куро-сан" and glossary.get("わらび") == "Вараби",
              "пары из окна дописаны к словарю подмен ja→ru")
    bad += ok(cfg.transcription.initial_prompt == prompt_before, "подсказка whisper не тронута")
    bad += ok(any("Словарь игры: deadlock" in str(m) for m in said), "в лог: какой словарь подключён")

    cfg.translation.game = "no-such-game"
    said.clear()
    names, game, terms, _ = vt._translation_terms()
    bad += ok(game == "" and "ラットキング" not in terms and any("не загрузился" in str(m) for m in said),
              "битое имя игры: перевод без словаря, причина в логе, без падения")
    return bad


def check_window() -> int:
    """Окно: поле «Имена и термины» уходит в перевод, а не в подсказку whisper; «(нет)» выключает словарь."""
    import live_transcriber.app_discord as app
    bad = 0

    class Var:
        def __init__(self, v): self.v = v
        def get(self): return self.v

    w = app.DiscordApp.__new__(app.DiscordApp)
    w.dir = ROOT
    w.v_config, w.v_whisper, w.v_llm = Var("config-discord.yaml"), Var("large-v3-turbo"), Var("")
    w.v_silence, w.v_tts, w.v_volume, w.v_turn = Var(0.8), Var("qwen"), Var(1.0), Var(True)
    w.v_domain, w.v_names, w.v_game = Var(""), Var("わらび=Вараби, ボス"), Var("deadlock")
    cfg = w._build_config()
    bad += ok(cfg.transcription.initial_prompt in ("", None) and cfg.translation.terms == "わらび=Вараби, ボス",
              f"окно: имена в перевод, whisper без подсказки (initial_prompt={cfg.transcription.initial_prompt!r})")
    bad += ok(cfg.translation.game == "deadlock", "окно: выбранная игра в конфиге")
    w.v_game = Var(app.NO_GAME)
    bad += ok(w._build_config().translation.game == "", "окно: «(нет)» — без словаря")
    return bad


def main() -> int:
    bot, gt, lt = load()
    bad = check_dictionary(gt) + check_names(gt) + check_prompts(bot, lt) + check_wiring(bot) + check_window()
    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
