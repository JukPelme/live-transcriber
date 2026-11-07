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
    hand = gt.load_game_terms("deadlock", game_data=False)
    bad += ok(len(hand.ja_ru()) < 1700 and len(hand.ru_ja()) < 1700,
              f"ручной словарь компактный: ja→ru {len(hand.ja_ru())}, ru→ja {len(hand.ru_ja())} символов")
    # С данными игры (bench_game_terms.py, 05.11, flash-lite): субтитрам — весь список, медиана перевода +0.08 с.
    # В подсказке голоса весь список ломал ловушки-вопросы («Ты готов? Начинаем.» → ответ 3 из 8), даже одни
    # предметы — 2 из 12. Поэтому голосу — только ручной словарь, а предметы — те, что прозвучали (voice_terms)
    bad += ok(len(ja_ru) < 13000 and len(ru_ja) < 1700,
              f"с данными игры: субтитры {len(ja_ru)}, голос {len(ru_ja)} символов (голос — только ручной словарь)")
    # Сокращения, которые flash-lite сама не узнала: со всем списком «カース» уходило в «Кару» (Scourge)
    bad += ok("呪いの遺物/カース = Проклятая реликвия" in ja_ru and "基礎拡張マガジン/拡マガ = Увеличенный магазин" in ja_ru
              and "Проклятая реликвия = 呪いの遺物" in ru_ja,
              "сокращения японцев (カース, 拡マガ) — в ручном словаре, клону — официальное название")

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


def check_game_data(gt) -> int:
    """glossaries/game_data/<игра>.yaml (update_deadlock_glossary.py) идёт после ручного словаря: ручное
    первым, повторы написаний оттуда отбрасываются, запись без русского или японского — целиком."""
    import tempfile
    bad = 0
    base = Path(tempfile.mkdtemp())
    (base / "glossaries" / "game_data").mkdir(parents=True)
    (base / "glossaries" / "x.yaml").write_text(
        "heroes:\n  Alpha: {ru: [Альфа], ja: [アルファ]}\nterms:\n  Test: {ru: [тест], ja: [テスト]}\n", encoding="utf-8")
    (base / "glossaries" / "game_data" / "x.yaml").write_text(
        "items:\n"
        "  Item: {ru: [Предмет], ja: [アイテム]}\n"
        "  Same Ru: {ru: [Тест], ja: [テスト2]}\n"           # русское уже есть (без учёта регистра)
        "  Same Ja: {ru: [Новый], ja: [テスト]}\n"            # японское уже есть
        "abilities:\n"
        "  Strike: {ru: [Удар], ja: [アルファ, ストライク], hero: Alpha, slot: 4, voice: false}\n", encoding="utf-8")
    t = gt.load_game_terms("x", base_dir=base)
    names = [en for en, _, _ in t.entries]
    bad += ok(names == ["Alpha", "Test", "Item", "Strike"],
              f"ручное первым, повторы из данных игры отброшены ({names})")
    bad += ok("アイテム = Предмет" in t.ja_ru() and "ストライク = Удар" in t.ja_ru() and "アルファ/" not in t.ja_ru(),
              f"занятое написание убрано из записи, остальное осталось: «{t.ja_ru()}»")
    bad += ok(getattr(t, "from_game_data", None) == 2, f"сколько записей из данных игры: {getattr(t, 'from_game_data', None)}")
    bad += ok(t.ru_ja() == "Альфа = アルファ; тест = テスト",
              f"подсказка голоса — только ручной словарь: «{t.ru_ja()}»")
    said = [t.voice_terms("купи Предмет быстрее"), t.voice_terms("купи предметы"), t.voice_terms("бей удар"),
            t.voice_terms("ничего такого"), t.voice_terms("тест альфа")]
    bad += ok(said == ["Предмет = アイテム", "Предмет = アイテム", "", "", ""],
              f"голосу — названия из данных игры, что есть в реплике (падеж не важен), без voice: false и ручных: {said}")
    bad += ok(set(gt.list_games(base)) == {"x", "bombanana", "deadlock"},
              f"папка game_data — не отдельная игра в списке: {gt.list_games(base)}")
    only = gt.load_game_terms("x", base_dir=base, game_data=False)
    bad += ok([en for en, _, _ in only.entries] == ["Alpha", "Test"], "game_data=False — только ручной словарь")

    d = gt.load_game_terms("deadlock")
    bad += ok("テスラバレット = Тесла-пули" in d.ja_ru() and d.voice_terms("У меня уже тесла-пули") == "Тесла-пули = テスラバレット",
              "Deadlock: предмет по-русски как в русском клиенте, клону — как в японском")
    forms = [d.voice_terms("Возьми беговые ботинки, чтобы убегать"), d.voice_terms("Нет беговых ботинок"),
             d.voice_terms("Он с глушителем")]
    bad += ok(forms == ["Беговые ботинки = スプリントブーツ", "Беговые ботинки = スプリントブーツ", "Глушитель = サイレンサー"],
              f"падежи не мешают: «беговых ботинок», «с глушителем» ({forms})")
    bad += ok(d.voice_terms("Нужен обряд") == "" and "Обряд лечения" in d.voice_terms("Мне нужен обряд лечения"),
              "название из двух слов — только когда прозвучали оба («обряд» один — не предмет)")
    bad += ok(d.voice_terms("Ты готов? Начинаем.") == "" and d.voice_terms("Ты меня слышишь?") == "",
              "обычная фраза — к подсказке голоса ничего не добавляется (поэтому ловушки как раньше)")
    bad += ok("ヘイズ = Хейз" in d.ja_ru() and "Пелена" not in d.ru_ja() and d.from_game_data > 300,
              f"герои — по-прежнему из ручного словаря, из данных игры {d.from_game_data} записей")
    bad += ok("バレットダンス = Танец пуль" in d.ja_ru() and "Танец пуль" not in d.ru_ja()
              and d.voice_terms("осторожно, танец пуль") == "",
              "способности — в субтитрах, в голосе их нет")
    return bad


def check_subtitle_terms(gt) -> int:
    """Окно стрима: в подсказке только ручной словарь (герои, сокращения японцев), а предметы и способности из
    данных игры — в запрос той фразы, где прозвучали (subtitle_terms). Весь список — 12.7 тыс. знаков в каждом
    запросе: у qwen3.5-9b на OpenRouter повтор не кэшируется (07.11 ключ Димы упёрся в лимит). «Прозвучало» — во
    фразе есть четыре знака названия подряд, так узнаётся и искажённое; куски из одной хираганы не в счёт."""
    import tempfile
    bad = 0
    base = Path(tempfile.mkdtemp())
    (base / "glossaries" / "game_data").mkdir(parents=True)
    (base / "glossaries" / "x.yaml").write_text(
        "heroes:\n  Alpha: {ru: [Альфа], ja: [アルファ]}\nterms:\n  Test: {ru: [тест], ja: [テスト]}\n", encoding="utf-8")
    (base / "glossaries" / "game_data" / "x.yaml").write_text(
        "items:\n"
        "  Item: {ru: [Предмет], ja: [アイテム]}\n"
        "  Two Words: {ru: [Два слова], ja: [ツー・ワーズ]}\n"
        "abilities:\n"
        "  Strike: {ru: [Удар], ja: [ストライク], voice: false}\n"
        "  Claw: {ru: [Коготь], ja: [クロー], voice: false}\n"
        "  Granny: {ru: [Бабуся], ja: [おばあちゃんの長い脚], voice: false}\n"
        "  Helpers: {ru: [Помощники], ja: [おてつだい], voice: false}\n", encoding="utf-8")
    t = gt.load_game_terms("x", base_dir=base)
    hand = t.ja_ru(game_data=False)
    bad += ok(hand == "アルファ = Альфа; テスト = тест", f"game_data=False — только ручной словарь: «{hand}»")
    want = {"アイテムを買った": "アイテム = Предмет", "ｱｲﾃﾑ買った": "アイテム = Предмет",
            "ストライク！": "ストライク = Удар", "ストライプで": "ストライク = Удар",
            "ストラップ": "", "ツーワーズと": "ツー・ワーズ = Два слова", "ツー・ワーズ": "ツー・ワーズ = Два слова",
            "クローで": "クロー = Коготь", "クロスして": "", "おばあちゃんの長い脚で": "おばあちゃんの長い脚 = Бабуся",
            "おばあちゃんのシールド": "", "リンちゃんのまま": "", "おてつだいしよう": "おてつだい = Помощники", "てつだい": "",
            "アルファとテスト": "", "こんにちは": "", "": ""}
    said = {s: t.subtitle_terms(s) for s in want}
    bad += ok(said == want, "по фразе: предмет и способность; узкая катакана как обычная; искажённое (ストライプ) по четырём "
              "знакам подряд, трёх мало (ストラップ); точка в названии не мешает; короткое — только целиком (クロス ≠ クロー); "
              "куски из хираганы не в счёт (おばあちゃん — не «Бабуся»), название из одной хираганы — только целиком; ручное и "
              "обычная фраза — без добавки" + ("" if said == want else f": {[(s, v) for s, v in said.items() if v != want[s]]}"))
    bad += ok(gt._ja_grams("・") == () and gt._ja_grams(" ") == (), "«название» из одних точек и пробелов ни с чем не совпадает")

    d = gt.load_game_terms("deadlock")
    hand = d.ja_ru(game_data=False)
    bad += ok("ヘイズ = Хейз" in hand and "呪いの遺物/カース = Проклятая реликвия" in hand and "テスラバレット" not in hand
              and len(hand) < 1700,
              f"Deadlock: стриму в подсказку герои и сокращения, без данных игры — {len(hand)} знаков вместо {len(d.ja_ru())}")
    items = d.subtitle_terms("テスラバレットとホロウポイント積んだ")
    bad += ok("テスラバレット = Тесла-пули" in items and "ホロウポイント = Разрывник" in items and "ヘイズ" not in items,
              "фраза с двумя предметами — оба в добавке")
    said = d.subtitle_terms("スピリットライブスケールが回復しているって言うのかな?")
    bad += ok("スピリットライフスティール = Спиритическая кража здоровья" in said and "ライフストライク" not in said,
              "искажённое распознаванием название узнано («スピリットライブスケール» со стрима 09.10), а похожее по трём "
              "знакам «ライフストライク» — нет: со всеми тройками модель выбирала его")
    said = d.subtitle_terms("おばあちゃんのシールドなんだ。") + d.subtitle_terms("将来オートでわらび使うから")
    bad += ok("Длинноногая бабуся" not in said and "Сверхбыстрая стрельба" not in said,
              f"обычные «おばあちゃん» и «オート» не тянут способность и предмет (было: «щит Длинноногой бабуси»): «{said}»")
    bad += ok(d.subtitle_terms("今日はありがとう、また明日ね") == "" and d.subtitle_terms("拡マガ買った？") == "",
              "обычная фраза и сокращение из ручного словаря — без добавки")
    import bench_game_terms as bgt
    sizes = [len(d.subtitle_terms(s)) for s, _, _ in bgt.SUBS]
    bad += ok(max(sizes) < 1500, f"добавка на фразах замера — до {max(sizes)} знаков (весь список {len(d.ja_ru())})")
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
    bad += ok(any("из данных игры" in str(m) and "только в субтитры" in str(m) for m in said),
              f"в лог: сколько названий из данных игры и сколько только в субтитры ({[m for m in said if 'Словарь' in str(m)]})")

    # Предметы из данных игры — только в запрос, где они прозвучали; обычная фраза и субтитры — без добавки
    class Tr:
        def __init__(self):
            self.calls = []

        def translate(self, text, **kw):
            self.calls.append(kw)
            return "ok"

    tr = Tr()
    vt._context = lambda of_mine: ("", 0)
    vt._translate(tr, "У меня уже тесла-пули", mine=True)
    vt._translate(tr, "Ты готов? Начинаем.", mine=True)
    vt._translate(tr, "у него тесла-пули", mine=False)        # субтитры: добавки нет, что бы ни пришло
    extra = tr.calls[0].get("extra_system", "")
    bad += ok("Тесла-пули = テスラバレット" in extra and bot.TO_JA_ITEMS.split("{")[0].strip() in extra,
              f"твоя реплика с предметом: в подсказку добавлено его японское название ({extra.strip()!r})")
    bad += ok("extra_system" not in tr.calls[1] and "extra_system" not in tr.calls[2],
              "обычная фраза и субтитры собеседника — запрос как раньше, без добавки")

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

    # Поля окна — словарём, как их снимает _settings_dict при Старте (сборка конфига идёт в другом потоке)
    w = app.DiscordApp.__new__(app.DiscordApp)
    w.dir = ROOT
    w._post = lambda *a: None
    s = {"config": "config-discord.yaml", "whisper": "large-v3-turbo", "llm_model": "", "my_silence": 0.8,
         "tts": "qwen", "tts_volume": 1.0, "turn": True, "domain": "", "names": "わらび=Вараби, ボス",
         "game": "deadlock"}
    cfg = w._build_config(s)
    bad += ok(cfg.transcription.initial_prompt in ("", None) and cfg.translation.terms == "わらび=Вараби, ボス",
              f"окно: имена в перевод, whisper без подсказки (initial_prompt={cfg.transcription.initial_prompt!r})")
    bad += ok(cfg.translation.game == "deadlock", "окно: выбранная игра в конфиге")
    s["game"] = app.NO_GAME
    bad += ok(w._build_config(s).translation.game == "", "окно: «(нет)» — без словаря")
    return bad


def main() -> int:
    bot, gt, lt = load()
    bad = (check_dictionary(gt) + check_game_data(gt) + check_subtitle_terms(gt) + check_names(gt)
           + check_prompts(bot, lt) + check_wiring(bot) + check_window())
    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
