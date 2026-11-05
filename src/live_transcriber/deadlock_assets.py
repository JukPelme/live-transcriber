"""Предметы и способности Deadlock из данных самой игры — для словаря переводчика.

Источник — открытый справочник deadlock-api (https://api.deadlock-api.com, MIT): названия из клиента
игры на всех её языках, у одной вещи id одинаковый во всех языках. Собирает файл
update_deadlock_glossary.py в glossaries/game_data/deadlock.yaml, game_terms.py кладёт эти записи
после ручного словаря.

Зачем. В ручном словаре 44 героя и 15 объектов карты, предметов и способностей в нём нет. Японцы
зовут предметы по-своему (拡マガ = 基礎拡張マガジン), и без словаря перевод выдумывает название.
Игра у Димы на русском: в субтитрах — русское название из клиента, клон говорит японское из клиента.
Идея — из deadlock-jimaku (Chiji1108): модели хватает официальных названий, сокращения и ослышки
она узнаёт сама.
"""

from __future__ import annotations

API = "https://api.deadlock-api.com/v1/assets"
LANGS = {"en": "english", "ja": "japanese", "ru": "russian"}   # код у нас → язык в справочнике
SLOTS = ("signature1", "signature2", "signature3", "signature4")   # 4 — ульта


def _by_id(entities: list) -> dict:
    return {e.get("id"): e for e in entities or []}


def _names(eid, by_lang: dict) -> dict | None:
    """Название на всех языках или None, если где-то не переведено (там стоит class_name)."""
    out = {}
    for lang, entities in by_lang.items():
        e = entities.get(eid) or {}
        name = str(e.get("name") or "").strip()
        if not name or name == e.get("class_name"):
            return None
        out[lang] = name
    return out


def build_glossary(heroes: dict, items: dict) -> dict:
    """Записи словаря из ответов справочника по языкам: heroes/items = {"en": [...], "ja": [...], "ru": [...]}.

    items — предметы магазина (type=upgrade, shopable), abilities — четыре способности каждого героя,
    которого можно выбрать (player_selectable, не disabled), с героем и номером. Непереведённое
    пропускается. Одно английское имя — одна запись (первой идёт та, что из магазина)."""
    items_by = {lang: _by_id(items.get(lang)) for lang in LANGS}
    by_class = {e.get("class_name"): e for e in items.get("en") or []}
    out: dict = {"items": {}, "abilities": {}}
    taken: set = set()

    shop = sorted((e for e in items.get("en") or [] if e.get("type") == "upgrade" and e.get("shopable")),
                  key=lambda e: str(e.get("name")))
    for e in shop:
        names = _names(e.get("id"), items_by)
        if names and names["en"] not in taken:
            taken.add(names["en"])
            out["items"][names["en"]] = {"ru": [names["ru"]], "ja": [names["ja"]]}

    playable = sorted((h for h in heroes.get("en") or [] if h.get("player_selectable") and not h.get("disabled")),
                      key=lambda h: str(h.get("name")))
    for hero in playable:
        kit = hero.get("items") or {}
        for slot, key in enumerate(SLOTS, start=1):
            e = by_class.get(kit.get(key))
            names = _names(e.get("id"), items_by) if e else None
            if names and names["en"] not in taken:
                taken.add(names["en"])
                out["abilities"][names["en"]] = {"ru": [names["ru"]], "ja": [names["ja"]],
                                                 "hero": hero.get("name"), "slot": slot, "voice": False}
    return out


HEADER = """\
# Deadlock: предметы магазина и способности героев — из данных самой игры.
# Собрано update_deadlock_glossary.py из справочника deadlock-api (MIT), клиент игры {version}.
# Файл пересобирается целиком — руками не правь. Свои названия и то, как реально говорят
# («拡マガ», «ульта»), пиши в glossaries/deadlock.yaml: он идёт первым, а повторы отсюда отбрасываются.
# ru — как в русском клиенте (так будет в субтитрах), ja — как в японском (так скажет клон).
# У способностей hero — чья, slot — номер (4 = ульта), voice: false — только в субтитры: свою речь клону
# переводят с предметами, что прозвучали в реплике, а названия способностей часто обычные слова
# («Пинок», «Полёт», «Комбо») — им в голосе не место. Весь список в подсказке голоса ломал
# ловушки-вопросы (замер 05.11: «Ты готов? Начинаем.» стал ответом 3 из 8).

"""


def render_yaml(glossary: dict, client_version=None) -> str:
    """Текст файла: шапка + записи по одной строке на язык, как в ручном словаре."""
    import yaml
    body = yaml.safe_dump(glossary, allow_unicode=True, sort_keys=False, default_flow_style=None, width=200)
    return HEADER.format(version=client_version if client_version is not None else "неизвестен") + body
