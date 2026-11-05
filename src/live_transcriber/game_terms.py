"""Словарь игры (герои, объекты карты) — подсказка переводчику в обе стороны.

Файлы лежат в glossaries/<игра>.yaml, формат описан в glossaries/deadlock.yaml. В распознавание
(initial_prompt whisper) словарь не идёт: подсказку whisper вставляет в текст вместо
неразборчивого звука. Переводчику он подсказывает, как узнать искажённое название
(«ラフトキング» = ラットキング) и как его сказать на другом языке.

После ручного словаря читается glossaries/game_data/<игра>.yaml — названия из данных самой игры
(у Deadlock предметы и способности, update_deadlock_glossary.py). Ручное идёт первым: занятые им
написания из данных игры отбрасываются, запись без русского или японского — целиком.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

GLOSSARY_DIR = "glossaries"
GAME_DATA_DIR = "game_data"
PROJECT_DIR = Path(__file__).resolve().parents[2]


@dataclass
class GameTerms:
    name: str
    # (английское имя, варианты по-русски, варианты по-японски); первые варианты — основные
    entries: list = field(default_factory=list)
    from_game_data: int = 0         # сколько записей из glossaries/game_data/
    # Английские имена записей с voice: false — только в субтитры (у Deadlock способности: их названия часто
    # обычные слова — «Пинок», «Полёт»). Голосу записи из данных игры даёт voice_terms — по реплике
    subtitles_only: set = field(default_factory=set)

    def ja_ru(self) -> str:
        """Для перевода японской речи: как название звучит по-японски → как писать по-русски."""
        return "; ".join(f"{'/'.join(ja)} = {ru[0]}" for _, ru, ja in self.entries)

    def _hand(self) -> list:
        return self.entries[:len(self.entries) - self.from_game_data]

    def ru_ja(self) -> str:
        """Для перевода своей речи: как это говорят по-русски → что сказать по-японски. Только ручной
        словарь: названия из данных игры голосу даёт voice_terms — те, что прозвучали в реплике."""
        return "; ".join(f"{'/'.join(ru)} = {ja[0]}" for en, ru, ja in self._hand() if en not in self.subtitles_only)

    def voice_terms(self, text: str) -> str:
        """Названия из данных игры, которые есть в русской реплике: «Тесла-пули = テスラバレット».

        Весь список (173 предмета) в подсказке голоса разбавлял правила: «Ты готов? Начинаем.» становился
        ответом (замер 05.11). Обычная фраза здесь ничего не добавляет — подсказка та же, что без словаря."""
        words = _words(text)
        if not words or not self.from_game_data:
            return ""
        return "; ".join(f"{'/'.join(ru)} = {ja[0]}" for en, ru, ja in self.entries[len(self._hand()):]
                         if en not in self.subtitles_only and any(_mentioned(r, words) for r in ru))

    def describe(self) -> str:
        """Для лога: «deadlock, 406 названий, из них 347 из данных игры (176 только в субтитры)»."""
        out = f"{self.name}, {len(self.entries)} названий"
        if self.from_game_data:
            out += f", из них {self.from_game_data} из данных игры"
        if self.subtitles_only:
            out += f" ({len(self.subtitles_only)} только в субтитры)"
        return out


def _words(text: str) -> list[str]:
    return re.findall(r"[a-zа-я0-9]+", (text or "").lower().replace("ё", "е"))


def _stem(word: str) -> str:
    """Начало слова без окончания: «ботинки» → «ботин», «пули» → «пул». Падеж и число его не меняют."""
    return word[:max(3, min(5, len(word) - 2))]


def _mentioned(name: str, words: list[str]) -> bool:
    """Название прозвучало: каждое его слово от 4 букв (короткие — предлоги, «эха») есть в реплике по
    началу слова. «Беговые ботинки» ловит «беговых ботинок», «Глушитель» — «с глушителем»."""
    parts = [w for w in _words(name) if len(w) >= 4] or _words(name)
    return bool(parts) and all(any(w.startswith(_stem(p)) for w in words) for p in parts)


def _dirs(base_dir) -> list[Path]:
    out = [Path.cwd() / GLOSSARY_DIR, PROJECT_DIR / GLOSSARY_DIR]
    if base_dir:
        out.insert(0, Path(base_dir) / GLOSSARY_DIR)
    return out


def list_games(base_dir=None) -> list[str]:
    """Какие словари есть: имена файлов без .yaml."""
    names = set()
    for d in _dirs(base_dir):
        if d.is_dir():
            names.update(p.stem for p in d.glob("*.yaml"))
    return sorted(names)


def find_glossary(game: str, base_dir=None) -> Optional[Path]:
    """Путь к словарю по имени игры («deadlock») или по пути к файлу."""
    if not game:
        return None
    p = Path(game)
    if p.suffix in (".yaml", ".yml") and p.is_file():
        return p
    for d in _dirs(base_dir):
        cand = d / f"{game}.yaml"
        if cand.is_file():
            return cand
    return None


def _as_list(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        v = [v]
    return [str(x).strip() for x in v if str(x).strip()]


def _read_entries(path: Path):
    """(английское имя, ru, ja, в голос ли) из файла словаря. Разделы любые: у Deadlock — heroes и terms,
    у BOMBANANA — roles и terms, в данных игры — items и abilities. voice: false — только в субтитры."""
    import yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for items in data.values():
        if not isinstance(items, dict):
            continue
        for en, item in items.items():
            item = item or {}
            yield str(en), _as_list(item.get("ru")), _as_list(item.get("ja")), item.get("voice", True) is not False


def load_game_terms(game: str, base_dir=None, game_data: bool = True) -> Optional[GameTerms]:
    """Словарь игры или None, если игра не задана. Нет файла / битый файл — ValueError с причиной.
    game_data=False — без glossaries/game_data/ (только ручной словарь)."""
    if not game:
        return None
    path = find_glossary(game, base_dir)
    if path is None:
        raise ValueError(f"словарь «{game}» не найден в {GLOSSARY_DIR}/ (есть: {', '.join(list_games(base_dir)) or 'ничего'})")
    terms = GameTerms(name=path.stem)
    for en, ru, ja, voice in _read_entries(path):
        if not ru or not ja:
            raise ValueError(f"{path.name}: у «{en}» нужны и ru, и ja")
        terms.entries.append((en, ru, ja))
        if not voice:
            terms.subtitles_only.add(en)
    extra = path.parent / GAME_DATA_DIR / path.name
    if game_data and extra.is_file():
        seen_ja = {j for _, _, ja in terms.entries for j in ja}
        seen_ru = {r.lower() for _, ru, _ in terms.entries for r in ru}
        for en, ru, ja, voice in _read_entries(extra):
            ru = [r for r in ru if r.lower() not in seen_ru]
            ja = [j for j in ja if j not in seen_ja]
            if not ru or not ja:
                continue
            seen_ru.update(r.lower() for r in ru)
            seen_ja.update(ja)
            terms.entries.append((en, ru, ja))
            terms.from_game_data += 1
            if not voice:
                terms.subtitles_only.add(en)
    return terms


def parse_names(raw: str) -> tuple[dict, list[str]]:
    """Поле «Имена и термины» из окна: «わらび=Вараби, クロッくん96=Куро-сан, ボス».
    Возвращает словарь пар (японское → русское) и список всех японских имён."""
    glossary, names = {}, []
    for part in (raw or "").replace("、", ",").split(","):
        part = part.strip()
        if not part:
            continue
        k, _, v = part.partition("=")
        k, v = k.strip(), v.strip()
        if k:
            names.append(k)
            if v:
                glossary[k] = v
    return glossary, names


def ru_ja_names(glossary: dict, names: list[str]) -> str:
    """Имена собеседников для перевода своей речи: «Вараби = わらび»; без пары — просто имя.
    Одно русское имя — одна запись: わらび и ワラビ оба «Вараби», клон скажет первое."""
    out, seen = [], set()
    for k, v in (glossary or {}).items():
        if v and v.lower() not in seen:
            seen.add(v.lower())
            out.append(f"{v} = {k}")
    out += [n for n in names if n not in (glossary or {})]
    return "; ".join(out)
