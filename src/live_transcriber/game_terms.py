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
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

GLOSSARY_DIR = "glossaries"
GAME_DATA_DIR = "game_data"
PROJECT_DIR = Path(__file__).resolve().parents[2]
# Сколько знаков японского названия подряд должно быть во фразе (subtitle_terms). Замер 07.11: искажённые
# варианты названий (соседняя гласная, ウ↔ー, пропал ッ или слог) по трём знакам попадают в добавку в 99%
# случаев, по четырём — в 89%. Но по трём в добавку лезут и случайные соседи, и qwen3.5-9b их ставит: на 21
# фразе × 3 обычное слово стало названием 9 раз из 45 против 6 по четырём (весь список — 4), а названий
# нашлось 45 и 42 из 51 (весь список — 36)
JA_GRAM = 4
HIRAGANA = re.compile(r"[ぁ-ゖゝゞ]+")


@dataclass
class GameTerms:
    name: str
    # (английское имя, варианты по-русски, варианты по-японски); первые варианты — основные
    entries: list = field(default_factory=list)
    from_game_data: int = 0         # сколько записей из glossaries/game_data/
    # Английские имена записей с voice: false — только в субтитры (у Deadlock способности: их названия часто
    # обычные слова — «Пинок», «Полёт»). Голосу записи из данных игры даёт voice_terms — по реплике
    subtitles_only: set = field(default_factory=set)

    def ja_ru(self, game_data: bool = True) -> str:
        """Для перевода японской речи: как название звучит по-японски → как писать по-русски.
        game_data=False — только ручной словарь: окну стрима названия из данных игры даёт subtitle_terms по фразе."""
        return "; ".join(f"{'/'.join(ja)} = {ru[0]}" for _, ru, ja in (self.entries if game_data else self._hand()))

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

    def subtitle_terms(self, text: str) -> str:
        """Названия из данных игры, похожие на слова японской фразы: «テスラバレット = Тесла-пули».

        Окну стрима весь список (12.7 тыс. знаков) шёл в каждый запрос, а у qwen3.5-9b на OpenRouter повтор
        подсказки не кэшируется (07.11). Похожее — во фразе есть JA_GRAM знаков названия подряд, так узнаётся и
        искажённое распознаванием («スピリットライブスケール» = スピリットライフスティール). Название короче —
        только целиком: «クロス» не «クロー». Способности (voice: false) здесь есть — это субтитры."""
        t = _ja_norm(text)
        if not t or not self.from_game_data:
            return ""
        return "; ".join(f"{'/'.join(ja)} = {ru[0]}" for _, ru, ja in self.entries[len(self._hand()):]
                         if any(g in t for j in ja for g in _ja_grams(j)))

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


def _ja_norm(text: str) -> str:
    """Японское без пробелов и точек между словами, знаки обычной ширины (NFKC): «ツー・ワーズ» = «ツーワーズ»."""
    return re.sub(r"[\s・]", "", unicodedata.normalize("NFKC", text or ""))


@lru_cache(maxsize=4096)
def _ja_grams(name: str) -> tuple:
    """Куски названия по JA_GRAM знаков подряд: «スロウヘックス» → スロウヘ, ロウヘッ, ウヘック, ヘックス; короткое —
    целиком. Куски из одной хираганы не в счёт — это обычная речь: «おばあちゃんの長い脚» цеплялось к «リンちゃんの»
    и к «おばあちゃんのシールド», и модель писала «щит Длинноногой бабуси». Название из одной хираганы — целиком."""
    n = _ja_norm(name)
    if len(n) <= JA_GRAM:
        return (n,) if n else ()            # пустое «название» совпало бы с любой фразой
    grams = tuple(g for g in (n[i:i + JA_GRAM] for i in range(len(n) - JA_GRAM + 1)) if not HIRAGANA.fullmatch(g))
    return grams or (n,)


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
