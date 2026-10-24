"""Словарь игры (герои, объекты карты) — подсказка переводчику в обе стороны.

Файлы лежат в glossaries/<игра>.yaml, формат описан в glossaries/deadlock.yaml. В распознавание
(initial_prompt whisper) словарь не идёт: подсказку whisper вставляет в текст вместо
неразборчивого звука. Переводчику он подсказывает, как узнать искажённое название
(«ラフトキング» = ラットキング) и как его сказать на другом языке.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

GLOSSARY_DIR = "glossaries"
PROJECT_DIR = Path(__file__).resolve().parents[2]


@dataclass
class GameTerms:
    name: str
    # (английское имя, варианты по-русски, варианты по-японски); первые варианты — основные
    entries: list = field(default_factory=list)

    def ja_ru(self) -> str:
        """Для перевода японской речи: как название звучит по-японски → как писать по-русски."""
        return "; ".join(f"{'/'.join(ja)} = {ru[0]}" for _, ru, ja in self.entries)

    def ru_ja(self) -> str:
        """Для перевода своей речи: как это говорят по-русски → что сказать по-японски."""
        return "; ".join(f"{'/'.join(ru)} = {ja[0]}" for _, ru, ja in self.entries)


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


def load_game_terms(game: str, base_dir=None) -> Optional[GameTerms]:
    """Словарь игры или None, если игра не задана. Нет файла / битый файл — ValueError с причиной."""
    if not game:
        return None
    path = find_glossary(game, base_dir)
    if path is None:
        raise ValueError(f"словарь «{game}» не найден в {GLOSSARY_DIR}/ (есть: {', '.join(list_games(base_dir)) or 'ничего'})")
    import yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    terms = GameTerms(name=path.stem)
    # Разделы любые: у Deadlock — heroes и terms, у BOMBANANA — roles и terms
    for section, items in data.items():
        if not isinstance(items, dict):
            continue
        for en, item in items.items():
            item = item or {}
            ru, ja = _as_list(item.get("ru")), _as_list(item.get("ja"))
            if not ru or not ja:
                raise ValueError(f"{path.name}: у «{en}» нужны и ru, и ja")
            terms.entries.append((str(en), ru, ja))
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
