"""Обновить предметы и способности Deadlock в словаре переводчика из данных самой игры.

Запуск после патча игры (нужен интернет, справочник deadlock-api, около 30 МБ за раз):
    python update_deadlock_glossary.py

Пишет glossaries/game_data/deadlock.yaml. Руками его не правят: свои названия и то, как реально
говорят, — в glossaries/deadlock.yaml, он идёт первым. Переводчик подхватит файл при следующем Старте.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from live_transcriber.deadlock_assets import API, LANGS, build_glossary, render_yaml  # noqa: E402

OUT = ROOT / "glossaries" / "game_data" / "deadlock.yaml"


def fetch(path: str):
    req = urllib.request.Request(f"{API}{path}", headers={"User-Agent": "live-transcriber glossary"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    try:
        heroes = {code: fetch(f"/heroes?language={lang}") for code, lang in LANGS.items()}
        items = {code: fetch(f"/items?language={lang}") for code, lang in LANGS.items()}
        versions = fetch("/client-versions")
    except Exception as e:  # noqa: BLE001
        print(f"Справочник deadlock-api не ответил ({type(e).__name__}: {e}). Файл не тронут.")
        return 1
    glossary = build_glossary(heroes, items)
    if not glossary["items"] or not glossary["abilities"]:
        print("Справочник ответил без предметов или способностей — файл не тронут.")
        return 1
    version = max(versions) if versions else None
    write_atomic(OUT, render_yaml(glossary, client_version=version))
    print(f"Готово: {OUT.relative_to(ROOT)} — предметов {len(glossary['items'])}, "
          f"способностей {len(glossary['abilities'])}, клиент игры {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
