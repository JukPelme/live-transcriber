"""Тест сборщика предметов и способностей Deadlock из данных игры (deadlock_assets.py).

Зачем. В ручном словаре 44 героя и 15 объектов карты, а предметов и способностей нет: японцы говорят
«拡マガ», «テスラバレット», и перевод выдумывает название. Названия берём из самой игры (справочник
deadlock-api): в субтитрах — как в русском клиенте Димы, клону — как в японском. Здесь проверяется
отбор: только предметы магазина и способности играбельных героев, без непереведённых, по порядку.

Запуск: python test_deadlock_assets.py   (без сети: ответы справочника — маленькие образцы ниже)
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from live_transcriber.deadlock_assets import build_glossary, render_yaml  # noqa: E402

HERO_KITS = {
    1: ("Haze", "Пелена", "ヘイズ", ["ability_sleep_dagger", "ability_smoke_bomb", "ability_fixation",
                                      "ability_bullet_flurry"], True, False),
    2: ("Abrams", "Абрамс", "エイブラムス", ["ability_siphon_life", "ability_shoulder_charge",
                                               "ability_infernal_resilience", "ability_seismic_impact"], True, False),
    3: ("Test Hero", "Тест", "テスト", ["ability_test_one"], True, True),          # disabled — не в игре
    4: ("Target Dummy", "Манекен", "ダミー", ["ability_dummy"], False, False),    # не выбирается игроком
}

# class_name: (тип, в магазине, en, ru, ja)
THINGS = {
    "upgrade_clip_size": ("upgrade", True, "Extended Magazine", "Увеличенный магазин", "基礎拡張マガジン"),
    "upgrade_chain_lightning": ("upgrade", True, "Tesla Bullets", "Тесла-пули", "テスラバレット"),
    "upgrade_old": ("upgrade", False, "Old Relic", "Старая реликвия", "古い遺物"),             # не продаётся
    "upgrade_new": ("upgrade", True, "Fresh Item", "Свежий предмет", "upgrade_new"),          # ja не переведён
    "upgrade_siphon": ("upgrade", True, "Siphon Life", "Вампиризм", "吸血"),                  # то же en, что у способности
    "ability_sleep_dagger": ("ability", False, "Sleep Dagger", "Сонный кинжал", "スリープダガー"),
    "ability_smoke_bomb": ("ability", False, "Smoke Bomb", "Дымовая завеса", "スモークボム"),
    "ability_fixation": ("ability", False, "Fixation", "Одержимость", "フィクセーション"),
    "ability_bullet_flurry": ("ability", False, "Bullet Dance", "Танец пуль", "バレットダンス"),
    "ability_siphon_life": ("ability", False, "Siphon Life", "Переливание жизни", "サイフォンライフ"),
    "ability_shoulder_charge": ("ability", False, "Shoulder Charge", "Плечом вперёд", "ショルダーチャージ"),
    "ability_infernal_resilience": ("ability", False, "Infernal Resilience", "Адская стойкость", "インファーナルレジリエンス"),
    "ability_seismic_impact": ("ability", False, "Seismic Impact", "Сейсмический удар", "サイズミックインパクト"),
    "ability_test_one": ("ability", False, "Test Ability", "Тестовая", "テスト能力"),
    "ability_dummy": ("ability", False, "Dummy Ability", "Манекенная", "ダミー能力"),
    "ability_golden_idol": ("ability", False, "Soul Urn", "Урна душ", "魂の壺"),               # не способность героя
}
LANG = {"en": 0, "ru": 1, "ja": 2}


def heroes() -> dict:
    out = {}
    for lang, k in LANG.items():
        out[lang] = [{"id": hid, "name": kit[k], "class_name": f"hero_{hid}", "player_selectable": kit[4],
                      "disabled": kit[5],
                      "items": {**{f"signature{i + 1}": c for i, c in enumerate(kit[3])},
                                "weapon_primary": f"citadel_weapon_{hid}"}}
                     for hid, kit in HERO_KITS.items()]
    return out


def items() -> dict:
    out = {}
    for lang, k in LANG.items():
        out[lang] = [{"id": n, "class_name": c, "type": t, "shopable": shop, "name": names[k]}
                     for n, (c, (t, shop, *names)) in enumerate(THINGS.items())]
    return out


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


def check_select() -> int:
    bad = 0
    g = build_glossary(heroes(), items())
    it, ab = g.get("items", {}), g.get("abilities", {})
    bad += ok(list(it) == ["Extended Magazine", "Siphon Life", "Tesla Bullets"],
              f"предметы: только из магазина и переведённые, по алфавиту ({list(it)})")
    bad += ok(it.get("Extended Magazine") == {"ru": ["Увеличенный магазин"], "ja": ["基礎拡張マガジン"]},
              f"предмет: русское и японское название из клиента ({it.get('Extended Magazine')})")
    want = {"Shoulder Charge", "Infernal Resilience", "Seismic Impact", "Sleep Dagger", "Smoke Bomb", "Fixation",
            "Bullet Dance"}
    bad += ok(set(ab) == want,
              f"способности: по 4 у играбельных героев, без отключённого, манекена и урны ({sorted(ab)})")
    bad += ok(ab.get("Bullet Dance") == {"ru": ["Танец пуль"], "ja": ["バレットダンス"], "hero": "Haze", "slot": 4,
                                         "voice": False},
              f"способность: названия, чья, номер (4 — ульта), только в субтитры ({ab.get('Bullet Dance')})")
    bad += ok(all("voice" not in v for v in it.values()), "предметы — и в субтитры, и в голос")
    bad += ok("Siphon Life" not in ab and it.get("Siphon Life", {}).get("ru") == ["Вампиризм"],
              "одно английское имя у предмета и способности — запись одна, первым предмет")
    return bad


def check_order() -> int:
    """Способности по героям (по алфавиту), внутри героя — по номеру: так файл читается и не скачет между сборками."""
    ab = list(build_glossary(heroes(), items())["abilities"])
    want = ["Shoulder Charge", "Infernal Resilience", "Seismic Impact", "Sleep Dagger", "Smoke Bomb", "Fixation",
            "Bullet Dance"]
    return ok(ab == want, f"порядок: Abrams 2–4 (1-я занята предметом), Haze 1–4 ({ab})")


def check_render() -> int:
    bad = 0
    g = build_glossary(heroes(), items())
    text = render_yaml(g, client_version=6842)
    bad += ok(yaml.safe_load(text) == g, "файл читается обратно в то же самое")
    bad += ok("update_deadlock_glossary.py" in text and "6842" in text and "руками не правь" in text
              and "voice: false" in text,
              "в шапке: чем пересобрать, версия клиента, что руками не править и почему способности без голоса")
    bad += ok(render_yaml(g, client_version=6842) == text, "сборка повторяемая: тот же вход — тот же файл")
    bad += ok("ru: [Увеличенный магазин]" in text, "запись в одну строку на язык, как в ручном словаре")
    return bad


def main() -> int:
    bad = check_select() + check_order() + check_render()
    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
