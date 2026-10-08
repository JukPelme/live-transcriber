"""Тест подбора аудиоустройств Voicemeeter по имени из конфига.

Зачем. У VB-Audio одна и та же шина зовётся по-разному в разных версиях драйвера:
«Voicemeeter Aux Output» в старых, «Voicemeeter Out B2» в свежих. 08.10 из-за этого
локальный режим не стартовал вовсе: конфиг просил одно, в системе было другое.

Запуск: python test_devices.py   (аудиоустройства не трогаем, список подставной)
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "lt_audio", Path(__file__).parent / "src" / "live_transcriber" / "local_audio.py")
LA = importlib.util.module_from_spec(spec)
sys.modules["lt_audio"] = LA
spec.loader.exec_module(LA)


def dev(name: str, ins: int = 2, outs: int = 0):
    return {"index": 0, "name": name, "in": ins, "out": outs, "loopback": False}


# Как видит устройства свежий драйвер (список клиента, 08.10)
NEW = [
    dev("Voicemeeter Out A1"), dev("Voicemeeter Out A2"), dev("Voicemeeter Out A3"),
    dev("Voicemeeter Out B1"), dev("Voicemeeter Out B2"), dev("Voicemeeter Out B3"),
    dev("Микрофон (HyperX Cloud III)"), dev("Стерео микшер (2- Realtek(R) Audio)"),
]
# Как называл старый драйвер
OLD = [
    dev("Voicemeeter Output (VB-Audio Voicemeeter VAIO)"),
    dev("Voicemeeter Aux Output (VB-Audio Voicemeeter AUX VAIO)"),
    dev("Микрофон (HyperX Cloud III)"),
]
OUTS = [dev("Voicemeeter In 1 (VB-Audio Voicemeeter VAIO)", 0, 2),
        dev("Наушники (HyperX Cloud III)", 0, 2)]


def main() -> int:
    bad = 0
    cases = [
        ("конфиг со старым именем → свежий драйвер", NEW, "Voicemeeter Aux Output", "in", "Voicemeeter Out B2"),
        ("конфиг с новым именем → старый драйвер", OLD, "Voicemeeter Out B2", "in", "Voicemeeter Aux Output"),
        ("имя совпадает точно", NEW, "Voicemeeter Out B2", "in", "Voicemeeter Out B2"),
        ("микрофон по подстроке", NEW, "HyperX", "in", "Микрофон (HyperX Cloud III)"),
        ("вывод озвучки: старое имя → новое", OUTS, "Voicemeeter Input", "out", "Voicemeeter In 1"),
    ]
    for title, devs, ask, want, expect in cases:
        got = LA._find(devs, ask, want)
        name = got["name"] if got else "НЕ НАЙДЕНО"
        ok = got is not None and expect.lower() in name.lower()
        print(f"{'OK  ' if ok else 'FAIL'} {title}: «{ask}» → {name}")
        bad += not ok

    # Точное имя должно выигрывать у синонима, если в системе есть оба
    both = NEW + [dev("Voicemeeter Aux Output (старый драйвер)")]
    got = LA._find(both, "Voicemeeter Aux Output", "in")
    ok = got is not None and "старый драйвер" in got["name"]
    print(f"{'OK  ' if ok else 'FAIL'} приоритет точного совпадения: → {got['name'] if got else '—'}")
    bad += not ok

    # Несуществующее устройство не должно подбираться наугад
    got = LA._find(NEW, "Какая-то звуковая карта", "in")
    ok = got is None
    print(f"{'OK  ' if ok else 'FAIL'} чужое имя не подбирается: {got['name'] if got else 'None'}")
    bad += not ok

    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
