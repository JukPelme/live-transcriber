"""Тест: личный config-my-*.yaml ложится поверх пресета, а не заменяет его.

Зачем. Личный файл был копией пресета, и программа читала только его — всё, что пресет получал
потом, до человека не доходило. 21.10 так у Димы оказался выключен словарь Deadlock (ключа
translation.game в его копии нет, а в коде по умолчанию пусто) и плашка могла остаться зелёной.

Запуск: python test_config_overlay.py   (нужен только pyyaml)
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from live_transcriber.config import load_config, overlay_config  # noqa: E402


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


def main() -> int:
    bad = 0
    tmp = Path(tempfile.mkdtemp(prefix="cfg_overlay_"))
    try:
        shutil.copy(ROOT / "config-discord.yaml", tmp / "config-discord.yaml")
        preset = load_config(tmp / "config-discord.yaml")

        # Личный файл как у Димы: старая копия без новых ключей, пара своих правок и одна устаревшая
        (tmp / "config-my-discord.yaml").write_text(
            "vad:\n"
            f"  threshold: {preset.vad.threshold}\n"            # как в пресете — не своя настройка
            "transcription:\n"
            "  initial_prompt: \"わらび、デッドロック。\"\n"      # устарело: в пресете уже пусто
            "translation:\n"
            "  glossary:\n"
            "    \"わらび\": \"Вараби\"\n"                       # словарь заменяется целиком
            "discord:\n"
            "  local_mic_gain: 2.0\n"
            "  tts_streaming: true\n",
            encoding="utf-8")
        cfg = load_config(tmp / "config-my-discord.yaml")

        bad += ok(cfg.translation.game == "deadlock", f"новый ключ пресета дошёл: translation.game={cfg.translation.game!r}")
        bad += ok(cfg.overlay.badge_text == preset.overlay.badge_text and cfg.overlay.badge_color == preset.overlay.badge_color,
                  f"секция, которой нет в личном файле, — из пресета: плашка {cfg.overlay.badge_text!r} {cfg.overlay.badge_color}")
        bad += ok(cfg.discord.local_mic_gain == 2.0 and cfg.discord.tts_streaming is True,
                  "свои значения выигрывают у пресета")
        bad += ok(cfg.discord.to_ja_model == preset.discord.to_ja_model and cfg.discord.speak == preset.discord.speak,
                  "соседние ключи той же секции — из пресета")
        bad += ok(cfg.translation.glossary == {"わらび": "Вараби"}, f"glossary из личного файла целиком: {cfg.translation.glossary}")
        want = ["transcription.initial_prompt", "translation.glossary", "discord.local_mic_gain", "discord.tts_streaming"]
        bad += ok(cfg.source_preset == "config-discord.yaml" and cfg.overrides == want,
                  f"своё перечислено (без совпадающих с пресетом): {cfg.overrides}")

        # Пресет напрямую — без наложения
        bad += ok(preset.source_preset == "" and preset.overrides == [], "пресет напрямую: без наложения")

        # Личный файл без пресета под ним — работает сам по себе, как раньше
        (tmp / "config-my-other.yaml").write_text("discord:\n  local_mic_gain: 4.0\n", encoding="utf-8")
        alone = load_config(tmp / "config-my-other.yaml")
        bad += ok(alone.source_preset == "" and alone.discord.local_mic_gain == 4.0 and alone.translation.game == "",
                  "личный без пресета: читается сам, как раньше")

        # Целиком новая секция и не-словарь
        out, changed = overlay_config({"a": {"x": 1}, "b": 2}, {"a": {"y": 3}, "c": {"z": 1}, "b": 2})
        bad += ok(out == {"a": {"x": 1, "y": 3}, "b": 2, "c": {"z": 1}} and changed == ["a.y", "c"],
                  f"наложение: {out}, своё {changed}")

        # Опечатка в личном файле: настройка молча не применялась, а в логе выглядела «своей»
        (tmp / "config-my-discord.yaml").write_text(
            "discord:\n  my_silense_s: 1.2\n  local_mic_gain: 2.0\nvadd:\n  threshold: 0.4\n", encoding="utf-8")
        typo = load_config(tmp / "config-my-discord.yaml")
        from live_transcriber.config import unknown_line
        line = unknown_line(typo)
        bad += ok(typo.unknown == ["discord.my_silense_s", "vadd"] and preset.unknown == []
                  and "discord.my_silense_s" in line and "vadd" in line and unknown_line(preset) == "",
                  f"неизвестные ключи названы: {typo.unknown}; «{line}»")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # Строка для лога
    import types
    stub = types.ModuleType("torch")
    stub.hub = types.SimpleNamespace(load=lambda *a, **k: (None, None))
    stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules.setdefault("torch", stub)
    import importlib.machinery
    for name in ("faster_whisper", "tkinter", "tkinter.font"):
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None)
        sys.modules.setdefault(name, m)
    sys.modules["faster_whisper"].WhisperModel = object
    tk = sys.modules["tkinter"]
    tk.Tk = tk.Toplevel = tk.Label = tk.StringVar = object
    tk.font = sys.modules["tkinter.font"]
    from live_transcriber.discord_bot import overrides_line
    c = types.SimpleNamespace(source_preset="config-discord.yaml", overrides=["discord.local_mic_gain"])
    line = overrides_line(c)
    bad += ok(line == "Личный конфиг поверх config-discord.yaml, твои настройки (1): discord.local_mic_gain",
              f"лог: «{line}»")
    many = overrides_line(types.SimpleNamespace(source_preset="p.yaml", overrides=[f"s.k{i}" for i in range(15)]))
    bad += ok(many.endswith("и ещё 3"), f"длинный список обрезан: «…{many[-30:]}»")

    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
