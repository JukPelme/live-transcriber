"""Тест настроек окон: окна больше не перекрывают пресет молча, самопроверка берёт настройки окна.

Зачем. Окно Discord по умолчанию ставило gemini-3.8-flash (думает перед ответом, 08.10 ответ шёл
больше 10 с), а пресет и самопроверка — flash-lite: в разговоре работало одно, проверялось другое.
Окно стрима с пустым полем модели брало «первую модель сервера» — на OpenRouter это любая из сотен.

Запуск: python test_windows.py   (tkinter не нужен: проверяются функции без окна)
"""

from __future__ import annotations

import importlib.machinery
import json
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).parent


def stub(name: str, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


stub("torch", hub=types.SimpleNamespace(load=lambda *a, **k: (None, None)),
     cuda=types.SimpleNamespace(is_available=lambda: False))
stub("faster_whisper", WhisperModel=object)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import selftest_discord as st  # noqa: E402
from live_transcriber import app, app_discord  # noqa: E402
from live_transcriber.config import load_config  # noqa: E402
from live_transcriber.session_stats import SessionStats  # noqa: E402


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


def check_stream_llm() -> int:
    bad = 0
    cfg = load_config(ROOT / "config-stream.yaml")          # пресет стрима: LM Studio, модель пустая
    lm = cfg.translation.llm_base_url
    bad += ok(app.resolve_llm("", "", cfg) == (lm, ""), "пусто на пресете LM Studio — загруженная там модель, как раньше")
    bad += ok(app.resolve_llm(app.OPENROUTER, "", cfg) == (app.OPENROUTER, app.OPENROUTER_MODEL),
              f"OpenRouter с пустой моделью — {app.OPENROUTER_MODEL}, а не первая из сотен")
    bad += ok(app.resolve_llm(app.OPENROUTER, "qwen/qwen3.5-9b", cfg) == (app.OPENROUTER, "qwen/qwen3.5-9b"),
              "явная модель из окна остаётся")
    cfg.translation.llm_base_url, cfg.translation.llm_model = app.OPENROUTER + "/", "google/x-lite"
    bad += ok(app.resolve_llm(app.OPENROUTER, " ", cfg) == (app.OPENROUTER, "google/x-lite"),
              "пресет на OpenRouter: пустая модель = модель пресета (и косая черта в адресе не мешает)")
    return bad


def check_discord_settings() -> int:
    bad = 0
    cfg = load_config(ROOT / "config-discord.yaml")
    preset = cfg.discord.to_ja_model
    notes = app_discord.apply_window_settings(cfg, {"llm_model": "", "game": "(нет)", "names": "わらび=Вараби",
                                                     "tts_streaming": True, "peer_diarization": True,
                                                     "my_silence": 0.9, "turn": False})
    bad += ok(cfg.discord.to_ja_model == preset and cfg.translation.llm_model == preset,
              f"пустое поле модели — как в пресете ({preset})")
    bad += ok(cfg.translation.game == "" and cfg.translation.terms == "わらび=Вараби", "игра «(нет)» и свои имена")
    bad += ok(cfg.discord.tts_streaming and cfg.discord.peer_diarization and cfg.discord.my_silence_s == 0.9
              and cfg.vad.turn_detection is False,
              "галочки окна: клон потоком, различение голосов, пауза, Smart Turn")
    bad += ok("клон потоком" in notes and "различение голосов вкл" in notes and not any("перевод" in n for n in notes),
              f"что поменялось — списком: {notes}")
    cfg = load_config(ROOT / "config-discord.yaml")
    app_discord.apply_window_settings(cfg, {"llm_model": "google/gemini-3.8-flash"})
    bad += ok(cfg.discord.to_ja_model == "google/gemini-3.8-flash" == cfg.translation.llm_model,
              "явная модель из окна — в обе стороны")
    cfg2 = load_config(ROOT / "config-discord.yaml")
    bad += ok(app_discord.apply_window_settings(cfg2, {}) == [] and cfg2.discord.to_ja_model == preset,
              "без настроек окна конфиг не трогается")
    bad += ok(app_discord.LLM_MODELS[0] == preset and "google/gemini-3.8-flash" in app_discord.SLOW_MODELS,
              "первой в списке — модель пресета, медленная помечена")
    return bad


def check_selftest_pick() -> int:
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "config-discord.yaml").write_text("discord: {}\n", encoding="utf-8")
        bad += ok(st.pick_config(root, "", {}) == root / "config-discord.yaml", "без окна и личного — пресет")
        (root / "config-my-discord.yaml").write_text("discord: {}\n", encoding="utf-8")
        bad += ok(st.pick_config(root, "", {}) == root / "config-my-discord.yaml", "есть личный — личный")
        (root / "config-x.yaml").write_text("discord: {}\n", encoding="utf-8")
        bad += ok(st.pick_config(root, "", {"config": "config-x.yaml"}) == root / "config-x.yaml",
                  "в окне выбран другой конфиг — он")
        bad += ok(st.pick_config(root, "a.yaml", {"config": "config-x.yaml"}) == Path("a.yaml"), "явный -c важнее")
        bad += ok(st.load_window_settings(root) == {}, "окна не было — настроек нет")
        (root / app_discord.SETTINGS_FILE).write_text(json.dumps({"tts_streaming": True}), encoding="utf-8")
        bad += ok(st.load_window_settings(root) == {"tts_streaming": True}, "настройки окна прочитаны")
        (root / app_discord.SETTINGS_FILE).write_text("{битый", encoding="utf-8")
        bad += ok(st.load_window_settings(root) == {}, "битый файл настроек не роняет самопроверку")
    return bad


def check_stats() -> int:
    bad = 0
    s = SessionStats()
    bad += ok(s.live_line() == "ждём речь…", "до первой фразы — «ждём речь…»")
    for i in range(40):
        s.add("peer", {"dur": 2.0, "shown_s": 1.0 if i < 10 else 2.0})
    bad += ok(s.live_line() == "субтитр через 2.0 с · до экрана дошло 100% речи · потерь нет",
              f"без потерь: {s.live_line()}")
    s.add_drop("чужой голос", 30.0, 9)
    s.add_drop("низкая уверенность", 5.0, 3)
    line = s.live_line()
    bad += ok("до экрана дошло 70% речи" in line and "больше всего выкинуто: чужой голос 30 с" in line,
              f"с потерями: {line}")
    s.setup = {"перевод": "google/gemini-3.5-flash-lite через google-ai-studio", "словарь игры": "bombanana"}
    d = s.as_dict()
    bad += ok(d.get("setup", {}).get("словарь игры") == "bombanana"
              and any(m.startswith("  Работало: перевод google/gemini-3.5-flash-lite") for m in s.summary()),
              "что работало — в JSON (setup) и в итог")
    return bad


def main() -> int:
    bad = check_stream_llm() + check_discord_settings() + check_selftest_pick() + check_stats()
    print(f"\n{'ВСЁ OK' if not bad else f'ПРОВАЛОВ: {bad}'}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
