"""Диагностика озвучки: где считает, сколько занимает, что звучит.

Зачем. Клон голоса (Qwen3-TTS) замеряли 19.09 — 8-12 с на фразу против 0.3 с у VOICEVOX, и из-за
этого клон отложили. Но 0.6B на RTX 5080 обязан синтезировать фразу за доли секунды, значит дело
не в модели. Два правдоподобных объяснения, и оба видны по цифрам:
  1) считает CPU — pip install qwen-tts тянет torch как зависимость и может положить CPU-сборку
     поверх cu128 (тогда в логе будет «БЕЗ CUDA»);
  2) модель не ставит конец фразы и генерирует тишину до потолка токенов (тогда «тишины срезано»).

Запуск (venv активирован, из папки проекта):
    python tts_selftest.py                  # бэкенд из config-ja.yaml
    python tts_selftest.py --backend qwen    # явно клон голоса
    python tts_selftest.py --backend voicevox
    python tts_selftest.py --save out        # сложить .wav рядом, чтобы послушать

Что смотреть: RTF (время синтеза / длительность звука). Нужен RTF < 0.3 — тогда озвучка
не отстаёт от разговора. RTF > 1 означает, что синтез идёт медленнее, чем длится сама фраза.
"""

from __future__ import annotations

import argparse
import importlib.util
import struct
import sys
import time
import wave
from pathlib import Path

PHRASES_JA = [
    "ミッド行くからカバー頼む",
    "ウルトある、仕掛けていいよ",
    "やべ、死んだわ。あと二十秒で復活する",
]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def save_wav(path: Path, pcm: bytes, sr: int = 48000) -> None:
    """PCM 48 кГц стерео int16 — ровно то, что отдают бэкенды в Discord."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["qwen", "voicevox"], help="по умолчанию из конфига")
    ap.add_argument("--config", default="config-ja.yaml")
    ap.add_argument("--save", help="папка для .wav")
    args = ap.parse_args()

    cfg = _load("lt_cfg", "src/live_transcriber/config.py").load_config(args.config)
    d = cfg.discord
    backend = args.backend or d.tts_backend
    print(f"Бэкенд озвучки: {backend}\n")

    if backend == "qwen":
        mod = _load("lt_tts_qwen", "src/live_transcriber/tts_qwen.py")
        tts = mod.QwenCloneTTS(ref_audio=d.tts_ref_audio, ref_text=d.tts_ref_text,
                               model=d.tts_model, lang="ja")
    else:
        mod = _load("lt_tts_vv", "src/live_transcriber/tts_voicevox.py")
        tts = mod.VoicevoxTTS(base_url=d.tts_url, speaker=d.tts_speaker,
                              speaker_name=d.tts_speaker_name, speed=d.tts_speed)

    t0 = time.perf_counter()
    ok = tts.load()
    print(f"load(): {'ok' if ok else 'ОШИБКА'} за {time.perf_counter() - t0:.1f}с")
    if getattr(tts, "env_note", ""):
        print(f"окружение: {tts.env_note}")
    if not ok:
        print(f"причина: {tts.last_error}")
        return 1
    print(f"голос: {getattr(tts, 'resolved_name', '') or '—'}\n")

    out_dir = Path(args.save) if args.save else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    rtfs = []
    for i, text in enumerate(PHRASES_JA, 1):
        t0 = time.perf_counter()
        pcm = tts.synth(text)
        dt = time.perf_counter() - t0
        if not pcm:
            print(f"{i}. ПУСТО: {tts.last_error}")
            continue
        audio_s = len(pcm) / (48000 * 2 * 2)      # стерео int16 48 кГц
        rtf = dt / audio_s if audio_s else 0.0
        rtfs.append(rtf)
        line = f"{i}. {dt:5.2f}с синтеза → {audio_s:4.1f}с звука | RTF {rtf:.2f} | {text}"
        wasted = getattr(tts, "last_wasted_s", 0.0)
        if wasted > 0.3:
            line += f" | тишины срезано {wasted:.1f}с"
        print(line)
        if out_dir:
            save_wav(out_dir / f"tts_{i}.wav", pcm)

    if rtfs:
        best = min(rtfs)
        engine = getattr(tts, "engine", "")
        print(f"\nЛучший RTF: {best:.2f}" + (f" (рантайм: {engine})" if engine else ""))
        if best > 1.0:
            print("Синтез медленнее реального времени.")
            if engine == "vanilla":
                print("  Работает обычный рантайм qwen-tts — он дёргает ~500 CUDA-ядер на шаг")
                print("  и упирается не в карту, а в накладные расходы. Ставь быстрый:")
                print("    pip install faster-qwen3-tts")
                print("  и запусти этот тест снова — должно стать в 5-9 раз быстрее.")
            else:
                print("  Смотри строку «окружение» выше: нет CUDA → переставь torch под карту")
                print("  (cu128 для 50-й серии). CUDA есть → напиши мне цифры, разберём дальше.")
        elif best > 0.3:
            print("Терпимо, но заметно. Для живого разговора целимся в RTF < 0.3.")
        else:
            print("Норма: озвучка успевает за разговором.")
    if out_dir:
        print(f"\nФайлы: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
