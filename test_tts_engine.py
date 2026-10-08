"""Тест выбора рантайма озвучки в QwenCloneTTS: faster (CUDA-графы) против ванильного qwen-tts.

Настоящие пакеты тут не нужны — torch, faster_qwen3_tts и qwen_tts подменены заглушками.
Проверяем ровно то, что легко сломать опечаткой и что иначе вылезет только на машине клиента:
у faster параметр зовётся device и xvec_only, у ванильного — device_map и voice_clone_prompt.

Запуск: python test_tts_engine.py
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

REF = Path(__file__).parent / "profiles" / "dmitriy_ref.wav"


def fake_torch():
    t = types.ModuleType("torch")
    # Без __spec__ настоящий transformers при импорте падает на проверке «а torch ли это»,
    # и мы проверяли бы не выбор рантайма, а поведение заглушки
    t.__spec__ = importlib.machinery.ModuleSpec("torch", None)
    t.bfloat16, t.float32 = "bf16", "fp32"
    t.__version__ = "2.12.0+cu128"
    t.version = types.SimpleNamespace(cuda="12.8")
    t.cuda = types.SimpleNamespace(is_available=lambda: True,
                                   get_device_name=lambda i: "RTX 5080 Laptop GPU")
    return t


class FakeFaster:
    """Подделка FasterQwen3TTS: запоминает, как её звали."""
    created = {}
    calls = []
    warmed = 0

    @classmethod
    def from_pretrained(cls, name, **kw):
        obj = cls()
        FakeFaster.created = {"name": name, **kw}
        return obj

    def warmup(self, *a, **kw):
        FakeFaster.warmed += 1

    def generate_voice_clone(self, **kw):
        FakeFaster.calls.append(kw)
        return [np.sin(np.arange(16000) * 0.01).astype(np.float32) * 0.5], 16000


class FakeVanilla:
    created = {}
    calls = []
    prompts = []

    @classmethod
    def from_pretrained(cls, name, **kw):
        FakeVanilla.created = {"name": name, **kw}
        return cls()

    def create_voice_clone_prompt(self, **kw):
        FakeVanilla.prompts.append(kw)
        return {"prompt": True}

    def generate_voice_clone(self, **kw):
        FakeVanilla.calls.append(kw)
        return [np.sin(np.arange(16000) * 0.01).astype(np.float32) * 0.5], 16000


def load_module(with_faster: bool, with_vanilla: bool):
    """Перезагружаем tts_qwen.py с нужным набором «установленных» пакетов."""
    for name in ("torch", "faster_qwen3_tts", "qwen_tts", "lt_tts"):
        sys.modules.pop(name, None)
    sys.modules["torch"] = fake_torch()
    if with_faster:
        m = types.ModuleType("faster_qwen3_tts")
        m.FasterQwen3TTS = FakeFaster
        sys.modules["faster_qwen3_tts"] = m
    if with_vanilla:
        m = types.ModuleType("qwen_tts")
        m.Qwen3TTSModel = FakeVanilla
        sys.modules["qwen_tts"] = m
    path = Path(__file__).parent / "src" / "live_transcriber" / "tts_qwen.py"
    spec = importlib.util.spec_from_file_location("lt_tts", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lt_tts"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    if not REF.exists():
        print(f"нет файла записи {REF} — тест пропущен")
        return 0
    bad = 0

    # 1. Есть оба пакета → берём быстрый
    FakeFaster.calls.clear(); FakeFaster.warmed = 0
    mod = load_module(with_faster=True, with_vanilla=True)
    tts = mod.QwenCloneTTS(ref_audio=str(REF))
    ok = tts.load() and tts.engine == "faster"
    print(f"{'OK  ' if ok else 'FAIL'} оба пакета → рантайм '{tts.engine}' (ждём faster)")
    bad += not ok

    ok = FakeFaster.created.get("device") == "cuda:0" and "device_map" not in FakeFaster.created
    print(f"{'OK  ' if ok else 'FAIL'} faster получил device='cuda:0' (не device_map): {FakeFaster.created}")
    bad += not ok

    ok = FakeFaster.warmed == 1
    print(f"{'OK  ' if ok else 'FAIL'} CUDA-графы прогреты при загрузке: warmup вызван {FakeFaster.warmed} раз")
    bad += not ok

    pcm = tts.synth("ミッド行くからカバー頼む")
    kw = FakeFaster.calls[-1] if FakeFaster.calls else {}
    ok = bool(pcm) and kw.get("ref_audio") == str(REF) and kw.get("xvec_only") is True \
        and "voice_clone_prompt" not in kw
    print(f"{'OK  ' if ok else 'FAIL'} synth через faster: ref_audio+xvec_only, без voice_clone_prompt")
    bad += not ok

    ok = tts.last_rtf > 0 and "faster" in tts.stats_line()
    print(f"{'OK  ' if ok else 'FAIL'} статистика: {tts.stats_line()}")
    bad += not ok

    # 2. Только ванильный → старый путь с готовым промптом
    FakeVanilla.calls.clear(); FakeVanilla.prompts.clear()
    mod = load_module(with_faster=False, with_vanilla=True)
    tts = mod.QwenCloneTTS(ref_audio=str(REF))
    ok = tts.load() and tts.engine == "vanilla"
    print(f"{'OK  ' if ok else 'FAIL'} только qwen-tts → рантайм '{tts.engine}' (ждём vanilla)")
    bad += not ok

    ok = FakeVanilla.created.get("device_map") == "cuda:0" and len(FakeVanilla.prompts) == 1
    print(f"{'OK  ' if ok else 'FAIL'} ванильный получил device_map и построил промпт заранее")
    bad += not ok

    tts.synth("やべ、死んだわ")
    kw = FakeVanilla.calls[-1] if FakeVanilla.calls else {}
    ok = "voice_clone_prompt" in kw and "ref_audio" not in kw
    print(f"{'OK  ' if ok else 'FAIL'} synth через ванильный: voice_clone_prompt, без ref_audio")
    bad += not ok

    # 3. Нет ни одного → понятная ошибка, а не падение
    mod = load_module(with_faster=False, with_vanilla=False)
    tts = mod.QwenCloneTTS(ref_audio=str(REF))
    ok = not tts.load() and "faster-qwen3-tts" in tts.last_error
    print(f"{'OK  ' if ok else 'FAIL'} без пакетов: «{tts.last_error[:70]}…»")
    bad += not ok

    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
