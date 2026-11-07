"""Тест: детектор речи (Silero) грузится из кэша torch.hub без сети.

Зачем. torch.hub.load("snakers4/silero-vad") без ветки при КАЖДОМ вызове спрашивает у github.com, какая
ветка главная, и ждёт ответа без ограничения по времени (torch/hub.py, _parse_repo_info). Окно Discord
создаёт детектор при первом звуке собеседника, прямо в потоке приёма звука. Опыт 07.11: GitHub не
отвечает — приём звука встаёт, а Стоп не возвращается (both_probe_0711.py). Модель при этом давно лежит
в кэше, и сеть ей не нужна.

Проверка в два слоя: на заглушке torch — откуда грузим (кэш как локальная папка, без кэша — с явной
веткой); если в этом окружении есть настоящий torch и кэш Silero — настоящий SileroVAD создаётся,
когда любой запрос в сеть падает.

Запуск: python test_vad_offline.py
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).parent
VAD_PY = ROOT / "src" / "live_transcriber" / "vad.py"


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


class FakeModel:
    def __call__(self, chunk, sr):
        return types.SimpleNamespace(item=lambda: 0.0)

    def eval(self):
        return self

    def reset_states(self):
        pass


def load_with_stub(hub_dir: Path):
    """vad.py на заглушке torch: hub.get_dir — наша папка, hub.load записывает, как его позвали."""
    calls = []
    torch_stub = types.ModuleType("torch")
    torch_stub.hub = types.SimpleNamespace(
        get_dir=lambda: str(hub_dir),
        load=lambda *a, **k: (calls.append((a, k)), (FakeModel(), None))[1],
    )
    torch_stub.from_numpy = lambda x: types.SimpleNamespace(float=lambda: x)
    saved = sys.modules.get("torch")
    sys.modules["torch"] = torch_stub
    try:
        spec = importlib.util.spec_from_file_location("lt_vad_offline", VAD_PY)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["lt_vad_offline"] = mod
        spec.loader.exec_module(mod)
        mod.SileroVAD()
    finally:
        if saved is not None:
            sys.modules["torch"] = saved
        else:
            sys.modules.pop("torch", None)
    return calls


def check_stub() -> int:
    bad = 0
    hub = Path(tempfile.mkdtemp())
    repo = hub / "snakers4_silero-vad_master"
    repo.mkdir()
    (repo / "hubconf.py").write_text("# заглушка\n", encoding="utf-8")
    calls = load_with_stub(hub)
    args, kw = calls[0] if calls else ((), {})
    bad += ok(len(calls) == 1 and Path(args[0]) == repo and kw.get("source") == "local",
              f"кэш есть: грузим его как локальную папку, в сеть не ходим ({calls})")

    calls = load_with_stub(Path(tempfile.mkdtemp()))
    args, kw = calls[0] if calls else ((), {})
    bad += ok(len(calls) == 1 and args[0] == "snakers4/silero-vad:master" and kw.get("source", "github") == "github",
              f"кэша нет (первый запуск): качаем с явной веткой — без вопроса «какая ветка главная» ({calls})")
    return bad


REAL = r"""
import sys, importlib.util
from pathlib import Path
import torch, torch.hub
def offline(*a, **k):
    raise RuntimeError("сеть недоступна")
torch.hub.urlopen = offline
spec = importlib.util.spec_from_file_location("lt_vad_real", sys.argv[1])
mod = importlib.util.module_from_spec(spec); sys.modules["lt_vad_real"] = mod; spec.loader.exec_module(mod)
mod.SileroVAD()
print("создан")
"""


def check_real() -> int:
    """Настоящий torch и настоящий кэш: сеть сломана — детектор всё равно создаётся."""
    if importlib.util.find_spec("torch") is None:
        print("SKIP настоящий torch: в этом окружении его нет")
        return 0
    probe = subprocess.run([sys.executable, "-c", "import torch.hub; print(torch.hub.get_dir())"],
                           capture_output=True, text=True)
    hub = Path(probe.stdout.strip() or "/nonexistent")
    if not any((hub / f"snakers4_silero-vad_{ref}" / "hubconf.py").is_file() for ref in ("master", "main")):
        print(f"SKIP настоящий torch: Silero нет в кэше {hub}")
        return 0
    r = subprocess.run([sys.executable, "-c", REAL, str(VAD_PY)], capture_output=True, text=True, timeout=300)
    return ok(r.returncode == 0 and "создан" in r.stdout,
              f"настоящий Silero без сети: {'создан' if r.returncode == 0 else r.stderr.strip().splitlines()[-1:]}")


def main() -> int:
    bad = check_stub() + check_real()
    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
