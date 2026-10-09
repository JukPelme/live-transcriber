"""Smart Turn v3 — семантический детектор конца фразы (pipecat-ai/smart-turn, BSD-2-Clause).

Зачем. Без него конец реплики ловится таймером тишины (vad.silence_s, у своей речи discord.my_silence_s
= 0.8 с). Таймер не знает, закончена фраза или человек просто вдохнул: короткий порог рубит на полуслове,
длинный добавляет полсекунды задержки к КАЖДОЙ фразе. Детектор слушает последние 8 с и отвечает,
звучит ли речь законченной — по интонации, темпу и грамматике.

Модель: 8M параметров, ONNX int8 (8 МБ) или fp32 (32 МБ). Официальный бенчмарк v3.2-cpu:
японский 96.2%, русский 93.5%, общая 92.6% на 31.5k примеров.

Схема врезки (см. vad.py): VAD ждёт короткую паузу turn_check_silence_s (0.25 с) → спрашиваем детектор →
«закончено» режем сразу, «не закончено» досиживаем полный silence_s, как было раньше. То есть детектор
только УКОРАЧИВАЕТ ожидание и никогда не удлиняет.

Важно про скорость: заявленные 12 мс — на современном десктопном CPU. На слабом железе инференс + расчёт
log-mel могут съесть больше, чем экономят. Поэтому load() делает самозамер и при превышении budget_ms
отказывается работать (ready=False) — пайплайн остаётся на таймере и ничего не теряет.
"""

from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import numpy as np

SR = 16000
WINDOW_S = 8
WINDOW_SAMPLES = WINDOW_S * SR

HF_BASE = "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/"
CPU_MODEL = "smart-turn-v3.2-cpu.onnx"   # int8, ~8 МБ — для CPU
GPU_MODEL = "smart-turn-v3.2-gpu.onnx"   # fp32, ~32 МБ — для CUDA (+1% точности)
_MIN_BYTES = 1_000_000                    # меньше — значит скачалась HTML-заглушка, не модель


def cache_dir() -> Path:
    """Куда класть скачанную модель."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return Path(base) / "live-transcriber"
    return Path(os.path.expanduser("~/.cache/live-transcriber"))


def ensure_model(name: str = CPU_MODEL, log: Optional[Callable[[str], None]] = None) -> Path:
    """Путь к модели; если нет — качает с HuggingFace в кэш. Качает атомарно (tmp → rename),
    чтобы прерванная загрузка не оставила битый файл, который потом «загрузится»."""
    dest = cache_dir() / name
    if dest.exists() and dest.stat().st_size >= _MIN_BYTES:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    if log:
        log(f"Smart Turn: качаю {name} (~{32 if 'gpu' in name else 8} МБ)…")
    urllib.request.urlretrieve(HF_BASE + name, tmp)
    if tmp.stat().st_size < _MIN_BYTES:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{name}: скачалось {tmp.stat().st_size if tmp.exists() else 0} байт — не модель")
    tmp.replace(dest)
    return dest


class SmartTurn:
    """Один экземпляр на процесс: ONNX-сессия и экстрактор фич потокобезопасны на чтение,
    а держать по копии на каждого участника Discord незачем.

    is_complete() возвращает True / False / None (None = детектор недоступен, решай таймером).
    """

    def __init__(self, model_path: str = "", threshold: float = 0.6, provider: str = "auto",
                 budget_ms: float = 120.0, log: Optional[Callable[[str], None]] = None):
        self.model_path = model_path
        self.threshold = float(threshold)
        self.provider = provider
        self.budget_ms = float(budget_ms)
        self._log = log
        self._sess = None
        self._fe = None
        self._fe_device: Optional[str] = None
        self.ready = False
        self.note = ""
        self.bench_ms = 0.0
        self.last_ms = 0.0
        self.last_prob = 0.0
        self.calls = 0
        self.cuts = 0            # сколько раз сказал «закончено» (сэкономленные ожидания)

    def _say(self, msg: str) -> None:
        if self._log:
            self._log(msg)

    def load(self) -> bool:
        """Грузит модель и делает самозамер. False = работаем по таймеру, причина в self.note."""
        try:
            import onnxruntime as ort
            from transformers import WhisperFeatureExtractor
        except ImportError as e:
            self.note = f"нет пакета: {e.name} (pip install onnxruntime transformers)"
            self._say(f"Smart Turn выключен — {self.note}")
            return False

        try:
            avail = ort.get_available_providers()
            use_cuda = (self.provider == "cuda"
                        or (self.provider == "auto" and "CUDAExecutionProvider" in avail))
            if self.model_path:
                path = Path(os.path.expanduser(self.model_path))
                if not path.exists():
                    self.note = f"файл модели не найден: {path}"
                    self._say(f"Smart Turn выключен — {self.note}")
                    return False
            else:
                path = ensure_model(GPU_MODEL if use_cuda else CPU_MODEL, log=self._say)

            so = ort.SessionOptions()
            # 1 поток: модель крошечная, на 2+ потоках накладные расходы больше самого счёта (замерено)
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda
                         else ["CPUExecutionProvider"])
            self._sess = ort.InferenceSession(str(path), sess_options=so, providers=providers)
            # Смотрим ФАКТИЧЕСКИЙ провайдер, а не запрошенный: при несовпадении версий CUDA
            # onnxruntime молча садится на процессор, а мы писали в лог «CUDA». Вдобавок под
            # CUDA качается fp32-модель 32 МБ вместо int8 на 8 МБ, и на процессоре она вдвое дольше
            real = self._sess.get_providers()[0]
            if use_cuda and real != "CUDAExecutionProvider":
                self._say("Smart Turn: CUDA не поднялась, считаю на процессоре. Для него лучше "
                          "vad.turn_provider: \"cpu\" — тогда возьмётся лёгкая int8-модель")
            self._fe = WhisperFeatureExtractor(chunk_length=WINDOW_S)
            # log-mel на GPU, если он уже есть в процессе (whisper всё равно держит torch+CUDA)
            self._fe_device = "cuda" if real == "CUDAExecutionProvider" else None
        except Exception as e:  # noqa: BLE001
            self.note = f"не загрузилась: {type(e).__name__}: {e}"
            self._say(f"Smart Turn выключен — {self.note}")
            return False

        self.ready = True
        self.bench_ms = self._bench()
        where = "CUDA" if self._fe_device == "cuda" else "CPU"
        if self.budget_ms > 0 and self.bench_ms > self.budget_ms:
            self.ready = False
            self.note = (f"{self.bench_ms:.0f} мс на фразу при лимите {self.budget_ms:.0f} мс "
                         f"({where}) — дороже, чем экономит")
            self._say(f"Smart Turn выключен — {self.note}. Поднять vad.turn_budget_ms, "
                      f"если всё равно нужен, или поставить onnxruntime-gpu")
            return False
        self.note = f"{where}, {self.bench_ms:.0f} мс на фразу, порог {self.threshold:.2f}"
        self._say(f"Smart Turn готов: {self.note}")
        return True

    def _bench(self) -> float:
        """Медиана 3 прогонов на тишине. Первый прогон прогревочный (аллокации, кэш ядер)."""
        quiet = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        self._predict(quiet)
        t = []
        for _ in range(3):
            t0 = time.perf_counter()
            self._predict(quiet)
            t.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(t))

    def _predict(self, audio: np.ndarray) -> float:
        """Вероятность того, что фраза закончена. ONNX отдаёт уже сигмоиду (выход зовётся logits
        по наследству, но benchmark.py апстрима сравнивает его напрямую с 0.5)."""
        x = np.asarray(audio, dtype=np.float32)
        # Последние 8 с; короткое дополняем тишиной СЛЕВА — модель смотрит на конец окна
        x = x[-WINDOW_SAMPLES:] if x.size > WINDOW_SAMPLES else np.pad(x, (WINDOW_SAMPLES - x.size, 0))
        kw = dict(sampling_rate=SR, return_tensors="np", padding="max_length",
                  max_length=WINDOW_SAMPLES, truncation=True, do_normalize=True)
        if self._fe_device:
            try:
                feats = self._fe(x, device=self._fe_device, **kw).input_features
            except (TypeError, RuntimeError):
                self._fe_device = None          # старый transformers или CUDA недоступна в этом процессе
                feats = self._fe(x, **kw).input_features
        else:
            feats = self._fe(x, **kw).input_features
        feats = np.asarray(feats, dtype=np.float32)
        if feats.ndim == 2:
            feats = feats[None]
        out = self._sess.run(None, {"input_features": feats})[0]
        return float(np.asarray(out).reshape(-1)[0])

    def is_complete(self, audio: np.ndarray) -> Optional[bool]:
        """True = фраза закончена, можно переводить сразу. False = человек ещё говорит.
        None = детектор не работает (ошибка инференса или не загружен) — решай таймером."""
        if not self.ready or self._sess is None:
            return None
        try:
            t0 = time.perf_counter()
            prob = self._predict(audio)
            self.last_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as e:  # noqa: BLE001
            self.ready = False
            self.note = f"ошибка инференса: {type(e).__name__}: {e}"
            self._say(f"Smart Turn отключён — {self.note}")
            return None
        self.calls += 1
        self.last_prob = prob
        done = prob >= self.threshold
        if done:
            self.cuts += 1
        return done

    def stats_line(self) -> str:
        if not self.calls:
            return f"Smart Turn: {self.note or 'не использовался'}"
        return (f"Smart Turn: {self.cuts}/{self.calls} фраз закрыто досрочно, "
                f"последняя p={self.last_prob:.2f}, {self.last_ms:.0f} мс")


def make_turn_detector(vad_cfg, log: Optional[Callable[[str], None]] = None) -> Optional["SmartTurn"]:
    """Создаёт детектор по конфигу vad. None = работаем по таймеру (выключен в конфиге,
    нет пакетов, не скачался или не уложился в бюджет). Любая причина уже в логе."""
    if not getattr(vad_cfg, "turn_detection", False):
        return None
    det = SmartTurn(model_path=vad_cfg.turn_model, threshold=vad_cfg.turn_threshold,
                    provider=vad_cfg.turn_provider, budget_ms=vad_cfg.turn_budget_ms, log=log)
    return det if det.load() else None
