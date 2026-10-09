"""Кто из собеседников говорит — NVIDIA Nemotron-3-Diarization через ONNX.

Зачем. В локальном режиме все голоса из Discord приходят ОДНИМ потоком (Voicemeeter отдаёт
микс), и подписать реплики нечем: наш старый speaker_detector.py различает голоса по высоте,
яркости и громкости, а громкость зависит от того, как человек сидит у микрофона. Для двух
японцев это гадание.

Модель (100M, лицензия OpenMDW 1.1, коммерческое использование разрешено) даёт активность
до восьми голосов на КАЖДЫЙ 10-мс кадр — то есть видно и перекрытие, когда говорят разом.

Нумерация голосов — по порядку появления (Sortformer arrival-time order): канал k достаётся
k-му голосу, прозвучавшему в потоке. Чтобы «голос 1» не менялся от реплики к реплике, модель
принимает cached_embeds — эмбеддинги прошлых кусков. Кэш ведём здесь же.

Модель качается при первом запуске в тот же кэш, что и Smart Turn.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

HF_BASE = "https://huggingface.co/onnx-community/Nemotron-3-Diarization-ONNX/resolve/main/onnx/"
# Граф и веса лежат отдельно: сам .onnx ~0.3 МБ, веса — в .onnx_data рядом
VARIANTS = {
    "fp16": ("model_fp16.onnx", "model_fp16.onnx_data", 190),   # для CUDA
    "int8": ("model_quantized.onnx", "model_quantized.onnx_data", 115),
    "fp32": ("model.onnx", "model.onnx_data", 380),
}
SR = 16000
HOP = 160           # 10 мс на мел-кадр
N_FFT = 512
WIN = 400
PREEMPH = 0.97
N_MELS = 128
LOG_GUARD = 2.0 ** -24
SUBSAMPLING = 8     # 8 мел-кадров = 1 кадр энкодера (80 мс)
MAX_SPEAKERS = 8


def _add_cuda_dll_dirs() -> None:
    """Windows: показать onnxruntime, где лежат cudnn и cublas.

    onnxruntime-gpu ищет их в PATH, а у нас они приехали внутрь пакета torch (torch\\lib)
    или пакетов nvidia-*. Не найдя, он НЕ падает, а молча откатывается на процессор —
    и fp16-модель начинает считаться эмуляцией, то есть медленнее любого другого варианта.
    Поймано у клиента 09.10: «Диаризация: fp16 на CPU» при живом CUDAExecutionProvider.
    """
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    seen: list[Path] = []
    try:
        import torch  # noqa: F401
        seen.append(Path(torch.__file__).parent / "lib")
    except Exception:  # noqa: BLE001
        pass
    try:
        import site
        for root in {*site.getsitepackages(), site.getusersitepackages()}:
            nv = Path(root) / "nvidia"
            if nv.is_dir():
                seen.extend(p for p in nv.glob("*/bin") if p.is_dir())
    except Exception:  # noqa: BLE001
        pass
    for d in seen:
        try:
            os.add_dll_directory(str(d))
        except Exception:  # noqa: BLE001
            pass


def _cache_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache")
    d = Path(base) / "live-transcriber"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ мел-признаки
def _slaney_mel_filters() -> np.ndarray:
    """Копия librosa.filters.mel(sr=16000, n_fft=512, n_mels=128, norm="slaney").

    Своя реализация, чтобы не тащить librosa (она тянет numba) ради тридцати строк.
    Совпадение с librosa проверяется тестом test_diarizer_nemotron.py.
    """
    f_sp = 200.0 / 3.0
    min_log_hz, min_log_mel = 1000.0, 1000.0 / (200.0 / 3.0)
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        return np.where(f < min_log_hz, f / f_sp,
                        min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        return np.where(m < min_log_mel, f_sp * m, min_log_hz * np.exp(logstep * (m - min_log_mel)))

    fft_freqs = np.linspace(0, SR / 2.0, N_FFT // 2 + 1)
    mel_pts = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(SR / 2.0), N_MELS + 2))

    ramps = mel_pts[:, None] - fft_freqs[None, :]
    fdiff = np.diff(mel_pts)
    weights = np.maximum(0.0, np.minimum(-ramps[:-2] / fdiff[:-1, None], ramps[2:] / fdiff[1:, None]))
    # norm="slaney": площадь каждого фильтра приводится к единице
    weights *= (2.0 / (mel_pts[2:N_MELS + 2] - mel_pts[:N_MELS]))[:, None]
    return weights.astype(np.float32)


_MEL_FILTERS: Optional[np.ndarray] = None


def log_mel(audio: np.ndarray) -> np.ndarray:
    """float32 моно 16 кГц → [кадры, 128] лог-мел ровно как у NemotronAsrStreamingFeatureExtractor.

    Шаги те же и в том же порядке: преэмфазис, STFT с центрированием, квадрат модуля,
    мел-банк slaney, натуральный логарифм с полом 2^-24. Нормализации НЕТ — модель её не ждёт.
    """
    global _MEL_FILTERS
    if _MEL_FILTERS is None:
        _MEL_FILTERS = _slaney_mel_filters()
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return np.zeros((0, N_MELS), dtype=np.float32)
    x = np.concatenate([x[:1], x[1:] - PREEMPH * x[:-1]])

    pad = N_FFT // 2
    xp = np.pad(x, (pad, pad), mode="constant")
    n_frames = 1 + (len(xp) - N_FFT) // HOP
    if n_frames <= 0:
        return np.zeros((0, N_MELS), dtype=np.float32)
    # Окно длиной win_length, симметричное (periodic=False), по центру кадра n_fft
    window = np.hanning(WIN).astype(np.float32)
    padded_win = np.zeros(N_FFT, dtype=np.float32)
    off = (N_FFT - WIN) // 2
    padded_win[off:off + WIN] = window

    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = xp[idx] * padded_win
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    mel = power @ _MEL_FILTERS.T
    return np.log(mel + LOG_GUARD).astype(np.float32)


# ------------------------------------------------------------------ модель
class NemotronDiarizer:
    """Стриминговая диаризация с памятью на голоса между репликами."""

    def __init__(self, variant: str = "auto", provider: str = "auto",
                 threshold: float = 0.5, cache_frames: int = 188, log=None):
        self.variant = variant
        self.provider = provider
        self.threshold = threshold
        # Сколько кадров энкодера (80 мс) помним о прошлых голосах. 188 ≈ 15 с речи —
        # хватает, чтобы узнать человека, и не раздувает вход каждого вызова
        self.cache_frames = cache_frames
        self._log = log or (lambda s: None)
        self._sess = None
        self._cache = np.zeros((1, 0, 512), dtype=np.float32)
        self._lock = threading.Lock()
        self.last_ms = 0.0
        self.calls = 0
        self.resolved = ""

    # -------------------------------------------------------------- загрузка
    def _download(self, name: str) -> Path:
        dst = _cache_dir() / name
        if dst.exists() and dst.stat().st_size > 0:
            return dst
        self._log(f"Диаризация: качаю {name}...")
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(HF_BASE + name, tmp)
        tmp.replace(dst)
        return dst

    def load(self) -> None:
        _add_cuda_dll_dirs()
        import onnxruntime as ort

        # Штатный способ подсунуть onnxruntime библиотеки CUDA и cuDNN из пакета torch
        # (есть с 1.21). Без него он ищет их только в PATH, не находит и молча считает на
        # процессоре: get_available_providers() при этом ВРЁТ — там перечислены провайдеры,
        # с которыми пакет собран, а не те, что реально поднимаются
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception as e:  # noqa: BLE001
                self._log(f"Диаризация: preload_dlls не отработал ({type(e).__name__}), пробуем как есть")

        have_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
        variant = self.variant
        if variant == "auto":
            # fp16 только на видеокарте: на CPU fp16-ядра эмулируются и выходит медленнее int8
            variant = "fp16" if have_cuda else "int8"
        graph, data, mb = VARIANTS[variant]
        self._download(data)                      # веса должны лежать рядом с графом
        path = self._download(graph)

        if self.provider == "auto":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if have_cuda else ["CPUExecutionProvider"]
        elif self.provider == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # Список попыток: сначала то, что просили, потом запасные. Пробуем КАЖДУЮ только со
        # своим провайдером, без списка-с-запасным: иначе onnxruntime при отказе CUDA молча
        # уходит на процессор, и причина теряется. У клиента 09.10 так и вышло — Smart Turn
        # на CUDA работал, а эта модель оказалась на процессоре без единого слова почему.
        plan = [(variant, providers[0])]
        if providers[0] == "CUDAExecutionProvider":
            if variant == "fp16":
                plan.append(("fp32", "CUDAExecutionProvider"))   # вдруг дело в fp16-ядрах
            plan.append(("int8", "CPUExecutionProvider"))
        last_err = ""
        for want, prov in plan:
            graph, data, mb = VARIANTS[want]
            try:
                self._download(data)
                p = self._download(graph)
                sess = ort.InferenceSession(str(p), so, providers=[prov])
                if sess.get_providers()[0] != prov:
                    raise RuntimeError(f"сессия поднялась на {sess.get_providers()[0]}, а не на {prov}")
                self._sess, variant, used = sess, want, prov
                break
            except Exception as e:  # noqa: BLE001
                last_err = f"{type(e).__name__}: {str(e)[:200]}"
                self._log(f"Диаризация: {want} на {prov.replace('ExecutionProvider', '')} не вышло — {last_err}")
        else:
            raise RuntimeError(f"ни один вариант не запустился. Последняя ошибка — {last_err}")

        if used == "CPUExecutionProvider" and providers[0] == "CUDAExecutionProvider":
            # Самая частая причина на Windows: пакет из PyPI собран под CUDA 13, а в системе
            # 12.x (её приносит torch). Тогда DLL провайдера не грузится, и всё идёт на процессор
            self._log("Диаризация: видеокарта не поднялась. Обычно это несовпадение CUDA: пакет "
                      "onnxruntime-gpu из PyPI собран под CUDA 13, а torch принёс 12.8. Сборка под 12.x: "
                      "pip install onnxruntime-gpu --index-url "
                      "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/")

        self.resolved = f"{variant} на {used.replace('ExecutionProvider', '')} ({mb} МБ)"
        self._log(f"Диаризация: Nemotron-3, {self.resolved}")
        if used == "CPUExecutionProvider":
            self._log("ВНИМАНИЕ: различение голосов на процессоре считает больше секунды на реплику — "
                      "в живом разговоре это заметно. Выключается discord.peer_diarization: false")

    # -------------------------------------------------------------- работа
    def reset(self) -> None:
        """Забыть голоса — например, когда собеседники в канале сменились."""
        with self._lock:
            self._cache = np.zeros((1, 0, 512), dtype=np.float32)

    def speakers(self, audio: np.ndarray) -> tuple[list[int], np.ndarray]:
        """Кто говорил в этом куске.

        Возвращает (номера голосов по убыванию их доли речи, матрица активности [кадры, 8]).
        Пустой список — речи не нашлось.
        """
        import time

        if self._sess is None:
            self.load()
        feats = log_mel(audio)
        if feats.shape[0] < SUBSAMPLING:
            return [], np.zeros((0, MAX_SPEAKERS), dtype=np.float32)

        with self._lock:
            cache = self._cache
            enc_frames = math.ceil(feats.shape[0] / SUBSAMPLING)
            mask = np.ones((1, enc_frames + cache.shape[1]), dtype=np.int64)
            t0 = time.perf_counter()
            logits, chunk_embeds, _ = self._sess.run(
                None,
                {"input_features": feats[None, ...],
                 "cached_embeds": cache,
                 "attention_mask": mask},
            )
            self.last_ms = (time.perf_counter() - t0) * 1000.0
            self.calls += 1
            # Кэш голосов: держим последние cache_frames кадров, иначе вход растёт без предела
            self._cache = np.concatenate([cache, chunk_embeds], axis=1)[:, -self.cache_frames:, :]

        probs = 1.0 / (1.0 + np.exp(-logits[0]))          # sigmoid, [кадры, 8]
        active = probs[-feats.shape[0]:] if probs.shape[0] > feats.shape[0] else probs
        share = (active > self.threshold).mean(axis=0)     # доля кадров, где голос активен
        order = [int(i) for i in np.argsort(-share) if share[i] > 0.05]
        return order, active
