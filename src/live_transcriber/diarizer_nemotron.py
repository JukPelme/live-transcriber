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


# ------------------------------------------------------------------ память на голоса
class SpeakerCache:
    """Arrival-Order Speaker Cache + очередь свежих кадров — перенос на numpy из transformers
    (Nemotron3DiarizationSpeakerCache), параметры из streaming_config модели.

    Зачем так сложно. Модель нумерует голоса по порядку появления В ТОМ, ЧТО ей показали.
    Первая версия кормила ей просто последние ~15 с: стоило собеседнику помолчать дольше,
    его кадры уходили из памяти, и при возвращении он получал чужой номер. На записи с четырьмя
    голосами это давало совпадение с офлайн-эталоном меньше чем в половине окон.

    Здесь как у NVIDIA: свежие кадры живут в очереди (fifo), а вытесненные из неё не теряются,
    а сжимаются в «кэш голосов» — по несколько самых характерных кадров на КАЖДОГО говорящего,
    сгруппированных по голосам в порядке появления. Молчавший минуту человек остаётся в кэше.
    """

    def __init__(self, speaker_cache_length: int = 264, fifo_length: int = 264,
                 update_period: int = 222, silence_frames: int = 1,
                 score_threshold: float = 0.25, latest_frames_boost: float = 0.05,
                 min_positive_rate: float = 0.5, strong_boost_rate: float = 0.75,
                 weak_boost_rate: float = 1.5, num_speakers: int = MAX_SPEAKERS, dim: int = 512):
        self.speaker_cache_length = speaker_cache_length
        self.fifo_length = fifo_length
        self.update_period = update_period
        self.silence_frames = silence_frames
        self.score_threshold = score_threshold
        self.latest_frames_boost = latest_frames_boost
        self.num_speakers = num_speakers
        self.dim = dim
        # Бюджет кэша на одного говорящего за вычетом слотов тишины, и сколько кадров
        # из этого бюджета получают надбавку при сжатии — как в оригинале
        budget = speaker_cache_length // num_speakers - silence_frames
        self.min_positive = math.floor(budget * min_positive_rate)
        self.n_strong = math.floor(budget * strong_boost_rate)
        self.n_weak = math.floor(budget * weak_boost_rate)
        self.reset()

    def reset(self) -> None:
        self.cache = np.zeros((0, self.dim), dtype=np.float32)
        self.cache_probs = np.zeros((0, self.num_speakers), dtype=np.float32)
        self.fifo = np.zeros((0, self.dim), dtype=np.float32)
        self.compressed = False

    def embeds(self) -> np.ndarray:
        """Что подать модели в cached_embeds: кэш голосов, затем очередь."""
        return np.concatenate([self.cache, self.fifo], axis=0)[None, ...]

    def update(self, chunk_embeds: np.ndarray, probs: np.ndarray, silence_embeds: np.ndarray) -> None:
        """Добавить обработанный кусок.

        chunk_embeds — [кадры куска, dim] из выхода модели; probs — вероятности голосов на
        частоте энкодера для ВСЕГО входа шага: кэш, очередь, кусок.
        """
        n_cache = self.cache.shape[0]
        fifo = np.concatenate([self.fifo, chunk_embeds], axis=0)
        n_pop = 0
        if fifo.shape[0] > self.fifo_length:
            # Очередь переполнилась: выталкиваем не меньше update_period старых кадров разом
            n_pop = min(max(self.update_period, fifo.shape[0] - self.fifo_length), fifo.shape[0])
        if n_pop:
            fifo_probs = probs[n_cache:n_cache + fifo.shape[0]]
            # Несжатый кэш — это просто старые кадры по порядку, их вероятности этот шаг
            # пересчитал заново. Сжатый перемешан, и верны только сохранённые вместе с ним
            stored = self.cache_probs if self.compressed else probs[:n_cache]
            cache = np.concatenate([self.cache, fifo[:n_pop]], axis=0)
            cache_probs = np.concatenate([stored, fifo_probs[:n_pop]], axis=0)
            fifo = fifo[n_pop:]
            if cache.shape[0] > self.speaker_cache_length:
                cache, cache_probs = self._compress(cache, cache_probs, silence_embeds)
                self.compressed = True
            self.cache, self.cache_probs = cache, cache_probs
        self.fifo = fifo

    # ---------------------------------------------------------------- сжатие
    def _frame_scores(self, probs: np.ndarray) -> np.ndarray:
        """Насколько кадр характерен для своего голоса: [кадры, голоса], −inf = не брать."""
        thr = self.score_threshold
        log_p = np.log(np.maximum(probs, thr))
        log_c = np.log(np.maximum(1.0 - probs, thr))
        scores = log_p - log_c + log_c.sum(axis=-1, keepdims=True) - math.log(0.5)
        is_speech = probs > 0.5
        scores = np.where(is_speech, scores, -np.inf)
        is_pos = scores > 0
        enough = is_pos.sum(axis=0, keepdims=True) >= self.min_positive
        return np.where(~is_pos & is_speech & enough, -np.inf, scores)

    @staticmethod
    def _boost(scores: np.ndarray, k: int, boost: float) -> np.ndarray:
        """Надбавка k лучшим кадрам КАЖДОГО голоса — чтобы у всех был свой минимум мест."""
        k = min(k, scores.shape[0])
        if k <= 0:
            return scores
        out = scores.copy()
        top = np.argpartition(-scores, k - 1, axis=0)[:k]          # [k, голоса]
        cols = np.broadcast_to(np.arange(scores.shape[1]), top.shape)
        out[top, cols] += boost
        return out

    def _compress(self, embeds: np.ndarray, probs: np.ndarray, silence: np.ndarray):
        """Оставить speaker_cache_length самых характерных кадров, по голосам и по порядку."""
        n, s = probs.shape
        scores = self._frame_scores(probs)
        scores[self.speaker_cache_length:] += self.latest_frames_boost   # только что вытесненные
        scores = self._boost(scores, self.n_strong, -2.0 * math.log(0.5))
        scores = self._boost(scores, self.n_weak, -math.log(0.5))
        # Слоты тишины на каждого говорящего: +inf, всегда попадают в отбор
        scores = np.concatenate([scores, np.full((self.silence_frames, s), np.inf)], axis=0)
        embeds = np.concatenate([embeds, np.asarray(silence, dtype=np.float32).reshape(1, -1)], axis=0)
        probs = np.concatenate([probs, np.zeros((1, s), dtype=probs.dtype)], axis=0)

        n_scored = n + self.silence_frames
        sentinel = n_scored * s
        flat = scores.T.reshape(-1)                  # сначала голос, потом кадр — отсюда группировка
        top = np.argpartition(-flat, self.speaker_cache_length - 1)[:self.speaker_cache_length]
        top = np.where(np.isneginf(flat[top]), sentinel, top)
        top = np.sort(top)
        frames = np.where(top == sentinel, n, np.minimum(top % n_scored, n))
        return embeds[frames], probs[frames]


# ------------------------------------------------------------------ модель
class NemotronDiarizer:
    """Стриминговая диаризация с памятью на голоса между репликами."""

    def __init__(self, variant: str = "auto", provider: str = "auto",
                 threshold: float = 0.5, log=None):
        self.variant = variant
        self.provider = provider
        self.threshold = threshold
        self._log = log or (lambda s: None)
        self._sess = None
        # Память на голоса между репликами: очередь свежих кадров + сжатый кэш по говорящим
        self._mem = SpeakerCache()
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
            self._mem.reset()

    def speakers(self, audio: np.ndarray) -> tuple[list[int], np.ndarray]:
        """Кто говорил в этом куске.

        Возвращает (номера голосов по убыванию их доли речи, матрица активности [кадры, 8]).
        Пустой список — речи не нашлось.
        """
        import time

        if self._sess is None:
            self.load()
        feats = log_mel(audio)
        n_mel = feats.shape[0]
        if n_mel < SUBSAMPLING:
            return [], np.zeros((0, MAX_SPEAKERS), dtype=np.float32)
        # Добиваем до кратного 8 кадрами ТИШИНЫ (лог-мел нулевого звука): тогда выход ровно
        # ложится на кадры энкодера, и вероятности для памяти не съезжают на кадр
        pad = (-n_mel) % SUBSAMPLING
        if pad:
            feats = np.concatenate([feats, np.full((pad, N_MELS), math.log(LOG_GUARD), np.float32)])
        enc = feats.shape[0] // SUBSAMPLING

        with self._lock:
            cached = self._mem.embeds()
            n_cached = cached.shape[1]
            mask = np.ones((1, n_cached + enc), dtype=np.int64)
            t0 = time.perf_counter()
            logits, chunk_embeds, silence = self._sess.run(
                None,
                {"input_features": feats[None, ...],
                 "cached_embeds": cached,
                 "attention_mask": mask},
            )
            self.last_ms = (time.perf_counter() - t0) * 1000.0
            self.calls += 1
            probs = 1.0 / (1.0 + np.exp(-logits[0]))                       # [мел-кадры всего входа, 8]
            enc_probs = probs[:(n_cached + enc) * SUBSAMPLING].reshape(n_cached + enc, SUBSAMPLING, -1).mean(axis=1)
            self._mem.update(chunk_embeds[0], enc_probs, silence)

        # Для подписи — только кадры этой реплики, без памяти и без добивки тишиной
        start = n_cached * SUBSAMPLING
        active = probs[start:start + n_mel]
        share = (active > self.threshold).mean(axis=0)     # доля кадров, где голос активен
        order = [int(i) for i in np.argsort(-share) if share[i] > 0.05]
        return order, active
