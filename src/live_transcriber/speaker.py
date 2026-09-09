"""Отпечаток голоса: «это стример или кто-то другой (бот-озвучка чата, гость)?»

Модель: WeSpeaker ResNet34-LM (VoxCeleb), ONNX 26 МБ, вход fbank [1, T, 80], выход вектор 256.
Признаки считаем сами на numpy (kaldi-подобный fbank), чтобы не зависеть от torchaudio:
одинаковый код на регистрации голоса и на проверке — значит, сравнение честное.

Зачем: на стримах бот озвучивает чат синтетическим голосом. Разделить по источнику нельзя
(один поток из браузера), а по голосу — можно: синтетика далеко от живого голоса.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

MODEL_URL = "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx"
MODEL_FILE = "voxceleb_resnet34_LM.onnx"
EMB_DIM = 256


# ------------------------------------------------------------------ fbank
def _mel(f: np.ndarray) -> np.ndarray:
    return 1127.0 * np.log1p(f / 700.0)


def _inv_mel(m: np.ndarray) -> np.ndarray:
    return 700.0 * (np.expm1(m / 1127.0))


class Fbank:
    """Log-mel filterbank в духе kaldi: 25 мс Hamming, 10 мс шаг, preemphasis 0.97, 80 мел, без dither."""

    def __init__(self, sample_rate: int = 16000, n_mels: int = 80,
                 frame_ms: float = 25.0, shift_ms: float = 10.0, preemph: float = 0.97):
        self.sr = sample_rate
        self.win = int(sample_rate * frame_ms / 1000)
        self.hop = int(sample_rate * shift_ms / 1000)
        self.n_fft = 1 << (self.win - 1).bit_length()  # 512 при 16 кГц
        self.preemph = preemph
        self.window = np.hamming(self.win).astype(np.float32)
        # Мел-банк
        n_bins = self.n_fft // 2 + 1
        low, high = _mel(np.array(20.0)), _mel(np.array(sample_rate / 2.0))
        pts = _inv_mel(np.linspace(low, high, n_mels + 2))
        bins = np.floor((self.n_fft + 1) * pts / sample_rate).astype(int)
        fb = np.zeros((n_mels, n_bins), dtype=np.float32)
        for m in range(1, n_mels + 1):
            l, c, r = bins[m - 1], bins[m], bins[m + 1]
            if c == l:
                c = l + 1
            if r == c:
                r = c + 1
            fb[m - 1, l:c] = (np.arange(l, c) - l) / (c - l)
            fb[m - 1, c:r] = (r - np.arange(c, r)) / (r - c)
        self.fb = fb

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32) * 32768.0  # kaldi работает в int16-масштабе
        if len(x) < self.win:
            x = np.pad(x, (0, self.win - len(x)))
        n_frames = 1 + (len(x) - self.win) // self.hop
        idx = np.arange(self.win)[None, :] + self.hop * np.arange(n_frames)[:, None]
        frames = x[idx]
        # kaldi: снять DC, затем preemphasis внутри кадра
        frames = frames - frames.mean(axis=1, keepdims=True)
        frames[:, 1:] -= self.preemph * frames[:, :-1]
        frames[:, 0] *= (1 - self.preemph)
        frames *= self.window
        spec = np.abs(np.fft.rfft(frames, n=self.n_fft, axis=1)) ** 2
        mel = spec @ self.fb.T
        feats = np.log(np.maximum(mel, 1e-10)).astype(np.float32)
        feats -= feats.mean(axis=0, keepdims=True)  # CMN
        return feats


# ------------------------------------------------------------- embedder
MAX_EMBED_SECONDS = 8.0  # длиннее — только время; вектор от 8 с уже стабилен


def _kaldi_fbank_available() -> bool:
    try:
        import torchaudio  # noqa: F401
        import torchaudio.compliance.kaldi  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


class SpeakerEmbedder:
    """Считает вектор голоса сегмента. Ленивая загрузка ONNX, потокобезопасно.

    Признаки: kaldi-fbank из torchaudio (на нём училась модель), если torchaudio есть;
    иначе numpy-реализация (совпадение векторов ~0.95). Тип пишется в профиль —
    регистрация и проверка должны считаться одинаково.
    """

    def __init__(self, model_dir: str | Path = "models", sample_rate: int = 16000,
                 features: str = "auto"):
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / MODEL_FILE
        self.sr = sample_rate
        self.fbank = Fbank(sample_rate=sample_rate)
        if features == "auto":
            features = "kaldi" if _kaldi_fbank_available() else "numpy"
        self.features = features
        self._sess = None
        self._lock = threading.Lock()

    def _feats(self, audio: np.ndarray) -> np.ndarray:
        if self.features == "kaldi":
            import torch
            import torchaudio
            w = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None, :] * 32768.0
            f = torchaudio.compliance.kaldi.fbank(
                w, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                sample_frequency=self.sr, window_type="hamming", use_energy=False)
            f = f - f.mean(0, keepdim=True)
            return f.numpy()[None, :, :]
        return self.fbank(audio)[None, :, :]

    def load(self) -> None:
        import onnxruntime as ort

        self.model_dir.mkdir(parents=True, exist_ok=True)
        if not self.model_path.exists():
            tmp = self.model_path.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, tmp)
            os.replace(tmp, self.model_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        providers = ["CPUExecutionProvider"]  # 26 МБ, на CPU ~20-40 мс на сегмент — GPU не нужен
        self._sess = ort.InferenceSession(str(self.model_path), so, providers=providers)

    def embed(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """Вектор (256,) единичной длины или None, если сегмент слишком короткий (<0.5 с)."""
        if self._sess is None:
            self.load()
        if len(audio) < self.sr // 2:
            return None
        audio = audio[: int(MAX_EMBED_SECONDS * self.sr)]
        feats = self._feats(audio)
        with self._lock:
            emb = self._sess.run(["embs"], {"feats": feats})[0][0]
        n = np.linalg.norm(emb)
        return (emb / n).astype(np.float32) if n > 0 else None


# ------------------------------------------------------------- profiles
class VoiceProfile:
    """Отпечаток стримера: усреднённый вектор по нескольким кускам + порог."""

    def __init__(self, name: str, embedding: np.ndarray, threshold: float = 0.40, n_samples: int = 1,
                 features: str = "numpy"):
        self.name = name
        self.embedding = embedding / max(np.linalg.norm(embedding), 1e-9)
        self.threshold = threshold
        self.n_samples = n_samples
        self.features = features

    def similarity(self, emb: np.ndarray) -> float:
        return float(np.dot(self.embedding, emb))

    def similarity_windows(self, embedder: "SpeakerEmbedder", audio: np.ndarray,
                           win_s: float = 2.5, hop_s: float = 1.0) -> float:
        """Максимум похожести по скользящим окнам: сегмент из VAD часто смешанный (стример + бот + игра),
        а нам важно «есть ли в нём стример вообще». Короткий сегмент — одно окно."""
        sr = embedder.sr
        n, h = int(win_s * sr), int(hop_s * sr)
        if len(audio) <= n + h:
            e = embedder.embed(audio)
            return self.similarity(e) if e is not None else 0.0
        best = 0.0
        for i in range(0, len(audio) - n + 1, h):
            e = embedder.embed(audio[i:i + n])
            if e is not None:
                best = max(best, self.similarity(e))
        return best

    def trim(self, embedder: "SpeakerEmbedder", audio: np.ndarray, threshold: Optional[float] = None,
             win_s: float = 1.5, hop_s: float = 0.5, pad_s: float = 0.25):
        """Вырезает из сегмента куски чужого голоса.

        Скользящие окна win_s с шагом hop_s: похожесть каждого окна с профилем. Оставляем диапазон
        от первого до последнего «своего» окна (с запасом pad_s). Так «бот 3 с + ответ стримера 2 с»
        превращается в ответ стримера, а не выбрасывается целиком.
        Возвращает (audio, start_offset_s, end_offset_s, max_sim). audio=None — своего голоса нет.
        """
        thr = self.threshold if threshold is None else threshold
        sr = embedder.sr
        n, h = int(win_s * sr), int(hop_s * sr)
        if len(audio) <= n + h:
            e = embedder.embed(audio)
            sim = self.similarity(e) if e is not None else 0.0
            return (audio if sim >= thr else None), 0.0, len(audio) / sr, sim
        sims = []
        for i in range(0, len(audio) - n + 1, h):
            e = embedder.embed(audio[i:i + n])
            sims.append((i, self.similarity(e) if e is not None else 0.0))
        good = [i for i, v in sims if v >= thr]
        mx = max(v for _, v in sims) if sims else 0.0
        if not good:
            return None, 0.0, len(audio) / sr, mx
        a = max(0, good[0] - int(pad_s * sr))
        b = min(len(audio), good[-1] + n + int(pad_s * sr))
        return audio[a:b], a / sr, b / sr, mx

    def is_speaker(self, emb: Optional[np.ndarray]) -> bool:
        return emb is not None and self.similarity(emb) >= self.threshold

    # --- файл
    def save(self, path: str | Path) -> None:
        data = {"name": self.name, "threshold": self.threshold, "n_samples": self.n_samples,
                "features": self.features, "embedding": [float(x) for x in self.embedding]}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "VoiceProfile":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["name"], np.asarray(d["embedding"], dtype=np.float32),
                   float(d.get("threshold", 0.40)), int(d.get("n_samples", 1)), d.get("features", "numpy"))


class VoiceEnroller:
    """Собирает отпечаток из речи: копит сегменты, усредняет векторы. Нужно ~20 с речи (4+ сегментов)."""

    def __init__(self, embedder: SpeakerEmbedder, min_seconds: float = 20.0):
        self.embedder = embedder
        self.min_seconds = min_seconds
        self._embs: list[np.ndarray] = []
        self._seconds = 0.0

    @property
    def seconds(self) -> float:
        return self._seconds

    @property
    def done(self) -> bool:
        return self._seconds >= self.min_seconds and len(self._embs) >= 3

    def add(self, audio: np.ndarray, sample_rate: int = 16000) -> None:
        emb = self.embedder.embed(audio)
        if emb is not None:
            self._embs.append(emb)
            self._seconds += len(audio) / sample_rate

    def build(self, name: str, threshold: float = 0.40) -> Optional[VoiceProfile]:
        if not self._embs:
            return None
        mean = np.mean(np.stack(self._embs), axis=0)
        return VoiceProfile(name, mean, threshold, n_samples=len(self._embs), features=self.embedder.features)
