"""Online speaker diarization — pyannote embeddings + incremental clustering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class SpeakerSegment:
    """Сегмент с присвоенным спикером."""
    text: str
    speaker: str          # "SPEAKER_01", "SPEAKER_02", ...
    start_time: float
    end_time: float
    language: str = ""
    confidence: float = 0.0
    embedding: Optional[np.ndarray] = None


class OnlineDiarizer:
    """Онлайн-диаризация: извлекает эмбеддинг спикера и сопоставляет с кластерами.

    Алгоритм:
    1. Для каждого аудио-сегмента извлекается эмбеддинг через pyannote/embedding
    2. Эмбеддинг сравнивается с центроидами известных спикеров (cosine similarity)
    3. Если similarity > threshold — присваиваем существующего спикера
    4. Иначе — создаём нового спикера
    5. Центроид обновляется скользящим средним
    """

    def __init__(self, embedding_model: str = "pyannote/embedding",
                 hf_token: Optional[str] = None,
                 similarity_threshold: float = 0.65,
                 max_speakers: int = 0,
                 device: str = "cuda"):
        self.embedding_model_name = embedding_model
        self.hf_token = hf_token
        self.similarity_threshold = similarity_threshold
        self.max_speakers = max_speakers
        self.device = device

        self._model = None
        # Центроиды спикеров: speaker_id -> (centroid, count)
        self._centroids: dict[str, tuple[np.ndarray, int]] = {}
        self._next_id = 1

    def load(self) -> None:
        """Загружает модель эмбеддингов."""
        from pyannote.audio import Model, Inference

        model = Model.from_pretrained(
            self.embedding_model_name,
            use_auth_token=self.hf_token,
        )
        self._model = Inference(
            model,
            window="whole",
            device=torch.device(self.device if torch.cuda.is_available() else "cpu"),
        )

    def identify(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Определяет спикера для аудио-сегмента.

        Args:
            audio: float32 массив
            sample_rate: частота дискретизации

        Returns:
            ID спикера ("SPEAKER_01", ...)
        """
        if self._model is None:
            self.load()

        embedding = self._extract_embedding(audio, sample_rate)
        if embedding is None:
            return self._fallback_speaker()

        return self._match_or_create(embedding)

    def _extract_embedding(self, audio: np.ndarray, sample_rate: int) -> Optional[np.ndarray]:
        """Извлекает эмбеддинг через pyannote."""
        try:
            # pyannote Inference принимает dict {"waveform": tensor, "sample_rate": int}
            waveform = torch.from_numpy(audio).float().unsqueeze(0)  # (1, samples)
            inp = {"waveform": waveform, "sample_rate": sample_rate}
            emb = self._model(inp)
            return emb.reshape(-1)  # numpy array
        except Exception:
            return None

    def _match_or_create(self, embedding: np.ndarray) -> str:
        """Сопоставляет эмбеддинг с существующими спикерами."""
        if not self._centroids:
            return self._create_speaker(embedding)

        # Сравниваем со всеми центроидами
        centroids = []
        ids = []
        for sid, (centroid, _) in self._centroids.items():
            centroids.append(centroid)
            ids.append(sid)

        centroids_matrix = np.stack(centroids)
        sims = cosine_similarity(embedding.reshape(1, -1), centroids_matrix)[0]

        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]

        if best_sim >= self.similarity_threshold:
            speaker_id = ids[best_idx]
            self._update_centroid(speaker_id, embedding)
            return speaker_id

        # Проверка лимита спикеров
        if self.max_speakers > 0 and len(self._centroids) >= self.max_speakers:
            # Принудительно присваиваем ближайшего
            return ids[best_idx]

        return self._create_speaker(embedding)

    def _create_speaker(self, embedding: np.ndarray) -> str:
        """Создаёт нового спикера."""
        speaker_id = f"SPEAKER_{self._next_id:02d}"
        self._next_id += 1
        self._centroids[speaker_id] = (embedding.copy(), 1)
        return speaker_id

    def _update_centroid(self, speaker_id: str, embedding: np.ndarray) -> None:
        """Обновляет центроид спикера скользящим средним."""
        centroid, count = self._centroids[speaker_id]
        new_count = count + 1
        # Экспоненциальное скользящее среднее (с ограничением)
        alpha = min(1.0 / new_count, 0.3)
        new_centroid = centroid * (1 - alpha) + embedding * alpha
        # Нормализация
        norm = np.linalg.norm(new_centroid)
        if norm > 0:
            new_centroid /= norm
        self._centroids[speaker_id] = (new_centroid, new_count)

    def _fallback_speaker(self) -> str:
        """Возвращает последнего спикера или создаёт нового."""
        if self._centroids:
            return list(self._centroids.keys())[-1]
        return self._create_speaker(np.zeros(256))  # dummy

    def reset(self) -> None:
        """Сбрасывает все кластеры (новая сессия)."""
        self._centroids.clear()
        self._next_id = 1

    @property
    def speaker_count(self) -> int:
        return len(self._centroids)
