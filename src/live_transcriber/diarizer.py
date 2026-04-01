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
    source: str = ""            # "Discord", "Chrome", ...
    embedding: Optional[np.ndarray] = None


class OnlineDiarizer:
    """Онлайн-диаризация: извлекает эмбеддинг спикера и сопоставляет с кластерами.

    Улучшенный алгоритм:
    1. Извлекает эмбеддинг через pyannote/embedding
    2. Короткие сегменты (<1.5с) — присваивает ближайшему спикеру без создания нового
    3. Новый спикер создаётся только если 2+ сегмента подряд не совпали (буфер подтверждения)
    4. Центроид обновляется EMA с нормализацией
    """

    # Минимальная длина аудио (сек) для надёжного эмбеддинга
    MIN_RELIABLE_DURATION = 1.5

    def __init__(self, embedding_model: str = "pyannote/embedding",
                 hf_token: Optional[str] = None,
                 similarity_threshold: float = 0.70,
                 max_speakers: int = 10,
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
        # Буфер подтверждения нового спикера
        self._pending_embeddings: list[np.ndarray] = []
        self._pending_threshold = 2  # нужно 2 несовпадения подряд для нового спикера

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
        """Определяет спикера для аудио-сегмента."""
        if self._model is None:
            self.load()

        duration = len(audio) / sample_rate
        embedding = self._extract_embedding(audio, sample_rate)
        if embedding is None:
            return self._fallback_speaker()

        # Первый спикер — создаём сразу
        if not self._centroids:
            self._pending_embeddings.clear()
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

        # Совпадает с существующим спикером
        if best_sim >= self.similarity_threshold:
            self._pending_embeddings.clear()
            speaker_id = ids[best_idx]
            self._update_centroid(speaker_id, embedding)
            return speaker_id

        # Не совпадает. Короткий сегмент — не доверяем, присваиваем ближайшего
        if duration < self.MIN_RELIABLE_DURATION:
            return ids[best_idx]

        # Длинный сегмент, не совпадает — добавляем в буфер подтверждения
        self._pending_embeddings.append(embedding)

        # Если набралось достаточно несовпадений подряд — создаём нового спикера
        if len(self._pending_embeddings) >= self._pending_threshold:
            # Усредняем буферные эмбеддинги для более стабильного центроида
            avg_embedding = np.mean(self._pending_embeddings, axis=0)
            norm = np.linalg.norm(avg_embedding)
            if norm > 0:
                avg_embedding /= norm
            self._pending_embeddings.clear()

            # Проверка лимита спикеров
            if self.max_speakers > 0 and len(self._centroids) >= self.max_speakers:
                return ids[best_idx]

            return self._create_speaker(avg_embedding)

        # Пока недостаточно подтверждений — присваиваем ближайшего
        return ids[best_idx]

    def assign_windowed(self, audio: np.ndarray, sample_rate: int = 16000,
                        window_s: float = 2.5, hop_s: float = 2.0) -> list[tuple[float, float, str]]:
        """Присваивает спикеров по окнам БЕЗ создания новых.

        Используется для длинных сегментов где могут быть несколько спикеров.
        Новые спикеры НЕ создаются — только матчинг с существующими центроидами.

        Returns:
            Список (start_sec, end_sec, speaker_id)
        """
        if self._model is None:
            self.load()

        duration = len(audio) / sample_rate

        # Нет известных спикеров — обычная идентификация
        if len(self._centroids) < 2:
            speaker = self.identify(audio, sample_rate)
            return [(0.0, duration, speaker)]

        # Для коротких — обычная
        if duration <= window_s * 1.5:
            speaker = self.identify(audio, sample_rate)
            return [(0.0, duration, speaker)]

        window_samples = int(window_s * sample_rate)
        hop_samples = int(hop_s * sample_rate)
        results = []

        centroids = []
        ids = []
        for sid, (centroid, _) in self._centroids.items():
            centroids.append(centroid)
            ids.append(sid)
        centroids_matrix = np.stack(centroids)

        pos = 0
        while pos + window_samples <= len(audio):
            window = audio[pos:pos + window_samples]
            start_sec = pos / sample_rate
            end_sec = (pos + window_samples) / sample_rate

            embedding = self._extract_embedding(window, sample_rate)
            if embedding is not None:
                # Только матчинг — берём ближайшего из существующих
                sims = cosine_similarity(embedding.reshape(1, -1), centroids_matrix)[0]
                best_idx = int(np.argmax(sims))
                speaker_id = ids[best_idx]
                # Обновляем центроид только если хорошее совпадение
                if sims[best_idx] >= self.similarity_threshold:
                    self._update_centroid(speaker_id, embedding)
                results.append((start_sec, end_sec, speaker_id))

            pos += hop_samples

        # Последнее окно
        if pos < len(audio) and len(audio) - pos >= sample_rate:
            window = audio[pos:]
            start_sec = pos / sample_rate
            end_sec = len(audio) / sample_rate
            embedding = self._extract_embedding(window, sample_rate)
            if embedding is not None:
                sims = cosine_similarity(embedding.reshape(1, -1), centroids_matrix)[0]
                best_idx = int(np.argmax(sims))
                results.append((start_sec, end_sec, ids[best_idx]))

        if not results:
            speaker = self._fallback_speaker()
            return [(0.0, duration, speaker)]

        # Сглаживание одиночных всплесков
        if len(results) > 2:
            for i in range(1, len(results) - 1):
                prev_spk = results[i - 1][2]
                curr_spk = results[i][2]
                next_spk = results[i + 1][2]
                if curr_spk != prev_spk and prev_spk == next_spk:
                    results[i] = (results[i][0], results[i][1], prev_spk)

        return results

    def _extract_embedding(self, audio: np.ndarray, sample_rate: int) -> Optional[np.ndarray]:
        """Извлекает эмбеддинг через pyannote."""
        try:
            waveform = torch.from_numpy(audio).float().unsqueeze(0)  # (1, samples)
            inp = {"waveform": waveform, "sample_rate": sample_rate}
            emb = self._model(inp)
            return emb.reshape(-1)  # numpy array
        except Exception:
            return None

    def _create_speaker(self, embedding: np.ndarray) -> str:
        """Создаёт нового спикера."""
        speaker_id = f"SPEAKER_{self._next_id:02d}"
        self._next_id += 1
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        self._centroids[speaker_id] = (embedding.copy(), 1)
        return speaker_id

    def _update_centroid(self, speaker_id: str, embedding: np.ndarray) -> None:
        """Обновляет центроид спикера скользящим средним."""
        centroid, count = self._centroids[speaker_id]
        new_count = count + 1
        # EMA с ограничением — старые сегменты весят больше (стабильность)
        alpha = min(1.0 / new_count, 0.2)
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
        self._pending_embeddings.clear()

    @property
    def speaker_count(self) -> int:
        return len(self._centroids)
