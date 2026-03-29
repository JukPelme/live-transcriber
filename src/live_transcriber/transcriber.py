"""Транскрибация аудио через faster-whisper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class TranscriptionResult:
    """Результат транскрибации одного сегмента."""
    text: str
    language: str
    start_time: float
    end_time: float
    # Уверенность модели (среднее по словам)
    confidence: float = 0.0


class WhisperTranscriber:
    """Обёртка над faster-whisper для транскрибации аудио-сегментов."""

    def __init__(self, model_name: str = "large-v3", device: str = "cuda",
                 compute_type: str = "float16", language: str = "ru",
                 beam_size: int = 5):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self._model = None

    def load(self) -> None:
        """Загружает модель (отложенная инициализация)."""
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000,
                   start_time: float = 0.0, end_time: float = 0.0) -> Optional[TranscriptionResult]:
        """Транскрибирует аудио-сегмент.

        Args:
            audio: float32 массив нормализованного аудио
            sample_rate: частота дискретизации
            start_time: время начала сегмента в сессии
            end_time: время конца сегмента

        Returns:
            TranscriptionResult или None если текст пустой.
        """
        if self._model is None:
            self.load()

        lang = self.language if self.language != "auto" else None

        segments, info = self._model.transcribe(
            audio,
            language=lang,
            beam_size=self.beam_size,
            vad_filter=False,  # VAD уже применён
            without_timestamps=True,
        )

        texts = []
        total_prob = 0.0
        count = 0
        for seg in segments:
            text = seg.text.strip()
            if text:
                texts.append(text)
                total_prob += seg.avg_logprob
                count += 1

        full_text = " ".join(texts).strip()
        if not full_text:
            return None

        avg_confidence = (total_prob / count) if count > 0 else 0.0

        return TranscriptionResult(
            text=full_text,
            language=info.language if info.language else (self.language or "unknown"),
            start_time=start_time,
            end_time=end_time,
            confidence=avg_confidence,
        )
