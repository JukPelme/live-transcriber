"""Voice Activity Detection на базе Silero VAD."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch


@dataclass
class SpeechSegment:
    """Сегмент речи с таймстемпами."""
    audio: np.ndarray
    start_time: float  # секунды от начала сессии
    end_time: float
    sample_rate: int = 16000


class SileroVAD:
    """Потоковый VAD на Silero.

    Принимает аудио-фреймы, детектит речь, собирает сегменты.
    Когда обнаруживается пауза >= silence_s — возвращает готовый сегмент.
    """

    def __init__(self, threshold: float = 0.5, min_speech_s: float = 0.3,
                 silence_s: float = 0.6, max_speech_s: float = 3.0,
                 sample_rate: int = 16000):
        self.threshold = threshold
        self.min_speech_s = min_speech_s
        self.silence_s = silence_s
        self.max_speech_s = max_speech_s
        self.sample_rate = sample_rate

        # Загрузка модели Silero VAD
        self._model, self._utils = torch.hub.load(
            "snakers4/silero-vad", "silero_vad",
            trust_repo=True, onnx=False
        )
        self._model.eval()

        # Состояние
        self._speech_buffer: list[np.ndarray] = []
        self._speech_start: Optional[float] = None
        self._silence_samples: int = 0
        self._total_samples: int = 0

    def reset(self) -> None:
        """Сброс состояния VAD (между сессиями)."""
        self._speech_buffer.clear()
        self._speech_start = None
        self._silence_samples = 0
        self._total_samples = 0
        self._model.reset_states()

    def process_frame(self, frame: np.ndarray) -> Optional[SpeechSegment]:
        """Обрабатывает один фрейм аудио.

        Args:
            frame: float32 массив (block_size,)

        Returns:
            SpeechSegment если сегмент завершён, иначе None.
        """
        current_time = self._total_samples / self.sample_rate
        self._total_samples += len(frame)

        # Silero VAD принимает фреймы 512 или 256 сэмплов при 16kHz
        # Если фрейм другого размера — разбиваем
        segments = self._split_for_vad(frame)

        for chunk in segments:
            tensor = torch.from_numpy(chunk).float()
            prob = self._model(tensor, self.sample_rate).item()

            if prob >= self.threshold:
                # Речь
                if self._speech_start is None:
                    self._speech_start = current_time
                self._speech_buffer.append(chunk)
                self._silence_samples = 0

                # Принудительное завершение длинного сегмента
                if self.max_speech_s > 0:
                    speech_duration = sum(len(b) for b in self._speech_buffer) / self.sample_rate
                    if speech_duration >= self.max_speech_s:
                        segment = self._finalize_segment()
                        if segment is not None:
                            return segment
            else:
                # Тишина
                if self._speech_start is not None:
                    self._speech_buffer.append(chunk)
                    self._silence_samples += len(chunk)

                    if self._silence_samples / self.sample_rate >= self.silence_s:
                        # Пауза достаточно длинная — сегмент готов
                        segment = self._finalize_segment()
                        if segment is not None:
                            return segment

            current_time += len(chunk) / self.sample_rate

        return None

    def flush(self) -> Optional[SpeechSegment]:
        """Завершает текущий сегмент принудительно (конец сессии)."""
        if self._speech_buffer and self._speech_start is not None:
            return self._finalize_segment()
        return None

    def _finalize_segment(self) -> Optional[SpeechSegment]:
        """Собирает буфер в SpeechSegment и сбрасывает состояние."""
        if not self._speech_buffer:
            return None

        audio = np.concatenate(self._speech_buffer)
        duration = len(audio) / self.sample_rate

        # Отрезаем trailing silence
        trim_samples = self._silence_samples
        if trim_samples > 0 and trim_samples < len(audio):
            audio = audio[:-trim_samples]

        start = self._speech_start
        end = start + len(audio) / self.sample_rate

        # Сброс
        self._speech_buffer.clear()
        self._speech_start = None
        self._silence_samples = 0
        self._model.reset_states()

        # Фильтр коротких сегментов
        if len(audio) / self.sample_rate < self.min_speech_s:
            return None

        return SpeechSegment(
            audio=audio,
            start_time=start,
            end_time=end,
            sample_rate=self.sample_rate,
        )

    def _split_for_vad(self, frame: np.ndarray) -> list[np.ndarray]:
        """Разбивает фрейм на чанки по 512 сэмплов для Silero."""
        chunk_size = 512
        chunks = []
        for i in range(0, len(frame), chunk_size):
            chunk = frame[i:i + chunk_size]
            if len(chunk) == chunk_size:
                chunks.append(chunk)
            else:
                # Паддинг последнего чанка
                padded = np.zeros(chunk_size, dtype=np.float32)
                padded[:len(chunk)] = chunk
                chunks.append(padded)
        return chunks
