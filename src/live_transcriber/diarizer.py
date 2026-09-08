"""Гибридная диаризация: source monitor + pitch/energy change detection.

Вместо нейронных эмбеддингов (pyannote) используем:
1. source_monitor — какое приложение воспроизводит звук (Discord, Chrome, ...)
2. speaker_detector — смена спикера по pitch/energy внутри источника

Итоговый формат: "Discord:1", "Chrome:1", "Unknown:2"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .speaker_detector import SpeakerChangeDetector
from .source_monitor import SourceMonitor


@dataclass
class SpeakerSegment:
    """Сегмент с присвоенным спикером."""
    text: str
    speaker: str          # "Discord:1", "Chrome:1", ...
    start_time: float
    end_time: float
    language: str = ""
    confidence: float = 0.0
    source: str = ""
    translation: str = ""  # перевод text (пусто, если перевод выключен)


class HybridDiarizer:
    """Гибридная диаризация: source label + pitch-based speaker detection.

    Для каждого источника (приложения) ведётся отдельный SpeakerChangeDetector.
    Это позволяет корректно разделять спикеров внутри Discord
    и не смешивать их с аудио из браузера.
    """

    def __init__(
        self,
        source_monitor: Optional[SourceMonitor] = None,
        pitch_threshold: float = 0.30,
        energy_weight: float = 0.2,
        centroid_weight: float = 0.5,
        max_speakers: int = 10,
        memory_s: float = 300.0,
    ):
        self._source_monitor = source_monitor
        self._pitch_threshold = pitch_threshold
        self._energy_weight = energy_weight
        self._centroid_weight = centroid_weight
        self._max_speakers = max_speakers
        self._memory_s = memory_s

        # Отдельный детектор для каждого источника
        self._detectors: dict[str, SpeakerChangeDetector] = {}
        self._speaker_count = 0

    def load(self) -> None:
        """Совместимость с интерфейсом — ничего загружать не нужно."""
        pass

    def identify(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        source: str = "",
        timestamp: float = 0.0,
    ) -> str:
        """Определяет спикера для аудио-сегмента.

        Args:
            audio: float32 массив
            sample_rate: частота дискретизации
            source: метка источника от source_monitor ("Discord", "Chrome", ...)
            timestamp: время сегмента (для cleanup старых профилей)

        Returns:
            ID спикера: "Discord:1", "Chrome:1", "Unknown:2"
        """
        # Определяем источник
        if not source and self._source_monitor:
            source = self._source_monitor.get_active_source_label()
        if not source:
            source = "Unknown"

        # Получаем или создаём детектор для этого источника
        detector = self._get_detector(source)

        # Определяем спикера внутри источника
        speaker_num = detector.identify(audio, sample_rate, timestamp)

        return f"{source}:{speaker_num}"

    @property
    def speaker_count(self) -> int:
        total = 0
        for det in self._detectors.values():
            total += len(det._profiles)
        return total

    def reset(self) -> None:
        """Сбрасывает все детекторы."""
        for det in self._detectors.values():
            det.reset()
        self._detectors.clear()

    def _get_detector(self, source: str) -> SpeakerChangeDetector:
        if source not in self._detectors:
            self._detectors[source] = SpeakerChangeDetector(
                pitch_threshold=self._pitch_threshold,
                energy_weight=self._energy_weight,
                centroid_weight=self._centroid_weight,
                max_speakers=self._max_speakers,
                memory_s=self._memory_s,
            )
        return self._detectors[source]
