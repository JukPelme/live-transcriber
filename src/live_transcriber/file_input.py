"""Эмуляция аудио-потока из WAV/MP3 файла — для отладки без микрофона."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Callable

import numpy as np


def load_audio(path: str, sample_rate: int = 16000) -> np.ndarray:
    """Загружает аудио из файла, конвертирует в mono float32 с нужным sample rate."""
    import torchaudio

    waveform, sr = torchaudio.load(path)

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(sr, sample_rate)
        waveform = resampler(waveform)

    return waveform.squeeze().numpy()


class FileAudioSource:
    """Подаёт аудио из файла фреймами, имитируя realtime-поток.

    Заменяет AudioCapture для отладки:
    - Нарезает файл на блоки (block_ms)
    - Отдаёт через callback с паузами (realtime) или без (fast mode)
    """

    def __init__(self, file_path: str, sample_rate: int = 16000,
                 block_ms: int = 30, realtime: bool = False,
                 on_audio: Optional[Callable[[np.ndarray], None]] = None):
        self.file_path = file_path
        self.sample_rate = sample_rate
        self.block_size = int(sample_rate * block_ms / 1000)
        self.block_ms = block_ms
        self.realtime = realtime
        self.on_audio = on_audio
        self._audio: Optional[np.ndarray] = None

    def load(self) -> float:
        """Загружает файл, возвращает длительность в секундах."""
        self._audio = load_audio(self.file_path, self.sample_rate)
        return len(self._audio) / self.sample_rate

    def stream(self) -> None:
        """Подаёт аудио фреймами через on_audio callback."""
        if self._audio is None:
            self.load()

        total = len(self._audio)
        offset = 0
        delay = self.block_ms / 1000.0 if self.realtime else 0

        while offset < total:
            end = min(offset + self.block_size, total)
            frame = self._audio[offset:end]

            # Паддинг последнего фрейма если нужно
            if len(frame) < self.block_size:
                padded = np.zeros(self.block_size, dtype=np.float32)
                padded[:len(frame)] = frame
                frame = padded

            if self.on_audio:
                self.on_audio(frame)

            offset = end

            if self.realtime and delay > 0:
                time.sleep(delay)
