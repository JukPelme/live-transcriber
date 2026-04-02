"""Детекция смены спикера по pitch (F0) и energy.

Без нейросетей — только numpy. Работает на loopback-аудио.
Не идентифицирует КТО говорит, а детектит СМЕНУ говорящего.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SpeakerProfile:
    """Профиль голоса спикера (скользящая статистика)."""
    median_pitch: float  # Hz
    median_energy: float  # RMS
    segment_count: int = 0
    _ema_alpha: float = 0.15

    def update(self, pitch: float, energy: float) -> None:
        self.segment_count += 1
        a = self._ema_alpha
        self.median_pitch = a * pitch + (1 - a) * self.median_pitch
        self.median_energy = a * energy + (1 - a) * self.median_energy

    def pitch_distance(self, pitch: float) -> float:
        if self.median_pitch < 1:
            return 1.0
        return abs(pitch - self.median_pitch) / self.median_pitch

    def energy_distance(self, energy: float) -> float:
        if self.median_energy < 1e-6:
            return 1.0
        return abs(energy - self.median_energy) / self.median_energy


class SpeakerChangeDetector:
    """Детектор смены спикера на основе pitch и energy.

    Алгоритм:
    1. Для каждого сегмента считает median F0 (autocorrelation) и RMS energy
    2. Сравнивает с профилями известных спикеров
    3. Если pitch_distance < threshold — тот же спикер, обновляем профиль
    4. Иначе — смена спикера (новый или возврат к известному)
    """

    def __init__(
        self,
        pitch_threshold: float = 0.40,
        energy_weight: float = 0.3,
        max_speakers: int = 10,
        memory_s: float = 300.0,
    ):
        self.pitch_threshold = pitch_threshold
        self.energy_weight = energy_weight
        self.max_speakers = max_speakers
        self.memory_s = memory_s

        self._profiles: dict[int, SpeakerProfile] = {}
        self._last_seen: dict[int, float] = {}
        self._next_id = 1
        self._current_speaker: Optional[int] = None
        # Буфер подтверждения: нужно 2 несовпадения подряд для нового спикера
        self._mismatch_count: int = 0
        self._mismatch_pitches: list[float] = []
        self._mismatch_energies: list[float] = []

    def identify(
        self, audio: np.ndarray, sample_rate: int = 16000, timestamp: float = 0.0
    ) -> str:
        """Определяет спикера для аудио-сегмента.

        Returns:
            Номер спикера: "1", "2", ...
        """
        pitch = self._estimate_pitch(audio, sample_rate)
        energy = self._rms_energy(audio)

        # Слишком тихо или pitch не определился — оставляем текущего
        if pitch < 50 or energy < 0.001:
            if self._current_speaker is not None:
                return str(self._current_speaker)
            return "1"

        self._cleanup_old(timestamp)

        # Первый спикер
        if not self._profiles:
            return self._create_speaker(pitch, energy, timestamp)

        # Ищем ближайший профиль
        best_id = None
        best_dist = float("inf")

        for sid, profile in self._profiles.items():
            pd = profile.pitch_distance(pitch)
            ed = profile.energy_distance(energy)
            dist = pd + self.energy_weight * ed
            # Sticky bias: текущий спикер получает бонус 30% к расстоянию
            # Переключаемся только если другой ЯВНО ближе
            if sid == self._current_speaker:
                dist *= 0.7
            if dist < best_dist:
                best_dist = dist
                best_id = sid

        # Совпадает с известным
        if best_dist < self.pitch_threshold and best_id is not None:
            self._profiles[best_id].update(pitch, energy)
            self._last_seen[best_id] = timestamp
            self._current_speaker = best_id
            self._mismatch_count = 0
            self._mismatch_pitches.clear()
            self._mismatch_energies.clear()
            return str(best_id)

        # Не совпадает — копим подтверждение
        self._mismatch_count += 1
        self._mismatch_pitches.append(pitch)
        self._mismatch_energies.append(energy)

        # Нужно 2+ несовпадения подряд для нового спикера
        if self._mismatch_count < 3:
            # Пока не подтвердилось — возвращаем ближайшего
            if best_id is not None:
                return str(best_id)

        # Лимит спикеров — ближайший
        if len(self._profiles) >= self.max_speakers and best_id is not None:
            self._mismatch_count = 0
            self._mismatch_pitches.clear()
            self._mismatch_energies.clear()
            return str(best_id)

        # Усредняем буферные данные
        avg_pitch = sum(self._mismatch_pitches) / len(self._mismatch_pitches)
        avg_energy = sum(self._mismatch_energies) / len(self._mismatch_energies)
        self._mismatch_count = 0
        self._mismatch_pitches.clear()
        self._mismatch_energies.clear()

        # Защита от дубликатов: если новый pitch слишком близок
        # к существующему спикеру — это та же персона с изменённой интонацией
        for sid, profile in self._profiles.items():
            if profile.pitch_distance(avg_pitch) < 0.25:
                profile.update(avg_pitch, avg_energy)
                self._last_seen[sid] = timestamp
                self._current_speaker = sid
                return str(sid)

        return self._create_speaker(avg_pitch, avg_energy, timestamp)

    def reset(self) -> None:
        self._profiles.clear()
        self._last_seen.clear()
        self._next_id = 1
        self._current_speaker = None
        self._mismatch_count = 0
        self._mismatch_pitches.clear()
        self._mismatch_energies.clear()

    def _create_speaker(self, pitch: float, energy: float, timestamp: float) -> str:
        sid = self._next_id
        self._next_id += 1
        self._profiles[sid] = SpeakerProfile(
            median_pitch=pitch, median_energy=energy, segment_count=1
        )
        self._last_seen[sid] = timestamp
        self._current_speaker = sid
        return str(sid)

    def _cleanup_old(self, now: float) -> None:
        if self.memory_s <= 0:
            return
        expired = [
            sid for sid, ts in self._last_seen.items() if now - ts > self.memory_s
        ]
        for sid in expired:
            del self._profiles[sid]
            del self._last_seen[sid]

    @staticmethod
    def _estimate_pitch(audio: np.ndarray, sample_rate: int) -> float:
        """Оценка F0 через autocorrelation. Возвращает Hz или 0."""
        sig = audio.astype(np.float64)
        sig = sig - sig.mean()
        if np.max(np.abs(sig)) < 1e-6:
            return 0.0

        # 80-400 Hz (мужские и женские голоса)
        min_lag = sample_rate // 400
        max_lag = sample_rate // 80

        if len(sig) < max_lag * 2:
            return 0.0

        # Центральный участок, максимум 1 сек
        n = len(sig)
        mid = n // 2
        window_size = min(n, sample_rate)
        start = max(0, mid - window_size // 2)
        end = min(n, mid + window_size // 2)
        sig_window = sig[start:end]

        hann = np.hanning(len(sig_window))
        sig_window = sig_window * hann

        # Normalized autocorrelation
        corr = np.correlate(sig_window, sig_window, mode="full")
        corr = corr[len(corr) // 2:]

        if len(corr) <= max_lag:
            return 0.0

        corr = corr / (corr[0] + 1e-10)

        # Пики в диапазоне
        search = corr[min_lag:max_lag + 1]
        if len(search) < 3:
            return 0.0

        peaks = []
        for i in range(1, len(search) - 1):
            if search[i] > search[i - 1] and search[i] > search[i + 1]:
                peaks.append((i + min_lag, search[i]))

        if not peaks:
            return 0.0

        best_lag, best_corr = max(peaks, key=lambda x: x[1])

        if best_corr < 0.25:
            return 0.0

        return sample_rate / best_lag

    @staticmethod
    def _rms_energy(audio: np.ndarray) -> float:
        return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
