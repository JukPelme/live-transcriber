"""Детекция смены спикера по pitch (F0), spectral centroid и energy.

Без нейросетей — только numpy. Работает на loopback-аудио.
Использует 3 признака для более надёжного разделения спикеров:
- Pitch (F0) через autocorrelation
- Spectral centroid (яркость голоса)
- RMS energy
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SpeakerProfile:
    """Профиль голоса спикера (скользящая статистика)."""
    median_pitch: float      # Hz
    median_centroid: float   # Hz (spectral centroid)
    median_energy: float     # RMS
    segment_count: int = 0
    _ema_alpha: float = 0.15

    def update(self, pitch: float, centroid: float, energy: float) -> None:
        self.segment_count += 1
        a = self._ema_alpha
        self.median_pitch = a * pitch + (1 - a) * self.median_pitch
        self.median_centroid = a * centroid + (1 - a) * self.median_centroid
        self.median_energy = a * energy + (1 - a) * self.median_energy

    def distance(self, pitch: float, centroid: float, energy: float,
                 centroid_weight: float = 0.5, energy_weight: float = 0.2) -> float:
        """Взвешенное расстояние по всем признакам."""
        pd = abs(pitch - self.median_pitch) / max(self.median_pitch, 1.0)
        cd = abs(centroid - self.median_centroid) / max(self.median_centroid, 1.0)
        ed = abs(energy - self.median_energy) / max(self.median_energy, 1e-6)
        return pd + centroid_weight * cd + energy_weight * ed


class SpeakerChangeDetector:
    """Детектор смены спикера на основе pitch, spectral centroid и energy.

    Алгоритм:
    1. Для каждого сегмента считает pitch, spectral centroid и RMS energy
    2. Сравнивает с профилями известных спикеров (взвешенное расстояние)
    3. Sticky bias: текущий спикер получает бонус при сравнении
    4. Буфер подтверждения: 2 несовпадения подряд для нового спикера
    5. Защита от дубликатов: не создаёт нового если слишком похож на существующего
    """

    def __init__(
        self,
        pitch_threshold: float = 0.30,
        energy_weight: float = 0.2,
        centroid_weight: float = 0.5,
        max_speakers: int = 10,
        memory_s: float = 300.0,
    ):
        self.pitch_threshold = pitch_threshold
        self.energy_weight = energy_weight
        self.centroid_weight = centroid_weight
        self.max_speakers = max_speakers
        self.memory_s = memory_s

        self._profiles: dict[int, SpeakerProfile] = {}
        self._last_seen: dict[int, float] = {}
        self._next_id = 1
        self._current_speaker: Optional[int] = None
        # Буфер подтверждения
        self._mismatch_count: int = 0
        self._mismatch_pitches: list[float] = []
        self._mismatch_centroids: list[float] = []
        self._mismatch_energies: list[float] = []

    def identify(
        self, audio: np.ndarray, sample_rate: int = 16000, timestamp: float = 0.0
    ) -> str:
        """Определяет спикера для аудио-сегмента."""
        pitch = self._estimate_pitch(audio, sample_rate)
        centroid = self._spectral_centroid(audio, sample_rate)
        energy = self._rms_energy(audio)

        # Слишком тихо или pitch не определился — оставляем текущего
        if pitch < 50 or energy < 0.001:
            if self._current_speaker is not None:
                return str(self._current_speaker)
            return "1"

        self._cleanup_old(timestamp)

        # Первый спикер
        if not self._profiles:
            return self._create_speaker(pitch, centroid, energy, timestamp)

        # Ищем ближайший профиль
        best_id = None
        best_dist = float("inf")

        for sid, profile in self._profiles.items():
            dist = profile.distance(pitch, centroid, energy,
                                    self.centroid_weight, self.energy_weight)
            # Sticky bias: текущий спикер получает бонус 15%
            if sid == self._current_speaker:
                dist *= 0.85
            if dist < best_dist:
                best_dist = dist
                best_id = sid

        # Совпадает с известным
        if best_dist < self.pitch_threshold and best_id is not None:
            self._profiles[best_id].update(pitch, centroid, energy)
            self._last_seen[best_id] = timestamp
            self._current_speaker = best_id
            self._mismatch_count = 0
            self._mismatch_pitches.clear()
            self._mismatch_centroids.clear()
            self._mismatch_energies.clear()
            return str(best_id)

        # Не совпадает — копим подтверждение
        self._mismatch_count += 1
        self._mismatch_pitches.append(pitch)
        self._mismatch_centroids.append(centroid)
        self._mismatch_energies.append(energy)

        # Нужно 2+ несовпадения подряд
        if self._mismatch_count < 2:
            if best_id is not None:
                return str(best_id)

        # Лимит спикеров
        if len(self._profiles) >= self.max_speakers and best_id is not None:
            self._mismatch_count = 0
            self._mismatch_pitches.clear()
            self._mismatch_centroids.clear()
            self._mismatch_energies.clear()
            return str(best_id)

        # Усредняем буферные данные
        avg_pitch = sum(self._mismatch_pitches) / len(self._mismatch_pitches)
        avg_centroid = sum(self._mismatch_centroids) / len(self._mismatch_centroids)
        avg_energy = sum(self._mismatch_energies) / len(self._mismatch_energies)
        self._mismatch_count = 0
        self._mismatch_pitches.clear()
        self._mismatch_centroids.clear()
        self._mismatch_energies.clear()

        # Защита от дубликатов
        for sid, profile in self._profiles.items():
            if profile.distance(avg_pitch, avg_centroid, avg_energy,
                                self.centroid_weight, self.energy_weight) < 0.20:
                profile.update(avg_pitch, avg_centroid, avg_energy)
                self._last_seen[sid] = timestamp
                self._current_speaker = sid
                return str(sid)

        return self._create_speaker(avg_pitch, avg_centroid, avg_energy, timestamp)

    def reset(self) -> None:
        self._profiles.clear()
        self._last_seen.clear()
        self._next_id = 1
        self._current_speaker = None
        self._mismatch_count = 0
        self._mismatch_pitches.clear()
        self._mismatch_centroids.clear()
        self._mismatch_energies.clear()

    def _create_speaker(self, pitch: float, centroid: float,
                        energy: float, timestamp: float) -> str:
        sid = self._next_id
        self._next_id += 1
        self._profiles[sid] = SpeakerProfile(
            median_pitch=pitch, median_centroid=centroid,
            median_energy=energy, segment_count=1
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
    def _spectral_centroid(audio: np.ndarray, sample_rate: int) -> float:
        """Спектральный центроид — центр масс спектра. Характеризует яркость голоса."""
        sig = audio.astype(np.float64)
        # FFT
        n_fft = min(len(sig), 2048)
        windowed = sig[:n_fft] * np.hanning(n_fft)
        spectrum = np.abs(np.fft.rfft(windowed))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

        # Центроид = взвешенная средняя частота
        total = np.sum(spectrum)
        if total < 1e-10:
            return 0.0
        return float(np.sum(freqs * spectrum) / total)

    @staticmethod
    def _rms_energy(audio: np.ndarray) -> float:
        return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
