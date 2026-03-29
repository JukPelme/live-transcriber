"""Захват аудио с системного устройства (VB-Cable / loopback)."""

from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Optional

import numpy as np
import sounddevice as sd


def list_devices() -> list[dict]:
    """Возвращает список доступных аудиоустройств с входами."""
    devices = sd.query_devices()
    result = []
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            result.append({"index": i, "name": d["name"], "channels": d["max_input_channels"],
                           "default_sr": d["default_samplerate"]})
    return result


def find_device(name_substring: Optional[str]) -> int:
    """Ищет устройство по подстроке в имени. Возвращает индекс."""
    if name_substring is None:
        # Интерактивный выбор
        devices = list_devices()
        if not devices:
            raise RuntimeError("Не найдено ни одного входного аудиоустройства")
        print("\nДоступные устройства:")
        for d in devices:
            print(f"  [{d['index']}] {d['name']} (ch={d['channels']}, sr={int(d['default_sr'])})")
        idx = int(input("\nВведите номер устройства: "))
        return idx

    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if name_substring.lower() in d["name"].lower() and d["max_input_channels"] > 0:
            return i
    raise RuntimeError(f"Устройство '{name_substring}' не найдено. "
                       f"Доступные: {[d['name'] for d in sd.query_devices() if d['max_input_channels'] > 0]}")


class AudioCapture:
    """Потоковый захват аудио через sounddevice callback.

    Аудио складывается в ring buffer и/или передаётся через on_audio callback.
    """

    def __init__(self, device_index: int, sample_rate: int = 16000,
                 channels: int = 1, block_ms: int = 30,
                 on_audio: Optional[Callable[[np.ndarray], None]] = None):
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_size = int(sample_rate * block_ms / 1000)
        self.on_audio = on_audio

        # Ring buffer на 60 сек аудио
        max_blocks = int(60 * 1000 / block_ms)
        self._buffer: deque[np.ndarray] = deque(maxlen=max_blocks)
        self._lock = threading.Lock()
        self._stream: Optional[sd.InputStream] = None
        self._running = False
        # Абсолютное время старта захвата (в сэмплах)
        self._sample_offset = 0

    def _callback(self, indata: np.ndarray, frames: int,
                  time_info, status) -> None:
        if status:
            pass  # Пропуск xrun-ов, не критично
        # float32 mono
        audio = indata[:, 0].copy() if self.channels == 1 and indata.ndim > 1 else indata.copy().flatten()
        with self._lock:
            self._buffer.append(audio)
        if self.on_audio:
            self.on_audio(audio)

    def start(self) -> None:
        """Запускает поток захвата."""
        self._stream = sd.InputStream(
            device=self.device_index,
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.block_size,
            callback=self._callback,
        )
        self._running = True
        self._stream.start()

    def stop(self) -> None:
        """Останавливает поток."""
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def get_buffer_audio(self, last_seconds: float = 5.0) -> np.ndarray:
        """Возвращает последние N секунд из ring buffer."""
        n_blocks = int(last_seconds * self.sample_rate / self.block_size)
        with self._lock:
            blocks = list(self._buffer)[-n_blocks:]
        if not blocks:
            return np.array([], dtype=np.float32)
        return np.concatenate(blocks)

    @property
    def is_running(self) -> bool:
        return self._running
