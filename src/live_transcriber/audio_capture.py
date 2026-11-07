"""Захват системного аудио через WASAPI Loopback (Windows).

Не требует VB-Cable или других виртуальных устройств.
WASAPI Loopback захватывает звук, который играет через колонки/наушники.
"""

from __future__ import annotations

import sys
import threading
from collections import deque
from typing import Callable, Optional

import numpy as np


def _is_windows() -> bool:
    return sys.platform == "win32"


def list_devices() -> list[dict]:
    """Возвращает список доступных аудиоустройств."""
    if _is_windows():
        return _list_devices_wasapi()
    return _list_devices_sounddevice()


def _list_devices_wasapi() -> list[dict]:
    """Список устройств через PyAudioWPatch (WASAPI)."""
    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    result = []
    try:
        for i in range(p.get_device_count()):
            dev = p.get_device_info_by_index(i)
            # Показываем устройства вывода (loopback захватывает с них)
            if dev.get("maxOutputChannels", 0) > 0:
                result.append({
                    "index": i,
                    "name": dev["name"],
                    "channels": dev["maxOutputChannels"],
                    "default_sr": dev["defaultSampleRate"],
                    "is_loopback": dev.get("isLoopbackDevice", False),
                })
    finally:
        p.terminate()
    return result


def _list_devices_sounddevice() -> list[dict]:
    """Fallback: список устройств через sounddevice (Linux/macOS)."""
    import sounddevice as sd

    devices = sd.query_devices()
    result = []
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            result.append({
                "index": i,
                "name": d["name"],
                "channels": d["max_input_channels"],
                "default_sr": d["default_samplerate"],
                "is_loopback": False,
            })
    return result


def find_loopback_device(name_substring: Optional[str] = None) -> dict:
    """Находит WASAPI loopback-устройство.

    Args:
        name_substring: Подстрока в имени устройства. Если None — берёт дефолтное.

    Returns:
        dict с информацией об устройстве.
    """
    if not _is_windows():
        raise RuntimeError("WASAPI Loopback доступен только на Windows. "
                           "На Linux/macOS используйте PulseAudio loopback.")

    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    try:
        # Получаем дефолтное WASAPI loopback-устройство
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)

        if name_substring is None:
            # Берём loopback для дефолтного устройства вывода
            default_output = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            # Ищем соответствующее loopback-устройство
            for i in range(p.get_device_count()):
                dev = p.get_device_info_by_index(i)
                if (dev.get("isLoopbackDevice", False) and
                        dev["name"].startswith(default_output["name"])):
                    return dev
            # Если не нашли loopback — возвращаем дефолтный output
            return default_output
        else:
            # Сначала ищем loopback-устройство по подстроке
            for i in range(p.get_device_count()):
                dev = p.get_device_info_by_index(i)
                if (name_substring.lower() in dev["name"].lower() and
                        dev.get("isLoopbackDevice", False)):
                    return dev
            # Fallback: обычное output-устройство
            for i in range(p.get_device_count()):
                dev = p.get_device_info_by_index(i)
                if (name_substring.lower() in dev["name"].lower() and
                        dev.get("maxOutputChannels", 0) > 0):
                    return dev
            raise RuntimeError(f"Устройство '{name_substring}' не найдено")
    finally:
        p.terminate()


class AudioCapture:
    """Захват системного аудио через WASAPI Loopback.

    На Windows использует PyAudioWPatch для нативного WASAPI loopback.
    На Linux/macOS — fallback на sounddevice.
    """

    def __init__(self, device_name: Optional[str] = None,
                 sample_rate: int = 16000, channels: int = 1,
                 block_ms: int = 30,
                 on_audio: Optional[Callable[[np.ndarray], None]] = None):
        self.target_sample_rate = sample_rate
        self.channels = channels
        self.block_ms = block_ms
        self.on_audio = on_audio

        self._stream = None
        self._running = False
        self._lock = threading.Lock()

        # Ring buffer на 60 сек
        max_blocks = int(60 * 1000 / block_ms)
        self._buffer: deque[np.ndarray] = deque(maxlen=max_blocks)

        # Определяем устройство и параметры
        if _is_windows():
            self._device_info = find_loopback_device(device_name)
            self._native_sr = int(self._device_info["defaultSampleRate"])
            # Loopback: берём каналы устройства вывода
            self._native_channels = max(
                self._device_info.get("maxInputChannels", 0),
                self._device_info.get("maxOutputChannels", 0),
                2,  # fallback: stereo
            )
        else:
            self._device_info = {"name": device_name or "default"}
            self._native_sr = sample_rate
            self._native_channels = channels

        # Размер блока в нативном sample rate
        self._native_block_size = int(self._native_sr * block_ms / 1000)

        # Ресемплер (если нативный SR != целевой)
        self._resampler = None
        if self._native_sr != sample_rate:
            try:
                import torchaudio
                self._resampler = torchaudio.transforms.Resample(
                    self._native_sr, sample_rate
                )
            except ImportError:
                # Fallback: простой resample через numpy
                self._resample_ratio = sample_rate / self._native_sr

    def start(self) -> None:
        """Запускает захват."""
        self._running = True

        if _is_windows():
            self._start_wasapi()
        else:
            self._start_sounddevice()

    def _start_wasapi(self) -> None:
        """Запуск через PyAudioWPatch (WASAPI Loopback)."""
        import pyaudiowpatch as pyaudio

        self._pa = pyaudio.PyAudio()

        self._stream = self._pa.open(
            format=pyaudio.paFloat32,
            channels=self._native_channels,
            rate=self._native_sr,
            input=True,
            input_device_index=self._device_info["index"],
            frames_per_buffer=self._native_block_size,
            stream_callback=self._wasapi_callback,
        )
        self._stream.start_stream()

    def _wasapi_callback(self, in_data, frame_count, time_info, status) -> tuple:
        """Callback для PyAudioWPatch."""
        import pyaudiowpatch as pyaudio

        if not self._running:
            return (None, pyaudio.paComplete)

        # Конвертируем bytes -> numpy float32
        audio = np.frombuffer(in_data, dtype=np.float32)

        # Если stereo -> mono
        if self._native_channels > 1:
            audio = audio.reshape(-1, self._native_channels).mean(axis=1)

        # Resample если нужно
        audio = self._resample(audio)

        with self._lock:
            self._buffer.append(audio)
        if self.on_audio:
            self.on_audio(audio)

        return (None, pyaudio.paContinue)

    def _start_sounddevice(self) -> None:
        """Fallback: запуск через sounddevice (Linux/macOS)."""
        import sounddevice as sd

        device_idx = None
        if self._device_info.get("name") and self._device_info["name"] != "default":
            devices = sd.query_devices()
            for i, d in enumerate(devices):
                if self._device_info["name"].lower() in d["name"].lower():
                    device_idx = i
                    break

        self._stream = sd.InputStream(
            device=device_idx,
            samplerate=self.target_sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=int(self.target_sample_rate * self.block_ms / 1000),
            callback=self._sd_callback,
        )
        self._stream.start()

    def _sd_callback(self, indata, frames, time_info, status) -> None:
        """Callback для sounddevice."""
        audio = indata[:, 0].copy() if indata.ndim > 1 else indata.copy().flatten()
        with self._lock:
            self._buffer.append(audio)
        if self.on_audio:
            self.on_audio(audio)

    def _resample(self, audio: np.ndarray) -> np.ndarray:
        """Ресемплирует аудио к целевому sample rate."""
        if self._native_sr == self.target_sample_rate:
            return audio
        if self._resampler is not None:
            import torch
            tensor = torch.from_numpy(audio).float()
            resampled = self._resampler(tensor)
            return resampled.numpy()
        # Fallback: линейная интерполяция
        ratio = self.target_sample_rate / self._native_sr
        new_len = int(len(audio) * ratio)
        indices = np.linspace(0, len(audio) - 1, new_len)
        return np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)

    @property
    def alive(self) -> bool:
        """Поток захвата не остановился сам. WASAPI бросает поток, когда устройство пропало или его забрали
        (переподключились наушники, перестроился звук): колбэк больше не зовётся, а ошибки никто не видит."""
        s = self._stream
        if s is None or not self._running:
            return True
        try:
            is_active = getattr(s, "is_active", None)
            return bool(is_active()) if callable(is_active) else bool(getattr(s, "active", True))
        except Exception:  # noqa: BLE001
            return False

    def stop(self) -> None:
        """Останавливает захват."""
        self._running = False
        if self._stream:
            if _is_windows():
                self._stream.stop_stream()
                self._stream.close()
                self._pa.terminate()
            else:
                self._stream.stop()
                self._stream.close()
            self._stream = None

    def get_buffer_audio(self, last_seconds: float = 5.0) -> np.ndarray:
        """Возвращает последние N секунд из ring buffer."""
        block_size = int(self.target_sample_rate * self.block_ms / 1000)
        n_blocks = int(last_seconds * self.target_sample_rate / block_size)
        with self._lock:
            blocks = list(self._buffer)[-n_blocks:]
        if not blocks:
            return np.array([], dtype=np.float32)
        return np.concatenate(blocks)

    @property
    def device_name(self) -> str:
        return self._device_info.get("name", "unknown")

    @property
    def is_running(self) -> bool:
        return self._running
