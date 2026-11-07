"""Локальный режим переводчика: без бота в Discord.

Звук берём с аудиоустройств ноута (Voicemeeter / VB-Cable), озвучку играем в виртуальный микрофон.
Windows: PyAudioWPatch (WASAPI). Другие ОС: sounddevice.

  InputCapture(device)  — запись с устройства записи (микрофон, «Voicemeeter Aux Output»), отдаёт float32 16 кГц моно
  OutputPlayer(device)  — воспроизведение PCM int16 48 кГц стерео (формат, который отдают tts_*) в устройство вывода
  list_audio_devices()  — имена устройств, чтобы вписать в config
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Callable, Optional

import numpy as np

TARGET_SR = 16000
PLAY_SR = 48000


def _is_windows() -> bool:
    return sys.platform == "win32"


def list_audio_devices() -> list[dict]:
    """[{index, name, in, out, loopback}] — только реальные устройства (без loopback-дублей)."""
    out = []
    if _is_windows():
        import pyaudiowpatch as pyaudio
        p = pyaudio.PyAudio()
        try:
            for i in range(p.get_device_count()):
                d = p.get_device_info_by_index(i)
                if d.get("hostApi") != p.get_host_api_info_by_type(pyaudio.paWASAPI)["index"]:
                    continue
                out.append({"index": i, "name": d["name"], "in": int(d.get("maxInputChannels", 0)),
                            "out": int(d.get("maxOutputChannels", 0)), "loopback": bool(d.get("isLoopbackDevice"))})
        finally:
            p.terminate()
    else:
        import sounddevice as sd
        for i, d in enumerate(sd.query_devices()):
            out.append({"index": i, "name": d["name"], "in": int(d["max_input_channels"]),
                        "out": int(d["max_output_channels"]), "loopback": False})
    return out


# Одна и та же шина Voicemeeter называется по-разному в разных версиях драйвера VB-Audio:
# старые пишут «Voicemeeter Aux Output», свежие — «Voicemeeter Out B2». Имя из конфига
# не должно превращаться в квест, поэтому не нашли точное — пробуем известные синонимы.
# Поймано у клиента 08.10: конфиг просил Aux Output, в системе были только Out B1/B2/B3
_DEVICE_ALIASES = [
    ("voicemeeter aux output", "voicemeeter out b2"),
    ("voicemeeter vaio3 output", "voicemeeter out b3"),
    ("voicemeeter output", "voicemeeter out b1"),
    ("voicemeeter aux input", "voicemeeter in 2"),
    ("voicemeeter input", "voicemeeter in 1"),
]


def _aliases(name: str) -> list[str]:
    """Варианты написания имени устройства: само имя и его синонимы в других версиях драйвера."""
    s = name.lower().strip()
    out = [s]
    for a, b in _DEVICE_ALIASES:
        if a in s and b not in out:
            out.append(b)
        elif b in s and a not in out:
            out.append(a)
    return out


def _find(devices: list[dict], substring: str, want: str) -> Optional[dict]:
    s = substring.lower().strip()
    cands = [d for d in devices if d[want] > 0 and not d["loopback"]]
    if not s:
        return None
    # Сначала точное совпадение по подстроке, потом синонимы — чтобы явное имя из конфига
    # всегда выигрывало у подстановки
    for variant in _aliases(s):
        for d in cands:
            if variant in d["name"].lower():
                return d
    return None


class InputCapture:
    """Захват с устройства записи → callback(float32 mono 16 кГц)."""

    def __init__(self, device: str, on_audio: Callable[[np.ndarray], None], block_ms: int = 30,
                 gain: float = 1.0, auto_gain: bool = False):
        self.device_sub = device
        self.on_audio = on_audio
        self.block_ms = block_ms
        self.device_name = ""
        self._stream = None
        self._pa = None
        self._running = False
        # Уровень: пик за последний блок (для индикатора) и АРУ для тихих микрофонов
        self.auto_gain = auto_gain
        self.gain = float(gain) if (gain > 0 and not auto_gain) else 1.0
        self._env = 0.0
        self.peak_db = -120.0
        self._peak_win = -120.0
        self.blocks = 0
        # Когда в последний раз пришёл не ноль (time.monotonic). Выключенный Voicemeeter отдаёт одни нули:
        # блоки идут, а звука нет — run_local по этому времени и предупреждает
        self.last_sound = time.monotonic()

    def _apply_gain(self, x: np.ndarray) -> np.ndarray:
        self.blocks += 1
        raw_peak = float(np.abs(x).max()) if x.size else 0.0
        if raw_peak > 1e-6:
            self.last_sound = time.monotonic()
        if self.auto_gain:
            # Огибающая речи (быстрый подъём, медленный спад); тянем пик речи к ~0.4, не выше x8.
            # Ниже порога (шум комнаты, −40 дБ) усиление не растёт — иначе шум раздувается до уровня речи
            self._env = max(raw_peak, self._env * 0.998)
            if self._env > 0.02:
                target = min(8.0, 0.4 / self._env)
                self.gain += (target - self.gain) * 0.05
        if self.gain != 1.0:
            x = np.clip(x * self.gain, -1.0, 1.0)
        p = float(np.abs(x).max()) if x.size else 0.0
        self.peak_db = 20 * np.log10(p) if p > 1e-6 else -120.0
        self._peak_win = max(self._peak_win, self.peak_db)
        return x

    def take_peak(self) -> float:
        """Громче всего за время с прошлого вызова — и сброс.

        Индикатор показывал пик последнего блока (30 мс) раз в три секунды и почти всегда
        попадал в паузу: «микрофон −44 дБ» при нормальной речи. По такому числу нельзя было
        понять, тихий ли вход, — а именно это ломает распознавание."""
        out = self._peak_win
        self._peak_win = -120.0
        return out

    def start(self) -> None:
        devs = list_audio_devices()
        d = _find(devs, self.device_sub, "in")
        if d is None and self.device_sub:
            names = ", ".join(x["name"] for x in devs if x["in"] > 0 and not x["loopback"])
            raise RuntimeError(f"устройство записи «{self.device_sub}» не найдено. Есть: {names}")
        self._running = True
        if _is_windows():
            import pyaudiowpatch as pyaudio
            self._pa = pyaudio.PyAudio()
            if d is None:
                # Микрофон по умолчанию — через WASAPI (иначе PortAudio отдаёт MME-устройство с обрезанным именем)
                try:
                    d_idx = self._pa.get_default_wasapi_device(d_in=True)["index"]
                except Exception:  # noqa: BLE001
                    d_idx = self._pa.get_default_input_device_info()["index"]
            else:
                d_idx = d["index"]
            info = self._pa.get_device_info_by_index(d_idx)
            self.device_name = info["name"]
            sr = int(info["defaultSampleRate"])
            ch = max(1, min(2, int(info.get("maxInputChannels", 1))))
            self._sr, self._ch = sr, ch
            self._stream = self._pa.open(format=pyaudio.paFloat32, channels=ch, rate=sr, input=True,
                                         input_device_index=d_idx, frames_per_buffer=int(sr * self.block_ms / 1000),
                                         stream_callback=self._cb)
            self._stream.start_stream()
        else:
            import sounddevice as sd
            idx = d["index"] if d else None
            self.device_name = d["name"] if d else "default"
            self._sr, self._ch = TARGET_SR, 1
            self._stream = sd.InputStream(device=idx, samplerate=TARGET_SR, channels=1, dtype="float32",
                                          blocksize=int(TARGET_SR * self.block_ms / 1000), callback=self._sd_cb)
            self._stream.start()

    def _to_16k(self, x: np.ndarray) -> np.ndarray:
        if self._ch > 1:
            x = x.reshape(-1, self._ch).mean(axis=1)
        if self._sr != TARGET_SR:
            n = int(len(x) * TARGET_SR / self._sr)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        return x

    def _cb(self, in_data, frame_count, time_info, status):
        import pyaudiowpatch as pyaudio
        if not self._running:
            return (None, pyaudio.paComplete)
        try:
            self.on_audio(self._apply_gain(self._to_16k(np.frombuffer(in_data, dtype=np.float32))))
        except Exception:  # noqa: BLE001
            pass
        return (None, pyaudio.paContinue)

    def _sd_cb(self, indata, frames, time_info, status) -> None:
        self.on_audio(self._apply_gain(indata[:, 0].copy()))

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                if _is_windows():
                    self._stream.stop_stream(); self._stream.close(); self._pa.terminate()
                else:
                    self._stream.stop(); self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None


class OutputPlayer:
    """Играет PCM int16 48 кГц стерео в устройство вывода (виртуальный микрофон). Блокирующий play()."""

    def __init__(self, device: str, volume: float = 1.0,
                 target_db: Optional[float] = -3.0, max_gain: float = 20.0):
        self.device_sub = device
        self.device_name = ""
        # Громкость клона в канале поверх нормализации: 1.0 = как есть, 2.0 = вдвое громче
        self.volume = float(volume) if volume > 0 else 1.0
        # Нормализация: синтез отдаёт фразы с плавающим уровнем, обычно тихим (пик −20…−25 дБ).
        # Простой множитель это не лечит — «даже на x3 тихо». Тянем КАЖДУЮ фразу пиком
        # к target_db, тогда клон звучит ровно и в полный голос. None = не трогать уровень
        self.target_db = target_db
        self.max_gain = float(max_gain)     # потолок, чтобы шипение в паузе не раздувалось до речи
        self.peak_db = -120.0               # уровень последней фразы ДО нормализации
        self.last_gain = 1.0
        self.clipped = False                # усиление пришлось подрезать, чтобы не было хрипа
        self._stream_gain = None            # не None = идёт потоковая фраза с фиксированным усилением
        self._lock = threading.Lock()
        self._pa = None
        self._stream = None
        self._sr = PLAY_SR

    def start(self) -> None:
        devs = list_audio_devices()
        d = _find(devs, self.device_sub, "out")
        if d is None and self.device_sub:
            names = ", ".join(x["name"] for x in devs if x["out"] > 0 and not x["loopback"])
            raise RuntimeError(f"устройство вывода «{self.device_sub}» не найдено. Есть: {names}")
        if _is_windows():
            import pyaudiowpatch as pyaudio
            self._pa = pyaudio.PyAudio()
            d_idx = d["index"] if d else self._pa.get_default_output_device_info()["index"]
            info = self._pa.get_device_info_by_index(d_idx)
            self.device_name = info["name"]
            self._sr = int(info["defaultSampleRate"])
            self._stream = self._pa.open(format=pyaudio.paInt16, channels=2, rate=self._sr, output=True,
                                         output_device_index=d_idx, frames_per_buffer=960)
        else:
            import sounddevice as sd
            self.device_name = d["name"] if d else "default"
            self._stream = sd.RawOutputStream(device=d["index"] if d else None, samplerate=PLAY_SR, channels=2,
                                              dtype="int16", blocksize=960)
            self._stream.start()

    def play(self, pcm: bytes) -> None:
        if not pcm or self._stream is None:
            return
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        peak = float(np.abs(x).max()) / 32768.0
        self.peak_db = 20 * float(np.log10(peak)) if peak > 1e-6 else -120.0

        if self._stream_gain is not None:
            # Внутри одной фразы усиление держим постоянным. Пересчитывать его на каждом куске
            # нельзя: тихий кусок разогнало бы, громкий придавило — и голос «дышал» бы прямо
            # посреди реплики. Берём уровень по первому куску с речью и живём с ним до конца
            gain = self._stream_gain
            self.clipped = peak * gain > 0.995
            if self.clipped:
                gain = 0.995 / peak
            self.last_gain = gain
            if gain != 1.0:
                pcm = np.clip(x * gain, -32768, 32767).astype(np.int16).tobytes()
            self._write(pcm)
            return

        gain = self.volume
        if self.target_db is not None and peak > 1e-4:
            # Во сколько раз поднять пик фразы до целевого уровня. Ограничиваем сверху,
            # иначе почти тишину (вздох, щелчок) раздует до полного размаха
            gain *= min(self.max_gain, (10.0 ** (self.target_db / 20.0)) / peak)
        self.clipped = False
        if peak > 1e-6 and gain * peak > 0.995:
            # Нормализация и ручная громкость перемножаются, и вместе легко уводят за потолок:
            # у клиента вышло x60 при пике −30 дБ, то есть половина фразы срезалась бы в хрип.
            # Выше 0 дБ громче уже не станет — станет только грязнее, поэтому подрезаем здесь
            gain = 0.995 / peak
            self.clipped = True
        self.last_gain = gain
        if gain != 1.0:
            # Считаем во float и обрезаем по краям: переполнение int16 даёт не громкость,
            # а треск — громкие места превратятся в щелчки, и собеседник услышит хрип
            pcm = np.clip(x * gain, -32768, 32767).astype(np.int16).tobytes()
        self._write(pcm)

    def _write(self, pcm: bytes) -> None:
        """Пересэмпл под частоту устройства и запись блоками по 20 мс."""
        if self._sr != PLAY_SR:
            x = np.frombuffer(pcm, dtype=np.int16).reshape(-1, 2).astype(np.float32)
            n = int(len(x) * self._sr / PLAY_SR)
            t = np.linspace(0, len(x) - 1, n)
            y = np.stack([np.interp(t, np.arange(len(x)), x[:, c]) for c in (0, 1)], axis=1)
            pcm = np.clip(y, -32768, 32767).astype(np.int16).tobytes()
        with self._lock:
            step = 960 * 4
            for i in range(0, len(pcm), step):
                self._stream.write(pcm[i:i + step])

    # ------------------------------------------------------------ потоковая фраза
    def begin_stream(self, first_peak: float) -> None:
        """Зафиксировать усиление на всю фразу по уровню её первого куска."""
        gain = self.volume
        if self.target_db is not None and first_peak > 1e-4:
            gain *= min(self.max_gain, (10.0 ** (self.target_db / 20.0)) / first_peak)
        self._stream_gain = gain

    def end_stream(self) -> None:
        self._stream_gain = None

    def stop(self) -> None:
        if self._stream is not None:
            try:
                if _is_windows():
                    self._stream.stop_stream(); self._stream.close(); self._pa.terminate()
                else:
                    self._stream.stop(); self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None
