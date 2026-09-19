"""Озвучка японского через VOICEVOX (локальный движок, HTTP на 127.0.0.1:50021).

Два запроса: POST /audio_query?text&speaker → JSON с параметрами, POST /synthesis?speaker с этим JSON → WAV 24 кГц моно.
На выходе отдаём PCM int16 48 кГц стерео — то, что играет discord.PCMAudio, без ffmpeg.
Клон голоса (Fish Speech / CosyVoice) подключается тем же интерфейсом: synth(text) -> bytes.
"""

from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
import wave

import numpy as np

OUT_SR = 48000


def wav_to_discord_pcm(wav_bytes: bytes, out_sr: int = OUT_SR) -> bytes:
    """WAV любой частоты/каналов → int16, 48 кГц, стерео (линейная интерполяция, для речи достаточно)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"ожидался 16-битный WAV, а sampwidth={sw}")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != out_sr and x.size:
        t_out = np.arange(0, x.size, sr / out_sr)
        x = np.interp(t_out, np.arange(x.size), x)
    y = np.clip(x, -32768, 32767).astype(np.int16)
    return np.repeat(y, 2).tobytes()  # моно → стерео


class VoicevoxTTS:
    def __init__(self, base_url: str = "http://127.0.0.1:50021", speaker: int = 13, speaker_name: str = "",
                 speed: float = 1.1, timeout_s: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.speaker = speaker
        self.speaker_name = speaker_name
        self.speed = speed
        self.timeout_s = timeout_s
        self.last_error = ""
        self.resolved_name = ""

    def _get(self, path: str):
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=self.timeout_s) as r:
            return r.read()

    def _post(self, path: str, body: bytes = b"", ctype: str = "application/json") -> bytes:
        req = urllib.request.Request(f"{self.base_url}{path}", data=body, method="POST",
                                     headers={"Content-Type": ctype, "Accept": "*/*"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return r.read()

    def load(self) -> bool:
        """Проверяет, что движок запущен, и находит id голоса по имени (если задано)."""
        try:
            speakers = json.loads(self._get("/speakers"))
        except Exception as e:  # noqa: BLE001
            self.last_error = f"VOICEVOX не отвечает на {self.base_url}: {e}. Запусти VOICEVOX."
            return False
        table = {}
        for sp in speakers:
            for st in sp.get("styles", []):
                table[st["id"]] = f"{sp['name']} / {st['name']}"
        if self.speaker_name:
            for sid, label in table.items():
                if self.speaker_name in label:
                    self.speaker = sid
                    break
        self.resolved_name = table.get(self.speaker, f"id {self.speaker}")
        self.last_error = ""
        return True

    def synth(self, text: str) -> bytes:
        """Текст → PCM 48 кГц стерео int16. Пустой bytes при ошибке (в last_error причина)."""
        text = text.strip()
        if not text:
            return b""
        try:
            q = urllib.parse.urlencode({"text": text, "speaker": self.speaker})
            query = json.loads(self._post(f"/audio_query?{q}"))
            query["speedScale"] = float(self.speed)
            query["outputSamplingRate"] = 24000
            query["outputStereo"] = False
            wav = self._post(f"/synthesis?speaker={self.speaker}", json.dumps(query).encode("utf-8"))
            self.last_error = ""
            return wav_to_discord_pcm(wav)
        except Exception as e:  # noqa: BLE001
            self.last_error = f"VOICEVOX: {e}"
            return b""
