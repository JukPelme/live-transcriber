"""Клон голоса: Qwen3-TTS 0.6B Base (Apache-2.0), локально на GPU.

Один раз читает запись голоса (20-30 с) + её текст, строит «отпечаток» (prompt), дальше любой японский текст
произносит этим голосом. Интерфейс тот же, что у VoicevoxTTS: load() -> bool, synth(text) -> PCM 48 кГц стерео int16.
Модель ~1.5 ГБ, качается с Hugging Face при первом запуске в ~/.cache/huggingface. VRAM ~2-3 ГБ в bf16.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np

OUT_SR = 48000
LANG = {"ja": "Japanese", "ru": "Russian", "en": "English", "ko": "Korean", "zh": "Chinese"}


def patch_mimi_rope() -> str:
    """Вернуть MimiConfig.rope_theta, которого больше нет в transformers 5.x.

    Транскодер 12 Гц у Qwen3-TTS построен на Mimi из transformers. В 4.57.3 у `MimiConfig`
    было поле `rope_theta`, в 5.x его сложили внутрь `rope_parameters`. Слой совместимости
    в qwen-tts-hf читает старое имя напрямую, поэтому загрузка падает с
    «'MimiConfig' object has no attribute 'rope_theta'» (поймано у клиента 08.10 на 5.19.0).

    Возвращаем поле как свойство поверх нового места. Значение то же самое (10000.0 по умолчанию
    и в 4.57.3, и в rope_parameters 5.x), присваивание тоже работает — пишем обратно в словарь.
    """
    try:
        from transformers import MimiConfig
    except Exception:  # noqa: BLE001 — патч вспомогательный, он не должен ронять загрузку модели
        return ""
    if hasattr(MimiConfig, "rope_theta"):
        return ""

    def _get(self):
        rp = getattr(self, "rope_parameters", None) or {}
        if isinstance(rp, dict):
            return float(rp.get("rope_theta", 10000.0))
        return float(getattr(rp, "rope_theta", 10000.0))

    def _set(self, value):
        rp = getattr(self, "rope_parameters", None)
        if isinstance(rp, dict):
            rp["rope_theta"] = float(value)
        else:
            self.rope_parameters = {"rope_type": "default", "rope_theta": float(value)}

    MimiConfig.rope_theta = property(_get, _set)
    return "MimiConfig.rope_theta восстановлен под transformers 5.x"


def float_to_discord_pcm(x: np.ndarray, sr: int, out_sr: int = OUT_SR) -> bytes:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if sr != out_sr and x.size:
        t_out = np.arange(0, x.size, sr / out_sr)
        x = np.interp(t_out, np.arange(x.size), x)
    peak = float(np.abs(x).max()) if x.size else 0.0
    if peak > 0.95:
        x = x * (0.95 / peak)
    y = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)
    return np.repeat(y, 2).tobytes()


class QwenCloneTTS:
    def __init__(self, ref_audio: str, ref_text: str = "", model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                 device: str = "auto", lang: str = "ja", icl: bool = False):
        self.ref_audio = ref_audio
        # ICL (с текстом записи) точнее копирует манеру, но запись русская, а речь японская: модель путается
        # и не ставит конец фразы → генерирует до потолка. По умолчанию только вектор голоса (x-vector)
        self.icl = icl
        self.ref_text = ref_text.strip() if icl else ""
        self.model_name = model
        self.device = device
        self.lang = LANG.get(lang, lang)
        self.last_error = ""
        self.resolved_name = ""
        self._model = None
        self._prompt = None
        self._lock = threading.Lock()
        # Какой рантайм реально работает: "faster" (CUDA-графы) или "vanilla"
        self.engine = ""
        # Диагностика скорости: синтез 8-12 с на фразу (замер клиента 19.09) — это не ценник модели,
        # а симптом. Чаще всего причина в том, что считает CPU: pip install qwen-tts тянет torch
        # как зависимость и может положить CPU-сборку поверх cu128. Храним факты, чтобы не гадать
        self.env_note = ""
        self.last_ms = 0.0
        self.last_audio_s = 0.0
        self.last_rtf = 0.0          # время синтеза / длительность звука; >1 = медленнее реального времени
        self.last_wasted_s = 0.0     # сколько сгенерированной тишины срезали (модель не поставила конец фразы)
        # Потоковый синтез: кодек-шагов в куске (12 шагов = 1 с звука). 6 ≈ полсекунды —
        # компромисс между «заговорил быстрее» и «успеваем сгенерировать следующий кусок»
        self.stream_chunk = 6
        self.first_chunk_ms = 0.0    # через сколько зазвучал первый кусок (ради чего всё и затевалось)

    def load(self) -> bool:
        p = Path(self.ref_audio)
        if not p.exists():
            self.last_error = f"нет файла записи голоса: {p}"
            return False
        if self.icl and not self.ref_text:
            txt = p.with_suffix(".txt")
            if txt.exists():
                self.ref_text = txt.read_text(encoding="utf-8").strip()
        try:
            import torch
        except ImportError as e:
            self.last_error = f"нет torch ({e})"
            return False
        # Быстрый рантайм предпочтительнее: ванильный qwen-tts дёргает ~500 CUDA-ядер на шаг
        # декода из Python, и карта простаивает. Замер на RTX 5080 Laptop 08.10: RTF 1.85-2.15,
        # то есть синтез вдвое дольше самой фразы. faster-qwen3-tts гоняет тот же шаг одним
        # CUDA-графом; авторы заявляют 5-9x. Модель и веса те же самые
        Faster = Vanilla = None
        try:
            from faster_qwen3_tts import FasterQwen3TTS as Faster
        except ImportError:
            pass
        if Faster is None:
            try:
                from qwen_tts import Qwen3TTSModel as Vanilla
            except ImportError as e:
                self.last_error = (f"нет ни faster-qwen3-tts, ни qwen-tts ({e}). В venv: "
                                   f"pip install faster-qwen3-tts soundfile")
                return False
        try:
            dev = self.device
            if dev == "auto":
                dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            # Факты об окружении в лог: на CPU синтез медленнее реального времени, и это видно сразу,
            # а не после двадцати минут догадок «почему бот молчит 10 секунд»
            if torch.cuda.is_available():
                self.env_note = (f"torch {torch.__version__}, CUDA {torch.version.cuda}, "
                                 f"{torch.cuda.get_device_name(0)}")
            else:
                self.env_note = (f"torch {torch.__version__} БЕЗ CUDA (cuda={torch.version.cuda}) — "
                                 f"синтез пойдёт на CPU и будет в разы медленнее. Переставь torch "
                                 f"под свою карту: pip install --force-reinstall torch --index-url "
                                 f"https://download.pytorch.org/whl/cu128")
            dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
            fix = patch_mimi_rope()
            if fix:
                self.env_note += f" | {fix}"
            if Faster is not None:
                self.engine = "faster"
                # У faster параметр зовётся device (не device_map), как в его README
                self._model = Faster.from_pretrained(self.model_name, device=dev, dtype=dtype)
                # Захват CUDA-графов заранее: иначе первая живая фраза оплатит его из кармана
                # собеседника. Греем в фоне нельзя — графы пишутся на том же потоке
                try:
                    self._model.warmup()
                except Exception as e:  # noqa: BLE001
                    self.env_note += f" | warmup не удался ({type(e).__name__}), первая фраза будет дольше"
                # Промпт референса faster кэширует сам по (ref_audio, ref_text, xvec_only)
                self._prompt = None
            else:
                self.engine = "vanilla"
                self._model = Vanilla.from_pretrained(self.model_name, device_map=dev, dtype=dtype)
                # ref_text есть → ICL-режим (точнее тембр и манера); нет → только вектор голоса
                self._prompt = self._model.create_voice_clone_prompt(
                    ref_audio=str(p), ref_text=self.ref_text or None, x_vector_only_mode=not self.ref_text)
            mode = "ICL" if self.ref_text else "x-vector"
            speed = "CUDA-графы" if self.engine == "faster" else "обычный рантайм, медленно"
            self.resolved_name = f"клон {p.stem} ({mode}, {dev}, {speed})"
            self.last_error = ""
            return True
        except Exception as e:  # noqa: BLE001
            self.last_error = f"Qwen3-TTS: {e}"
            return False

    def stats_line(self) -> str:
        """Строка для лога: где считаем и во что это обходится по времени."""
        if not self.last_ms:
            return self.env_note
        extra = f", тишины срезано {self.last_wasted_s:.1f}с" if self.last_wasted_s > 0.3 else ""
        verdict = " — МЕДЛЕННЕЕ реального времени" if self.last_rtf > 1.0 else ""
        return (f"синтез {self.last_ms / 1000:.1f}с на {self.last_audio_s:.1f}с звука "
                f"(RTF {self.last_rtf:.2f}{verdict}, рантайм {self.engine or '?'}){extra}")

    @property
    def can_stream(self) -> bool:
        """Потоковый синтез есть только у быстрого рантайма (faster-qwen3-tts)."""
        return self.engine == "faster" and hasattr(self._model, "generate_voice_clone_streaming")

    def synth_stream(self, text: str):
        """Отдаёт PCM кусками по мере генерации, не дожидаясь конца фразы.

        Обычный synth() считает фразу целиком и только потом возвращает звук: на длинной реплике
        это три секунды тишины в канале. Здесь первый кусок готов примерно через полсекунды,
        остальное догоняет, пока он играет.

        Хвостовую тишину тут не срезаем — в потоке конца фразы ещё не видно. Это цена задержки.
        """
        text = text.strip()
        if not text or self._model is None:
            return
        max_tokens = int(min(1200, 12 * (len(text) / 5 + 1.5)))
        t0 = time.perf_counter()
        self.first_chunk_ms, total = 0.0, 0.0
        try:
            with self._lock:
                for wav, sr, _timing in self._model.generate_voice_clone_streaming(
                        text=text, language=self.lang, ref_audio=self.ref_audio,
                        ref_text=self.ref_text, xvec_only=not self.ref_text,
                        do_sample=True, temperature=0.8, top_p=0.9, repetition_penalty=1.1,
                        max_new_tokens=max_tokens, chunk_size=self.stream_chunk):
                    x = np.asarray(wav, dtype=np.float32).reshape(-1)
                    if not x.size:
                        continue
                    total += x.size / float(sr)
                    if self.first_chunk_ms <= 0.0:
                        self.first_chunk_ms = (time.perf_counter() - t0) * 1000.0
                    yield float_to_discord_pcm(x, int(sr))
            self.last_ms = (time.perf_counter() - t0) * 1000.0
            self.last_audio_s = total
            self.last_rtf = (self.last_ms / 1000.0 / total) if total else 0.0
            self.last_wasted_s = 0.0
            self.last_error = ""
        except Exception as e:  # noqa: BLE001
            self.last_error = f"Qwen3-TTS (поток): {e}"

    def synth(self, text: str) -> bytes:
        text = text.strip()
        if not text or self._model is None:
            return b""
        # Без потолка модель на короткой фразе может не поставить точку и генерировать до 2048 токенов
        # (~3 минуты звука при 12 Гц) — поток озвучки «зависает». Японский ~5 знаков/с → секунд = len/4 + 3
        max_tokens = int(min(1200, 12 * (len(text) / 5 + 1.5)))
        try:
            t0 = time.perf_counter()
            with self._lock:
                if self.engine == "faster":
                    # Здесь промпт не передаём: faster сам кэширует разбор референса по пути файла,
                    # а имя параметра режима другое (xvec_only вместо x_vector_only_mode)
                    wavs, sr = self._model.generate_voice_clone(
                        text=text, language=self.lang, ref_audio=self.ref_audio,
                        ref_text=self.ref_text, xvec_only=not self.ref_text,
                        do_sample=True, temperature=0.8, top_p=0.9, repetition_penalty=1.1,
                        max_new_tokens=max_tokens)
                else:
                    wavs, sr = self._model.generate_voice_clone(
                        text=text, language=self.lang, voice_clone_prompt=self._prompt,
                        do_sample=True, temperature=0.8, top_p=0.9, repetition_penalty=1.1,
                        max_new_tokens=max_tokens)
            self.last_ms = (time.perf_counter() - t0) * 1000.0
            self.last_error = ""
            wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
            # Срезаем хвостовую тишину: если модель не поставила конец фразы, дальше идёт пустота до потолка
            thr = max(1e-3, float(np.abs(wav).max()) * 0.02)
            idx = np.where(np.abs(wav) > thr)[0]
            full_s = len(wav) / float(sr)
            if idx.size:
                wav = wav[: min(len(wav), idx[-1] + int(0.25 * sr))]
            self.last_audio_s = len(wav) / float(sr)
            self.last_rtf = (self.last_ms / 1000.0 / self.last_audio_s) if self.last_audio_s else 0.0
            # Если полезного звука заметно меньше сгенерированного, модель не поставила конец фразы
            # и мы заплатили временем за тишину — это вторая возможная причина долгого синтеза
            self.last_wasted_s = max(0.0, full_s - self.last_audio_s)
            return float_to_discord_pcm(wav, int(sr))
        except Exception as e:  # noqa: BLE001
            self.last_error = f"Qwen3-TTS: {e}"
            return b""
