"""Voice Activity Detection на базе Silero VAD."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

CHUNK = 512    # Silero VAD при 16 кГц берёт ровно 512 сэмплов (32 мс)
SILERO_REPO = "snakers4/silero-vad"


def _load_silero():
    """Silero из кэша torch.hub, без сети.

    torch.hub.load("snakers4/silero-vad") без ветки при каждом вызове спрашивает у github.com, какая ветка
    главная, и ждёт ответа без ограничения по времени. Окно Discord создаёт детектор при первом звуке
    собеседника, в потоке приёма звука: не ответь GitHub — приём звука и Стоп висели бы насовсем (опыт
    07.11). Кэша нет (первый запуск) — качаем с явной веткой, без того вопроса."""
    hub = Path(torch.hub.get_dir())
    for ref in ("master", "main"):
        local = hub / f"snakers4_silero-vad_{ref}"
        if (local / "hubconf.py").is_file():
            return torch.hub.load(str(local), "silero_vad", source="local", onnx=False)
    return torch.hub.load(f"{SILERO_REPO}:master", "silero_vad", trust_repo=True, onnx=False)


@dataclass
class SpeechSegment:
    """Сегмент речи с таймстемпами."""
    audio: np.ndarray
    start_time: float  # секунды от начала сессии
    end_time: float
    sample_rate: int = 16000
    # Сколько тишины после речи VAD прождал до закрытия фразы (с) — отчёт о задержке считает
    # время «от конца речи», а не от момента, когда фраза ушла в работу (session_stats.py)
    tail_s: float = 0.0
    # Запас исходного звука до и после фразы (vad.pre_roll_s / post_roll_s) — только для распознавания,
    # см. asr_audio. Сама фраза (audio, start_time) прежняя: по ней фильтры, итоги и ключ черновика
    pre_audio: Optional[np.ndarray] = None
    post_audio: Optional[np.ndarray] = None

    def asr_audio(self) -> np.ndarray:
        """Звук для whisper: фраза с запасом до и после. Детектор открывает фразу чуть позже начала
        слова: без запаса «ヘイズのウルト» распознавалось «ページ…» (замер 05.11, диалог 73.6% → 75.6%)."""
        parts = [p for p in (self.pre_audio, self.audio, self.post_audio) if p is not None and len(p)]
        return parts[0] if len(parts) == 1 else np.concatenate(parts)


class SileroVAD:
    """Потоковый VAD на Silero.

    Принимает аудио-фреймы, детектит речь, собирает сегменты.
    Завершает сегмент когда:
    1. Пауза >= silence_s (основной режим)
    2. Мягкая разрезка: сегмент > soft_cut_s и prob упал ниже soft_cut_prob
       (микропауза между предложениями — режем между словами, не посередине)
    3. Жёсткий fallback: max_speech_s — принудительно, если нет пауз вообще
    4. Если передан turn_detector (Smart Turn, см. turn_detector.py): на короткой паузе
       turn_check_silence_s спрашиваем модель, закончена ли фраза. «Да» — режем сразу, не
       дожидаясь silence_s. «Нет» — досиживаем silence_s, как в п.1. Детектор только
       укорачивает ожидание и никогда не удлиняет; при его отказе (None) всё как было.
    5. Черновик (если передан on_tentative): на паузе speculate_silence_s, когда сегмент ещё
       не закрыт, отдаём в on_tentative сегмент, каким он БУДЕТ, если речь не продолжится.
       Хвост тишины режется и у черновика, и у итогового сегмента, поэтому звук совпадает
       до сэмпла — по нему можно заранее запустить распознавание. Речь продолжилась —
       on_tentative(None): черновик устарел. Сегментацию черновик не меняет.
    6. Промежуточный кусок (если передан on_interim): пока речь идёт, каждые interim_every_s
       секунд отдаём в on_interim всё сказанное с начала фразы — по нему показывают субтитр,
       не дожидаясь конца длинной реплики. Итоговый сегмент той же фразы начинается в тот же
       момент (start_time) — по нему промежуточный субтитр и заменяется. Сегментацию не меняет.
    """

    def __init__(self, threshold: float = 0.5, min_speech_s: float = 0.3,
                 silence_s: float = 0.6, soft_cut_s: float = 5.0,
                 soft_cut_prob: float = 0.7, max_speech_s: float = 15.0,
                 sample_rate: int = 16000, turn_detector=None,
                 turn_check_silence_s: float = 0.25,
                 speculate_silence_s: float = 0.0, on_tentative=None,
                 interim_every_s: float = 0.0, on_interim=None,
                 pre_roll_s: float = 0.0, post_roll_s: float = 0.0):
        self.threshold = threshold
        self.min_speech_s = min_speech_s
        self.silence_s = silence_s
        self.soft_cut_s = soft_cut_s
        self.soft_cut_prob = soft_cut_prob
        self.max_speech_s = max_speech_s
        self.sample_rate = sample_rate
        # Детектор конца фразы спрашиваем раньше, чем истечёт silence_s — иначе смысла нет
        self.turn_detector = turn_detector
        self.turn_check_silence_s = min(float(turn_check_silence_s), silence_s)

        self._model, self._utils = _load_silero()
        self._model.eval()

        # Состояние
        # Хвост кадра короче CHUNK: ждёт следующий кадр (раньше дополнялся нулями — см. process_frame)
        self._carry = np.zeros(0, dtype=np.float32)
        self._speech_buffer: list[np.ndarray] = []
        self._speech_start: Optional[float] = None
        self._silence_samples: int = 0
        self._total_samples: int = 0
        # Для мягкой разрезки: счётчик фреймов с низкой prob
        self._low_prob_samples: int = 0
        # Детектор конца фразы спрашиваем один раз на сегмент: пока копится только тишина,
        # его ответ не изменится, а каждый вызов — это десятки миллисекунд в этом же потоке
        self._turn_asked: bool = False
        self.turn_cuts: int = 0
        # Черновик (п.5 выше): 0 — на этой паузе ещё не смотрели, 1 — смотрели, отдавать нечего
        # (обрывок короче min_speech_s), 2 — отдан, при продолжении речи его надо отменить
        self.speculate_silence_s = float(speculate_silence_s or 0.0)
        self.on_tentative = on_tentative
        self._draft_state: int = 0
        # Промежуточные куски (п.6): с какой длины речи отдан последний
        self.interim_every_s = float(interim_every_s or 0.0)
        self.on_interim = on_interim
        self._interim_at: float = 0.0
        # Обрывки речи короче min_speech_s выбрасываются молча — считаем их для итогов сессии
        self.short_dropped: int = 0
        self.short_dropped_s: float = 0.0
        # Запас для распознавания (SpeechSegment.asr_audio): тихие куски копятся в кольце, только пока фразы
        # нет; с началом речи они уходят в её pre_audio, и кольцо пустеет. Поэтому запас следующей фразы —
        # только звук после закрытия этой, а после разреза по длине посреди речи его нет вовсе
        self.pre_roll_n = int(max(0.0, float(pre_roll_s or 0.0)) * sample_rate)
        self.post_roll_n = int(max(0.0, float(post_roll_s or 0.0)) * sample_rate)
        self._ring: deque = deque(maxlen=-(-self.pre_roll_n // CHUNK) + 1 if self.pre_roll_n else 0)
        self._pre_audio: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Сброс состояния VAD (между сессиями)."""
        self._speech_buffer.clear()
        self._speech_start = None
        self._silence_samples = 0
        self._total_samples = 0
        self._low_prob_samples = 0
        self._turn_asked = False
        self._draft_state = 0
        self._interim_at = 0.0
        self._carry = np.zeros(0, dtype=np.float32)
        self._ring.clear()
        self._pre_audio = None
        self._model.reset_states()

    def process_frame(self, frame: np.ndarray) -> Optional[SpeechSegment]:
        """Обрабатывает один фрейм аудио.

        Silero принимает ровно CHUNK (512) сэмплов, а кадры приходят по 480 (30 мс — и стрим, и
        Discord). Раньше кадр дополнялся нулями до 512, и кусок С НУЛЯМИ уходил в буфер речи:
        whisper слышал 2 мс тишины каждые 30 мс. Замер 26.10 (whisper small, фразы нарезаны этим же
        детектором из кадров по 480): диалог самопроверки — совпадение с эталоном 65.0% → 73.6%;
        190 с шумного стрима — точность против дословной расшифровки 71.8% → 76.6% (с нулями whisper
        дописывал лишнее), полнота 60.6% → 58.8%. Теперь остаток кадра ждёт следующего: в модель и
        в речь идёт только настоящий звук.

        Args:
            frame: float32 массив любой длины

        Returns:
            SpeechSegment если сегмент завершён, иначе None. Если фраза закрылась посреди кадра,
            неразобранный хвост остаётся до следующего вызова, а не теряется.
        """
        frame = np.asarray(frame, dtype=np.float32)
        buf = np.concatenate([self._carry, frame]) if self._carry.size else frame
        # Время первого сэмпла buf: всё полученное минус то, что ещё не разобрано
        start = self._total_samples - self._carry.size
        self._total_samples += len(frame)
        full = len(buf) // CHUNK * CHUNK
        self._carry = buf[full:].copy()
        for i in range(0, full, CHUNK):
            segment = self._step(buf[i:i + CHUNK].copy(), (start + i) / self.sample_rate)
            if segment is not None:
                self._carry = buf[i + CHUNK:].copy()
                return segment
        return None

    def _step(self, chunk: np.ndarray, current_time: float) -> Optional[SpeechSegment]:
        """Один кусок CHUNK сэмплов: решение модели и состояние фразы. Сегмент — если фраза закрылась."""
        tensor = torch.from_numpy(chunk).float()
        prob = self._model(tensor, self.sample_rate).item()

        if prob >= self.threshold:
            # Речь
            if self._speech_start is None:
                self._speech_start = current_time
                if self._ring:
                    self._pre_audio = np.concatenate(self._ring)[-self.pre_roll_n:]
                    self._ring.clear()
            self._speech_buffer.append(chunk)
            self._silence_samples = 0
            # Речь продолжилась — на следующей паузе детектор спросим заново
            self._turn_asked = False
            # ...а отданный черновик устарел: итоговый сегмент будет длиннее
            if self._draft_state == 2 and self.on_tentative is not None:
                self.on_tentative(None)
            self._draft_state = 0

            # Мягкая разрезка: prob выше threshold, но ниже soft_cut_prob
            if prob < self.soft_cut_prob:
                self._low_prob_samples += len(chunk)
            else:
                self._low_prob_samples = 0

            speech_duration = sum(len(b) for b in self._speech_buffer) / self.sample_rate

            # Мягкая разрезка: сегмент длинный + микропауза (150мс+ пониженной prob)
            if (self.soft_cut_s > 0
                    and speech_duration >= self.soft_cut_s
                    and self._low_prob_samples / self.sample_rate >= 0.15):
                segment = self._finalize_segment()
                if segment is not None:
                    return segment

            # Жёсткий fallback
            if self.max_speech_s > 0 and speech_duration >= self.max_speech_s:
                segment = self._finalize_segment()
                if segment is not None:
                    return segment

            # Промежуточный кусок длинной фразы: всё сказанное с начала, фраза идёт дальше
            if (self.on_interim is not None and self.interim_every_s > 0
                    and speech_duration - self._interim_at >= self.interim_every_s):
                # По сетке 2.5 / 5.0 / 7.5 с: от точного момента отсчёт уползал бы на кадр с каждым куском
                self._interim_at = (speech_duration // self.interim_every_s) * self.interim_every_s
                part = self._peek_segment()
                if part is not None:
                    self.on_interim(part)
        else:
            # Тишина
            self._low_prob_samples = 0
            if self._speech_start is None and self.pre_roll_n:
                self._ring.append(chunk)          # возможный запас перед следующей фразой
            if self._speech_start is not None:
                self._speech_buffer.append(chunk)
                self._silence_samples += len(chunk)
                silence_now = self._silence_samples / self.sample_rate

                # Семантический срез: фраза уже звучит законченной — не ждём остаток паузы.
                # Спрашиваем один раз на паузу и только если речи набралось на реплику
                if (self.turn_detector is not None and not self._turn_asked
                        and self.turn_check_silence_s <= silence_now < self.silence_s):
                    self._turn_asked = True
                    speech_s = (sum(len(b) for b in self._speech_buffer)
                                - self._silence_samples) / self.sample_rate
                    if speech_s >= self.min_speech_s:
                        if self.turn_detector.is_complete(np.concatenate(self._speech_buffer)):
                            self.turn_cuts += 1
                            segment = self._finalize_segment()
                            if segment is not None:
                                return segment

                # Черновик: фраза не закрыта (детектор сказал «не закончено» или его нет),
                # остаток паузы всё равно ждать — пусть распознавание начнётся уже сейчас
                if (self.on_tentative is not None and self._draft_state == 0
                        and 0 < self.speculate_silence_s <= silence_now < self.silence_s):
                    draft = self._peek_segment()
                    self._draft_state = 2 if draft is not None else 1
                    if draft is not None:
                        self.on_tentative(draft)

                if silence_now >= self.silence_s:
                    # Пауза достаточно длинная — сегмент готов
                    segment = self._finalize_segment()
                    if segment is not None:
                        return segment

        return None

    def flush(self) -> Optional[SpeechSegment]:
        """Завершает текущий сегмент принудительно (конец сессии). Неразобранный хвост кадра
        (меньше 32 мс) выбрасывается — так же, как свой недобранный кадр выбрасывает вызывающий."""
        self._carry = np.zeros(0, dtype=np.float32)
        if self._speech_buffer and self._speech_start is not None:
            return self._finalize_segment()
        return None

    def _peek_segment(self) -> Optional[SpeechSegment]:
        """Сегмент из текущего буфера без сброса состояния. Его же отдаёт _finalize_segment:
        один код на черновик и итог — гарантия, что звук у них совпадает до сэмпла."""
        if not self._speech_buffer or self._speech_start is None:
            return None
        audio = np.concatenate(self._speech_buffer)

        # Отрезаем trailing silence; её начало (post_roll) — хвостовой запас для распознавания
        trim_samples = self._silence_samples
        tail_s = 0.0
        post = None
        if trim_samples > 0 and trim_samples < len(audio):
            post = audio[len(audio) - trim_samples:][:self.post_roll_n] if self.post_roll_n else None
            audio = audio[:-trim_samples]
            tail_s = trim_samples / self.sample_rate

        # Фильтр коротких сегментов — по самой речи, без запаса: щелчок с запасом длиннее не становится
        if len(audio) / self.sample_rate < self.min_speech_s:
            return None

        start = self._speech_start
        return SpeechSegment(
            audio=audio,
            start_time=start,
            end_time=start + len(audio) / self.sample_rate,
            sample_rate=self.sample_rate,
            tail_s=tail_s,
            pre_audio=self._pre_audio,
            post_audio=post,
        )

    def _finalize_segment(self) -> Optional[SpeechSegment]:
        """Собирает буфер в SpeechSegment и сбрасывает состояние."""
        if not self._speech_buffer:
            return None

        segment = self._peek_segment()
        if segment is None:
            speech = sum(len(b) for b in self._speech_buffer) - self._silence_samples
            if speech > 0:
                self.short_dropped += 1
                self.short_dropped_s += speech / self.sample_rate

        # Сброс
        self._speech_buffer.clear()
        self._speech_start = None
        self._silence_samples = 0
        self._low_prob_samples = 0
        self._turn_asked = False
        self._draft_state = 0
        self._interim_at = 0.0
        self._pre_audio = None          # иначе фраза без тишины перед ней (разрез по длине) взяла бы чужой запас
        self._model.reset_states()
        return segment
