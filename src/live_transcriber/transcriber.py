"""Транскрибация аудио через faster-whisper."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import numpy as np


# Известные галлюцинации Whisper (из обучающих данных YouTube)
HALLUCINATION_PATTERNS = [
    r"[Сс]убтитры\s*(сделал[аи]?|создал[аи]?|создавал[аи]?|подготовил[аи]?|выполнил[аи]?|редактировал[аи]?)",
    r"DimaTorzok",
    r"[Сс]убтитры\s+создавал",
    r"[Пп]родолжение\s+следует",
    r"[Сс]пасибо\s+за\s+(просмотр|подписку|внимание)",
    r"[Пп]одписывайтесь\s+на\s+канал",
    r"[Сс]тавьте\s+лайк",
    r"[Рр]едактор\s+субтитров",
    r"Amara\.org",
    r"subtitles?\s+by",
    r"[Мм]узыка",
    r"^\.\.\.$",
    r"^\.+$",
    # Японские галлюцинации Whisper (концовки YouTube-роликов из обучающих данных)
    r"ご視聴ありがとうございました",
    r"ご視聴ありがとうございます",
    r"チャンネル登録",
    r"高評価",
    r"最後まで(ご覧|見て)(いただき|くださり|くれて)",
    r"字幕",
    r"^おやすみなさい[。！]?$",
    r"^おしまい[。]?$",
]

# Минимальный порог уверенности (ниже = скорее всего галлюцинация)
MIN_LOG_PROB = -1.0


@dataclass
class WordInfo:
    """Слово с таймстемпом."""
    word: str
    start: float
    end: float


@dataclass
class TranscriptionResult:
    """Результат транскрибации одного сегмента."""
    text: str
    language: str
    start_time: float
    end_time: float
    confidence: float = 0.0
    words: list = None


class WhisperTranscriber:
    """Обёртка над faster-whisper для транскрибации аудио-сегментов."""

    def __init__(self, model_name: str = "large-v3", device: str = "cuda",
                 compute_type: str = "float16", language: str = "ru",
                 beam_size: int = 5, initial_prompt: str = ""):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.initial_prompt = initial_prompt or None
        self._model = None
        self._hallucination_re = re.compile(
            "|".join(HALLUCINATION_PATTERNS), re.IGNORECASE
        )

    def load(self) -> None:
        """Загружает модель (отложенная инициализация)."""
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000,
                   start_time: float = 0.0, end_time: float = 0.0) -> Optional[TranscriptionResult]:
        """Транскрибирует аудио-сегмент."""
        if self._model is None:
            self.load()

        lang = self.language if self.language != "auto" else None

        segments, info = self._model.transcribe(
            audio,
            language=lang,
            beam_size=self.beam_size,
            vad_filter=False,
            word_timestamps=True,
            initial_prompt=self.initial_prompt,
        )

        texts = []
        all_words = []
        total_prob = 0.0
        count = 0
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            # Фильтр по уверенности — очень низкая = галлюцинация
            if seg.avg_logprob < MIN_LOG_PROB:
                continue
            # Фильтр повторов (одно слово повторяется 3+ раз)
            if self._is_repetition(text):
                continue
            texts.append(text)
            total_prob += seg.avg_logprob
            count += 1
            if hasattr(seg, 'words') and seg.words:
                for w in seg.words:
                    all_words.append(WordInfo(word=w.word.strip(), start=w.start, end=w.end))
        full_text = " ".join(texts).strip()
        if not full_text:
            return None

        # Фильтр галлюцинаций по паттернам
        if self._is_hallucination(full_text):
            return None

        avg_confidence = (total_prob / count) if count > 0 else 0.0

        return TranscriptionResult(
            text=full_text,
            language=info.language if info.language else (self.language or "unknown"),
            start_time=start_time,
            end_time=end_time,
            confidence=avg_confidence,
            words=all_words if all_words else None,
        )

    def _is_hallucination(self, text: str) -> bool:
        """Проверяет текст на известные галлюцинации."""
        return bool(self._hallucination_re.search(text))

    @staticmethod
    def _is_repetition(text: str) -> bool:
        """Детектит бессмысленные повторы ('да да да да', 'ああああああ')."""
        words = text.lower().split()
        if len(words) >= 3 and len(set(words)) == 1:
            return True
        # Японский без пробелов: один символ/биграмма повторяется почти всю строку
        compact = text.replace(" ", "")
        if len(compact) >= 8:
            for n in (1, 2, 3):
                unit = compact[:n]
                if unit * (len(compact) // n) == compact[: n * (len(compact) // n)] and len(compact) // n >= 4:
                    return True
        return False
