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
    # Титры-галлюцинации whisper по-японски (полная форма). Короткие фразы см. JA_SHORT_HALLUCINATIONS
    r"^字幕[:：]",
    r"字幕(製作|作成|提供|翻訳)",
    r"^翻訳[:：]",
]

# Японские концовки роликов, которые whisper дописывает в тишине. Реальная речь тоже может их содержать
# («高評価お願いします» стример говорит сам), поэтому режем ТОЛЬКО короткие сегменты, где кроме них ничего нет.
JA_SHORT_HALLUCINATIONS = [
    r"ご視聴ありがとうございま(した|す)",
    r"チャンネル登録",
    r"高評価",
    r"最後まで(ご覧|見て)(いただき|くださり|くれて)",
    r"^おやすみなさい[。！]?$",
    r"^おしまい[。]?$",
]
JA_SHORT_MAX_CHARS = 22

# Минимальный порог уверенности (ниже = скорее всего галлюцинация)
MIN_LOG_PROB = -1.0

# Почему распознавание выкинуло фразу (last_reject) или её кусок (last_drops) — для итогов сессии.
# Раньше всё это пропадало молча: стрим 09.10 показал ~45% сказанного, и не понять было, где остальное
REJECT_EMPTY = "ничего не расслышал"
REJECT_LOWCONF = "низкая уверенность"
REJECT_LOOP = "петля повторов"
REJECT_HALLUCINATION = "галлюцинация"
REJECT_ECHO = "повтор прошлой фразы"
REJECT_PROMPT_ECHO = "эхо подсказки"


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
                 beam_size: int = 5, initial_prompt: str = "",
                 rolling_context: bool = True, rolling_tail_chars: int = 40,
                 prompt_max_chars: int = 110):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.initial_prompt = initial_prompt or None
        # Скользящий контекст: хвост предыдущей реплики подаётся в подсказку следующей.
        # Whisper тогда реже рвёт слова на стыках сегментов и держит имена. Сброс — reset_context().
        self.rolling_context = rolling_context
        self.rolling_tail_chars = rolling_tail_chars
        # Whisper держит ~220 токенов подсказки; длинная подсказка начинает «подгонять» звук под текст.
        # Имена режем до prompt_max_chars (первые — важнее), хвост контекста — до rolling_tail_chars.
        self.prompt_max_chars = prompt_max_chars
        self._last_text: str = ""
        self._model = None
        self._hallucination_re = re.compile(
            "|".join(HALLUCINATION_PATTERNS), re.IGNORECASE
        )
        self._ja_short_re = re.compile("|".join(JA_SHORT_HALLUCINATIONS))
        # После каждого transcribe: почему фраза выкинута целиком (пусто — не выкинута) и сколько
        # секунд её кусков отсеяно по причинам, если сама фраза осталась
        self.last_reject: str = ""
        self.last_drops: dict = {}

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
            # Пословные метки времени — отдельный проход выравнивания на каждой фразе, а сами
            # метки нигде дальше не используются (WordInfo только собирается). Текст от них не
            # зависит: его даёт тот же поиск по лучу. Выключено ради задержки
            word_timestamps=False,
            initial_prompt=self._build_prompt(),
        )

        self.last_reject, self.last_drops = "", {}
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
                self._note_drop(REJECT_LOWCONF, seg)
                continue
            # Фильтр повторов (одно слово повторяется 3+ раз)
            if self._is_repetition(text):
                self._note_drop(REJECT_LOOP, seg)
                continue
            texts.append(text)
            total_prob += seg.avg_logprob
            count += 1
            if hasattr(seg, 'words') and seg.words:
                for w in seg.words:
                    all_words.append(WordInfo(word=w.word.strip(), start=w.start, end=w.end))
        full_text = " ".join(texts).strip()
        if not full_text:
            # Не осталось ничего: whisper не услышал слов или все куски отсеяны фильтрами выше
            self.last_reject = (max(self.last_drops, key=self.last_drops.get) if self.last_drops
                                else REJECT_EMPTY)
            return None

        # Фильтр галлюцинаций по паттернам
        if self._is_hallucination(full_text):
            self._last_text = ""
            self.last_reject = REJECT_HALLUCINATION
            return None
        # Эхо подсказки: whisper иногда переписывает контекст вместо аудио — не тащим дальше
        if self._last_text and full_text in self._last_text:
            self._last_text = ""
            self.last_reject = REJECT_ECHO
            return None

        avg_confidence = (total_prob / count) if count > 0 else 0.0
        if self._echoes_prompt(full_text, avg_confidence):
            self._last_text = ""
            self.last_reject = REJECT_PROMPT_ECHO
            return None
        self._last_text = full_text

        return TranscriptionResult(
            text=full_text,
            language=info.language if info.language else (self.language or "unknown"),
            start_time=start_time,
            end_time=end_time,
            confidence=avg_confidence,
            words=all_words if all_words else None,
        )

    def _note_drop(self, reason: str, seg) -> None:
        """Кусок фразы отсеян: копим его секунды по причине (whisper даёт начало и конец куска)."""
        dur = max(0.0, float(getattr(seg, "end", 0.0) or 0.0) - float(getattr(seg, "start", 0.0) or 0.0))
        self.last_drops[reason] = self.last_drops.get(reason, 0.0) + dur

    # Подсказку whisper модель выдаёт за расшифровку, когда звук короткий или неразборчивый.
    # В сессии клиента 09.10 так пролезли 24 реплики «おわらび、デッドロック。» — это слово
    # в слово initial_prompt, и все с уверенностью ниже −0.6. Отрезаем именно такие:
    # уверенный повтор подсказки (человек правда назвал имя) при этом остаётся
    PROMPT_ECHO_CONF = -0.55

    def _echoes_prompt(self, text: str, avg_logprob: float) -> bool:
        prompt = (self.initial_prompt or "").strip()
        if not prompt or avg_logprob > self.PROMPT_ECHO_CONF:
            return False
        norm = lambda s: re.sub(r"[\s、。,.!?！？~〜ー]+", "", s)        # noqa: E731
        t, p = norm(text), norm(prompt)
        if not t or not p:
            return False
        # Текст целиком лежит внутри подсказки (или наоборот) и ничего своего не добавляет
        return (t in p or p in t) and len(t) <= len(p) + 2

    def _is_hallucination(self, text: str) -> bool:
        """Известные галлюцинации: полные паттерны всегда, японские концовки — только в коротких сегментах."""
        if self._hallucination_re.search(text):
            return True
        compact = text.replace(" ", "")
        return len(compact) <= JA_SHORT_MAX_CHARS and bool(self._ja_short_re.search(compact))

    def _build_prompt(self) -> Optional[str]:
        """Имена/термины (обрезанные) + хвост предыдущей реплики. Лимит промпта whisper ~224 токена."""
        parts = []
        if self.initial_prompt:
            names = self.initial_prompt
            if len(names) > self.prompt_max_chars:
                cut = names[: self.prompt_max_chars]
                names = cut[: cut.rfind("、") + 1] if "、" in cut else cut
            parts.append(names)
        if self.rolling_context and self._last_text:
            parts.append(self._last_text[-self.rolling_tail_chars:])
        return " ".join(parts) if parts else None

    def reset_context(self) -> None:
        self._last_text = ""

    @staticmethod
    def _is_repetition(text: str) -> bool:
        """Детектит петли whisper: «да да да да», «ああああああ», «アスカナ、アスカナ、アスカナ…»."""
        words = text.lower().split()
        if len(words) >= 3 and len(set(words)) == 1:
            return True
        # Повтор слова/фразы через разделители: 4+ одинаковых подряд или почти всё — одно и то же
        tokens = [t for t in re.split(r"[、,。．.\s！!？?]+", text) if t]
        if len(tokens) >= 4:
            run = 1
            for a, b in zip(tokens, tokens[1:]):
                run = run + 1 if a == b else 1
                if run >= 4:
                    return True
            if len(tokens) >= 6 and len(set(tokens)) / len(tokens) < 0.3:
                return True
        # Японский без пробелов: один символ/биграмма/триграмма повторяется почти всю строку
        compact = text.replace(" ", "")
        if len(compact) >= 8:
            for n in (1, 2, 3, 4, 5):
                unit = compact[:n]
                reps = len(compact) // n
                if reps >= 4 and unit * reps == compact[: n * reps]:
                    return True
        return False


# Названия языков, как их ждёт Qwen3-ASR
QWEN_LANG = {"ja": "Japanese", "ru": "Russian", "en": "English", "ko": "Korean", "zh": "Chinese",
             "de": "German", "fr": "French", "es": "Spanish"}


class Qwen3ASRTranscriber:
    """Qwen3-ASR (пакет qwen-asr, оффлайн через transformers). Тот же интерфейс, что у WhisperTranscriber.

    По бенчмаркам 2026 на японском точнее whisper large-v3-turbo (CER 0.14 vs 0.18).
    Подсказки (initial_prompt) не поддерживает — имена восстанавливает LLM-переводчик.
    Установка: pip install qwen-asr. VRAM ~4 ГБ в bf16.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-ASR-1.7B", device: str = "cuda",
                 language: str = "ja", max_new_tokens: int = 256, **_ignored):
        self.model_name = model_name
        self.device = device
        self.language = language
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._hallucination_re = re.compile("|".join(HALLUCINATION_PATTERNS), re.IGNORECASE)
        self._ja_short_re = re.compile("|".join(JA_SHORT_HALLUCINATIONS))
        self.last_reject: str = ""          # как у WhisperTranscriber; кусков фразы этот движок не отдаёт
        self.last_drops: dict = {}

    def load(self) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        dev = "cuda:0" if self.device.startswith("cuda") else "cpu"
        self._model = Qwen3ASRModel.from_pretrained(
            self.model_name,
            dtype=torch.bfloat16 if dev.startswith("cuda") else torch.float32,
            device_map=dev,
            max_inference_batch_size=1,
            max_new_tokens=self.max_new_tokens,
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000,
                   start_time: float = 0.0, end_time: float = 0.0) -> Optional[TranscriptionResult]:
        if self._model is None:
            self.load()
        lang = None if self.language == "auto" else QWEN_LANG.get(self.language, self.language)
        audio = np.asarray(audio, dtype=np.float32)
        self.last_reject = ""
        results = self._model.transcribe(audio=(audio, sample_rate), language=lang)
        text = (results[0].text or "").strip() if results else ""
        if not text:
            self.last_reject = REJECT_EMPTY
            return None
        if WhisperTranscriber._is_repetition(text):
            self.last_reject = REJECT_LOOP
            return None
        if self._hallucination_re.search(text) or (
            len(text) <= JA_SHORT_MAX_CHARS and self._ja_short_re.search(text)
        ):
            self.last_reject = REJECT_HALLUCINATION
            return None
        return TranscriptionResult(
            text=text,
            language=(results[0].language or self.language or "unknown"),
            start_time=start_time,
            end_time=end_time,
            confidence=0.0,
        )


def make_transcriber(cfg_t):
    """Фабрика по transcription.backend: 'whisper' (по умолчанию) или 'qwen3-asr'."""
    backend = getattr(cfg_t, "backend", "whisper")
    if backend == "qwen3-asr":
        return Qwen3ASRTranscriber(
            model_name=getattr(cfg_t, "qwen_model", "Qwen/Qwen3-ASR-1.7B"),
            device=cfg_t.device, language=cfg_t.language,
        )
    return WhisperTranscriber(
        model_name=cfg_t.model, device=cfg_t.device, compute_type=cfg_t.compute_type,
        language=cfg_t.language, beam_size=cfg_t.beam_size,
        initial_prompt=getattr(cfg_t, "initial_prompt", ""),
        rolling_context=getattr(cfg_t, "rolling_context", True),
        rolling_tail_chars=getattr(cfg_t, "rolling_tail_chars", 40),
        prompt_max_chars=getattr(cfg_t, "prompt_max_chars", 110),
    )
