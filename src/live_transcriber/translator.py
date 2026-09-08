"""Перевод сегментов через NLLB-200 (прямая пара, без pivot через английский).

Почему NLLB, а не general-LLM: Perevodytel на Qwen3 4B галлюцинировал, OPUS через EN
терял смысл дважды. NLLB-200 — специализированная NMT с прямой парой jpn_Jpan→rus_Cyrl.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from typing import Optional


# Коды языков NLLB (FLORES-200) для удобных алиасов в конфиге
LANG_ALIASES = {
    "ja": "jpn_Jpan", "jp": "jpn_Jpan",
    "ru": "rus_Cyrl",
    "en": "eng_Latn",
    "ko": "kor_Hang",
    "zh": "zho_Hans",
}

# Реплики, которые переводить бессмысленно (междометия, смех). Пропускаем как есть.
SKIP_RE = re.compile(r"^[\s\.\,\!\?、。！？…ー〜~wWｗ笑]*$")

# Короткие реплики, на которых NMT дофантазирует («はい» → «Да, я знаю.»).
# Переводим таблицей, минуя модель. Ключ — без знаков препинания.
SHORT_MAP_JA_RU = {
    "はい": "Да", "うん": "Ага", "ええ": "Да", "いや": "Нет", "いいえ": "Нет",
    "そう": "Ну да", "そうそう": "Точно", "そうですね": "Да уж", "そうなんだ": "Вот как",
    "なるほど": "Понятно", "まじ": "Серьёзно?", "マジで": "Серьёзно?", "やばい": "Жесть",
    "ありがとう": "Спасибо", "ありがとうございます": "Спасибо", "ごめん": "Прости",
    "すごい": "Круто", "えっ": "Э?", "え": "Э?", "あっ": "А!", "おっ": "О!",
    "よし": "Так", "おけ": "Ок", "オッケー": "Ок", "OK": "Ок", "了解": "Понял",
    "こんばんは": "Добрый вечер", "こんにちは": "Привет", "おつかれ": "Спасибо за стрим",
    "お疲れ様": "Спасибо за стрим", "お疲れ様でした": "Спасибо за стрим",
    "行くよ": "Иду", "行こう": "Погнали", "待って": "Подожди", "ちょっと待って": "Подожди-ка",
    "死んだ": "Умерла", "やられた": "Убили", "きた": "Пришёл", "来た": "Пришёл",
}
_PUNCT_RE = re.compile(r"[\s\.\,\!\?、。！？…ー〜~]+$")

# Границы предложений (яп. и лат. знаки). NLLB часто переводит только первое
# предложение из нескольких, поэтому режем и переводим по одному.
SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*")


def to_nllb_code(lang: str) -> str:
    return LANG_ALIASES.get(lang.lower(), lang)


class NLLBTranslator:
    """Обёртка над transformers для NLLB-200.

    Потокобезопасна: generate() под локом, чтобы worker и overlay не дрались за GPU.
    """

    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M",
                 src_lang: str = "ja", tgt_lang: str = "ru",
                 device: str = "auto", compute_type: str = "float16",
                 num_beams: int = 2, max_new_tokens: int = 200,
                 glossary: Optional[dict[str, str]] = None,
                 cache_size: int = 512):
        self.model_name = model_name
        self.src_lang = to_nllb_code(src_lang)
        self.tgt_lang = to_nllb_code(tgt_lang)
        self.device = device
        self.compute_type = compute_type
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.glossary = glossary or {}

        self._model = None
        self._tokenizer = None
        self._tgt_token_id: Optional[int] = None
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._cache_size = cache_size
        self._short_map = SHORT_MAP_JA_RU if (self.src_lang, self.tgt_lang) == ("jpn_Jpan", "rus_Cyrl") else {}

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }.get(self.compute_type, torch.float16)
        # fp16 на CPU не поддерживается для generate — деградируем в bf16
        if self.device == "cpu" and dtype == torch.float16:
            dtype = torch.bfloat16

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, src_lang=self.src_lang)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name, torch_dtype=dtype, low_cpu_mem_usage=True,
        ).to(self.device).eval()
        self._tgt_token_id = self._tokenizer.convert_tokens_to_ids(self.tgt_lang)

        # В generation_config NLLB зашит max_length=200; вместе с нашим max_new_tokens
        # transformers на каждый вызов пишет предупреждение. Сбрасываем в дефолт (20) —
        # лимит всё равно задаёт max_new_tokens.
        gen_cfg = getattr(self._model, "generation_config", None)
        if gen_cfg is not None:
            gen_cfg.max_length = 20
        try:
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
        except Exception:  # noqa: BLE001
            pass

    @property
    def loaded(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------- translate
    def translate(self, text: str) -> str:
        """Переводит одну реплику. Пустой/бессмысленный ввод возвращает как есть."""
        text = text.strip()
        if not text or SKIP_RE.match(text):
            return text
        if self._model is None:
            self.load()

        cached = self._cache.get(text)
        if cached is not None:
            self._cache.move_to_end(text)
            return cached

        src = self._apply_glossary(text)
        sentences = [s for s in SENT_SPLIT_RE.split(src) if s and not SKIP_RE.match(s)]
        if len(sentences) <= 1:
            out = self._translate_one(src)
        else:
            out = " ".join(self._translate_one(s) for s in sentences)

        self._cache[text] = out
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return out

    def _translate_one(self, sentence: str) -> str:
        """Одно предложение: таблица коротких реплик, иначе модель."""
        key = _PUNCT_RE.sub("", sentence.strip())
        short = self._short_map.get(key)
        if short is not None:
            tail = sentence.strip()[len(key):]
            return short + ("!" if "！" in tail or "!" in tail else "?" if "？" in tail or "?" in tail else "")
        with self._lock:
            return self._generate(sentence)

    def _generate(self, text: str) -> str:
        import torch

        inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            ids = self._model.generate(
                **inputs,
                forced_bos_token_id=self._tgt_token_id,
                num_beams=self.num_beams,
                max_new_tokens=self.max_new_tokens,
                # Повторы — типичный сбой NMT на обрывках речи; душим
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
            )
        return self._tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def _apply_glossary(self, text: str) -> str:
        """Подмена ников/терминов ДО перевода: NLLB копирует незнакомую кириллицу как есть."""
        for src, dst in self.glossary.items():
            if src in text:
                text = text.replace(src, dst)
        return text
