"""Загрузка и валидация YAML-конфигурации."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class AudioConfig:
    device: Optional[str] = None
    sample_rate: int = 16000
    channels: int = 1
    block_ms: int = 30


@dataclass
class VADConfig:
    threshold: float = 0.2
    min_speech_s: float = 0.3
    silence_s: float = 0.5
    soft_cut_s: float = 5.0
    soft_cut_prob: float = 0.7
    max_speech_s: float = 15.0
    # Smart Turn v3: конец фразы по смыслу, а не по длине паузы (см. turn_detector.py).
    # Спрашиваем на паузе turn_check_silence_s и закрываем реплику, не дожидаясь silence_s
    turn_detection: bool = False
    turn_model: str = ""              # пусто = скачать smart-turn-v3.2 в кэш при первом запуске
    turn_threshold: float = 0.6       # вероятности поляризованы (~0.9 против ~0.15), 0.6 = консервативно
    turn_check_silence_s: float = 0.25
    turn_budget_ms: float = 120.0     # медленнее — детектор не оправдывает себя, выключаем. 0 = не проверять
    turn_provider: str = "auto"       # auto | cpu | cuda (cuda требует onnxruntime-gpu)
    # Запас исходного звука до и после фразы — только для распознавания (SpeechSegment.asr_audio):
    # детектор открывает фразу чуть позже начала слова. 0 = без запаса, как до 05.11
    pre_roll_s: float = 0.3
    post_roll_s: float = 0.3


@dataclass
class TranscriptionConfig:
    model: str = "large-v3"
    device: str = "auto"
    compute_type: str = "float16"
    language: str = "ru"
    beam_size: int = 5
    # "whisper" (faster-whisper) | "qwen3-asr" (пакет qwen-asr, точнее на японском, без подсказок)
    backend: str = "whisper"
    qwen_model: str = "Qwen/Qwen3-ASR-1.7B"
    # Подсказка Whisper: имена, термины, стиль. Сильно помогает с редкими словами (ホロライブ, 吾輩)
    initial_prompt: str = ""
    # Хвост предыдущей реплики в подсказке следующей. Помогает на связной речи (клипы), на стримах с ботом-озвучкой
    # чата ВРЕДИТ: whisper подгоняет звук под подсказку (проверено 09.09). По умолчанию выкл.
    rolling_context: bool = False
    rolling_tail_chars: int = 40
    # Максимум символов имён в подсказке whisper (остальное — только для LLM)
    prompt_max_chars: int = 110


@dataclass
class DiarizationConfig:
    # false = один говорящий, метка всегда "Stream" (для стримов; метки :1/:2/:3 по высоте голоса — шум)
    enabled: bool = True
    pitch_threshold: float = 0.30
    energy_weight: float = 0.2
    centroid_weight: float = 0.5
    max_speakers: int = 10
    memory_s: float = 300.0


@dataclass
class OutputConfig:
    dir: str = "./sessions"
    filename_template: str = "session_%Y%m%d_%H%M%S.json"
    console: bool = True
    rich_console: bool = True


@dataclass
class TranslationConfig:
    enabled: bool = False
    # "nllb" — локальная NMT (без контекста, слабая на сленге) | "llm" — LLM по OpenAI-API (LM Studio/OpenRouter)
    backend: str = "nllb"
    model: str = "facebook/nllb-200-distilled-600M"
    src_lang: str = "ja"
    tgt_lang: str = "ru"
    device: str = "auto"
    compute_type: str = "float16"
    num_beams: int = 2
    # Подмены ДО перевода (nllb) / словарь в промпте (llm). {"わらび": "Вараби"}
    glossary: dict = field(default_factory=dict)
    # Словарь игры: имя файла в glossaries/ («deadlock») или путь к .yaml. Пусто = без словаря.
    # Герои и объекты карты подсказываются переводчику в обе стороны; в whisper не идут
    game: str = ""
    # Имена для ПЕРЕВОДА, как в поле окна «Имена и термины»: «わらび=Вараби, クロッくん96».
    # В отличие от transcription.initial_prompt в распознавание не попадают: подсказку whisper
    # вставляет в текст вместо неразборчивого звука (09.10 — 24 таких реплики)
    terms: str = ""
    # Кэш коротких реплик (≤ N символов): повтор отдаётся мгновенно и бесплатно. 0 = выключить.
    # Длинные фразы не кэшируются — их смысл зависит от контекста разговора
    cache_max_chars: int = 24
    # --- backend: llm
    llm_base_url: str = "http://localhost:1234/v1"
    llm_model: str = ""              # пусто = первая модель, которую отдаёт сервер
    # OpenRouter: провайдер, которого спрашивать первым («google-ai-studio»). Пусто = как решит
    # OpenRouter. Запасные разрешены всегда. Для локального сервера (LM Studio) не используется
    llm_provider: str = ""
    llm_api_key_env: str = ""        # имя переменной окружения с ключом (OpenRouter: OPENROUTER_API_KEY)
    llm_context_lines: int = 6       # сколько прошлых реплик показывать модели
    llm_temperature: float = 0.2
    llm_timeout_s: float = 20.0
    # Описание стрима для промпта: кто говорит, о чём, какая игра
    domain: str = ""


@dataclass
class SpeakerConfig:
    """Фильтр «только голос стримера»: сегменты, не похожие на отпечаток, не распознаются."""
    enabled: bool = False
    # Файл профиля (profiles/<имя>.json). Пусто = фильтр не работает, даже если enabled
    profile: str = ""
    # Косинусная похожесть 0..1 (максимум по окнам 2.5 с внутри сегмента). Чистый голос стримера ~0.5-0.75,
    # чистая бот-озвучка ~0.2-0.35, смешанные сегменты — между. 0.30 режет только чистую озвучку (замер 09.09)
    threshold: float = 0.35
    # Сегменты короче — не проверяем: на 1 с вектор ненадёжен, а терять «はい» не страшно
    min_check_s: float = 1.2
    enroll_seconds: float = 20.0
    profiles_dir: str = "profiles"
    model_dir: str = "models"


@dataclass
class TwitchConfig:
    """Чат Twitch по IRC (без токена): время сообщения = момент, когда бот его озвучит на стриме."""
    enabled: bool = False
    channel: str = ""
    # Задержка стрима относительно чата: видео Twitch отстаёт на 2-6 с (low latency ~2-3), плюс бот стартует не сразу
    delay_s: float = 4.0
    # Окно после ожидаемого начала озвучки, в котором сегмент считается «чатовым» (плюс длительность озвучки)
    window_after_s: float = 3.0
    # Насколько ужесточить/смягчить порог голоса для сегментов с чатом / без
    threshold_boost: float = 0.10
    threshold_relax: float = 0.05
    # Без профиля голоса: сегменты в окне чата просто пропускаются
    drop_without_profile: bool = True
    # Показывать сообщения чата в логе (серым)
    show_chat: bool = False


@dataclass
class DiscordConfig:
    """Голосовой бот Discord: отдельный поток на участника, перевод с подписью, кто говорит."""
    # "bot" — отдельный бот в канале (нужны права на сервере) | "local" — без бота: звук с аудиоустройств
    # ноута через Voicemeeter, озвучка в виртуальный микрофон. Подстроки имён устройств (python -m ... --list-devices)
    mode: str = "bot"
    local_discord_in: str = "Voicemeeter Aux Output"   # устройство записи, куда Voicemeeter отдаёт звук Discord (B2)
    local_mic_in: str = ""                               # твой микрофон; пусто = микрофон по умолчанию
    local_tts_out: str = "Voicemeeter Input"             # устройство вывода, откуда озвучка идёт в виртуальный микрофон (B1)
    # Усиление микрофона для распознавания: 0 = автоматическое (тихие микрофоны), 1 = как есть, 4 = в 4 раза
    local_mic_gain: float = 0.0
    # Ширина поиска whisper на МОЕЙ речи. Короткую реплику («купи слона», 0.9 с) модель угадывает
    # хуже длинной — контекста мало, и при beam 3 подменяет слова, хотя длинные фразы при той же
    # громкости слышит верно. Моя речь уходит в синтез, ошибка слышна собеседнику: тут не жалеем
    # ~0.1 с. 0 = как в transcription.beam_size
    mine_beam_size: int = 5
    # --- Различение голосов собеседников (только локальный режим: Voicemeeter отдаёт всех одним
    # потоком). Nemotron-3-Diarization, ONNX ~115-190 МБ качается при первом запуске.
    # На CPU один вызов идёт больше секунды — включать только при onnxruntime-gpu
    peer_diarization: bool = False
    peer_diar_variant: str = "auto"    # auto | fp16 (CUDA) | int8 | fp32
    peer_diar_provider: str = "auto"   # auto | cuda | cpu
    peer_diar_threshold: float = 0.5   # ниже — чаще находит второй голос, но и чаще путает
    token_env: str = "DISCORD_BOT_TOKEN"
    # Автовход в канал при старте (id голосового канала). 0 = ждать /join
    channel_id: int = 0
    # Твой user_id: твоя речь не переводится на русский (шаг 2: ru→ja озвучка)
    my_user_id: int = 0
    my_lang: str = "ru"
    translate_me: bool = False
    # Язык участников по умолчанию и поимённо: {"123456789": "ja"}
    default_lang: str = "ja"
    user_langs: dict = field(default_factory=dict)
    # --- шаг 2: твоя речь (my_lang) → японский → бот озвучивает в канале
    speak: bool = False
    # Пауза, после которой твоя фраза считается законченной (с). Больше = целые фразы, но дольше ждать
    my_silence_s: float = 0.8
    # Спекулятивный старт: на паузе vad.turn_check_silence_s, если фраза ещё не закрыта, whisper и
    # перевод запускаются сразу, пока досиживается my_silence_s. Договорил — результат выбрасывается.
    # Звук тот же, поэтому качество то же; цена — лишний запрос перевода на ложных паузах
    speculate: bool = True
    # Промежуточные субтитры: пока собеседник говорит длинную фразу, каждые N секунд показывать
    # перевод уже сказанного (тусклее, с «…»), итог встаёт на его место. 0 = выключено
    peer_interim_s: float = 0.0
    # Общий контекст разговора: сколько последних реплик другой стороны (не старше минуты) видит
    # переводчик. subtitle_context — перевод собеседников (субтитры) видит мои слова,
    # voice_context — перевод моей речи (голос) видит слова собеседников. 0 = выключено
    subtitle_context: int = 0
    voice_context: int = 0
    # Перевод ru→ja: Gemini через OpenRouter (локальный Qwen ломает игровые термины). Ключ — OPENROUTER_API_KEY
    to_ja_base_url: str = "https://openrouter.ai/api/v1"
    to_ja_model: str = "google/gemini-3.8-flash"
    to_ja_provider: str = ""         # как translation.llm_provider, для перевода своей речи
    to_ja_api_key_env: str = "OPENROUTER_API_KEY"
    to_ja_domain: str = "Голосовой чат в игре Deadlock, собеседница — японская стримерша."
    # VOICEVOX: локальный движок озвучки, http://127.0.0.1:50021. Голос — по имени (подстрока) или id стиля
    # "voicevox" — готовые голоса (нужен запущенный VOICEVOX) | "qwen" — клон своего голоса (Qwen3-TTS 0.6B, GPU, pip install qwen-tts)
    tts_backend: str = "voicevox"
    # Клон: запись голоса 20-30 с (wav/m4a) и её текст (файл .txt рядом с тем же именем или tts_ref_text)
    tts_ref_audio: str = "profiles/dmitriy_ref.wav"
    tts_ref_text: str = ""
    tts_model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    # true = клон с текстом записи (ICL, точнее манера, но с русской записью под японский часто не ставит конец фразы)
    tts_icl: bool = False
    tts_url: str = "http://127.0.0.1:50021"
    tts_speaker: int = 13
    tts_speaker_name: str = "青山龍星"
    tts_speed: float = 1.1
    # Громкость клона в канале: 1.0 = как синтезировано, 2.0 = вдвое громче, 0.5 = тише.
    # Собеседник слышит тебя ровно так — своей регулировки у него нет
    tts_volume: float = 1.0
    # Нормализация громкости клона: каждую фразу тянем пиком к этому уровню (дБ, 0 = максимум
    # без запаса). Синтез отдаёт фразы тихими и неровными, поэтому один множитель не спасает.
    # null в yaml = не трогать уровень, играть как синтезировалось
    tts_target_db: float = -3.0
    # Потоковый синтез: играть фразу кусками, не дожидаясь конца генерации. Срезает 1-3 с
    # задержки на длинных репликах. Требует faster-qwen3-tts. Платим за это тем, что уровень
    # фразы берётся по её началу, а хвостовая тишина не срезается
    tts_streaming: bool = False
    tts_stream_chunk: int = 6        # кодек-шагов в куске (12 = 1 с звука); меньше = раньше заговорит
    tts_prebuffer_s: float = 0.6     # сколько звука накопить перед началом; меньше = быстрее, но рискуем заиканием


@dataclass
class OverlayConfig:
    enabled: bool = False
    lines: int = 3
    font_size: int = 28
    font: str = "Segoe UI"
    # Показывать японский оригинал мелким шрифтом над переводом
    show_original: bool = True
    # Сколько секунд строка живёт без новых реплик, потом гаснет. 0 = не гасить
    fade_s: float = 8.0
    # Позиция: "bottom" | "top"
    position: str = "bottom"
    # Отступ от края экрана (px) и ширина окна в долях экрана
    margin_px: int = 80
    width_ratio: float = 0.8
    # Подпись и цвет метки в углу экрана. Когда запущено несколько переводчиков сразу,
    # одинаковые плашки не различить — какая чья. Цвет в формате #rrggbb
    badge_text: str = "субтитры"
    badge_color: str = "#c8ff4d"
    # Где окно субтитров запоминает своё место (рядом с конфигами). У окна стрима и окна Discord файлы
    # разные: 06.11 при двух окнах сразу общий файл ставил одни субтитры ровно поверх других
    state_file: str = "overlay_state.json"
    # Пока место не запомнено: на сколько высот окна поднять над обычным местом. 0 — у края экрана,
    # у Discord 1 — над субтитрами стрима
    stack: int = 0
    # Стрим: пока стример говорит длинную фразу, каждые N секунд показывать перевод уже сказанного
    # (тусклее, с «…»), итог встаёт на его место. 0 = выключено. В Discord — discord.peer_interim_s
    interim_s: float = 0.0


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    speaker: SpeakerConfig = field(default_factory=SpeakerConfig)
    twitch: TwitchConfig = field(default_factory=TwitchConfig)
    discord: DiscordConfig = field(default_factory=DiscordConfig)
    # Личный конфиг (config-my-*.yaml) ложится поверх пресета: какой пресет взят за основу и какие
    # его настройки личный файл меняет («секция.ключ») — это печатается при старте
    source_preset: str = ""
    overrides: list = field(default_factory=list)
    unknown: list = field(default_factory=list)     # ключи, которых программа не знает (unknown_line)


SECTIONS = {"audio": AudioConfig, "vad": VADConfig, "transcription": TranscriptionConfig,
            "diarization": DiarizationConfig, "output": OutputConfig, "translation": TranslationConfig,
            "overlay": OverlayConfig, "speaker": SpeakerConfig, "twitch": TwitchConfig, "discord": DiscordConfig}


def _unknown_keys(raw: dict) -> list[str]:
    """«секция.ключ» и секции, которых программа не знает. _merge их молча выкидывает, и опечатка
    в личном конфиге (my_silense_s) не применялась, а в списке «твои настройки» выглядела своей."""
    out = []
    for sec, vals in (raw or {}).items():
        dc = SECTIONS.get(sec)
        if dc is None:
            out.append(sec)
        elif isinstance(vals, dict):
            out += [f"{sec}.{k}" for k in vals if k not in dc.__dataclass_fields__]
    return out


def unknown_line(cfg) -> str:
    """Строка для лога о неизвестных ключах конфига; пусто, если таких нет."""
    unknown = list(getattr(cfg, "unknown", []) or [])
    if not unknown:
        return ""
    return ("ВНИМАНИЕ: в конфиге нет таких настроек, они не применяются (опечатка или устарели): "
            + ", ".join(unknown))


def _merge(dc_class, data: dict):
    """Создаёт dataclass из словаря, игнорируя лишние ключи."""
    if not data:
        return dc_class()
    valid = {f.name for f in dc_class.__dataclass_fields__.values()}
    return dc_class(**{k: v for k, v in data.items() if k in valid})


def base_preset(path: str | Path) -> Optional[Path]:
    """Пресет из репо под личным конфигом: config-my-discord.yaml → config-discord.yaml."""
    p = Path(path)
    if not p.name.startswith("config-my-"):
        return None
    base = p.with_name("config-" + p.name[len("config-my-"):])
    return base if base.exists() else None


def overlay_config(base: dict, mine: dict) -> tuple[dict, list[str]]:
    """Личные настройки поверх пресета. Секции объединяются по ключам, значение из личного файла
    заменяет пресетное целиком (словари и списки тоже: glossary из личного файла — весь glossary).
    Возвращает итог и список «секция.ключ», где личное значение отличается от пресета.

    Зачем. Личный файл был копией пресета, и программа читала только его: всё, что пресет получал
    потом, до человека не доходило (21.10: словарь Deadlock у Димы был выключен, плашка — зелёная).
    Теперь из личного файла берётся только то, что в нём есть, остальное — из свежего пресета.
    """
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in (base or {}).items()}
    changed = []
    for sec, vals in (mine or {}).items():
        if isinstance(vals, dict) and isinstance(out.get(sec), dict):
            for k, v in vals.items():
                if out[sec].get(k, object()) != v:
                    changed.append(f"{sec}.{k}")
                out[sec][k] = v
        else:
            if out.get(sec, object()) != vals:
                changed.append(sec)
            out[sec] = vals
    return out, changed


def load_config(path: str | Path = "config.yaml", resolve_device: bool = True) -> AppConfig:
    """Загружает конфиг из YAML-файла, дополняя дефолтами. Личный config-my-*.yaml — поверх пресета.

    resolve_device=False — не спрашивать torch про GPU: окну, которому нужны только значения по
    умолчанию (модель, игра), незачем ждать несколько секунд импорта torch при открытии."""
    p = Path(path)
    if not p.exists():
        return AppConfig()

    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    base, changed = base_preset(p), []
    if base is not None:
        with open(base, "r", encoding="utf-8") as f:
            raw, changed = overlay_config(yaml.safe_load(f) or {}, raw)

    cfg = AppConfig(**{sec: _merge(dc, raw.get(sec)) for sec, dc in SECTIONS.items()})
    cfg.unknown = _unknown_keys(raw)
    if base is not None:
        cfg.source_preset = base.name
        cfg.overrides = changed


    # auto device -> cuda/cpu
    if resolve_device and "auto" in (cfg.transcription.device, cfg.translation.device):
        try:
            import torch
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            resolved = "cpu"
        if cfg.transcription.device == "auto":
            cfg.transcription.device = resolved
        if cfg.translation.device == "auto":
            cfg.translation.device = resolved

    return cfg
