"""Discord-бот: живой перевод голосового канала. Отдельный поток на участника → VAD → ASR → LLM → оверлей.

Зачем отдельно от loopback: Discord отдаёт голос КАЖДОГО участника отдельно (user_id известен),
значит нет наложенных голосов и не нужна диаризация. Кто говорит — подписано.

Зависимости: pip install "discord.py[voice]" discord-ext-voice-recv
Запуск:      python -m live_transcriber.discord_bot -c config-discord.yaml
Команды в Discord (slash): /join — зайти в твой голосовой канал, /leave — выйти.
Токен: переменная окружения из discord.token_env (по умолчанию DISCORD_VOICE_BOT_TOKEN).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import AppConfig, load_config, unknown_line
from .diarizer import SpeakerSegment
from .gpu_memory import release_gpu_memory
from .output import SessionOutput
from .overlay import SubtitleOverlay
from .session_stats import SessionStats, ago, net_line, probe_connection
from .transcriber import make_transcriber
from .vad import SileroVAD, SpeechSegment

DISCORD_SR = 48000     # decoded Opus из Discord: 48 кГц, стерео, int16
TARGET_SR = 16000
FRAME = 480            # 30 мс при 16 кГц — то, что ждёт Silero VAD
LOCAL_PEER_ID = -1     # локальный режим: «собеседник» = всё, что играет Discord
LOCAL_ME_ID = -2       # локальный режим: мой микрофон
SILENCE_DB = -50.0     # тише — не распознаём: щелчок или уведомление, whisper на них сочиняет слова
DIALOG_WINDOW_S = 60.0  # реплики старше минуты в общий контекст не идут: разговор уже о другом
STOP_WAIT_S = 5.0      # сколько Стоп ждёт потоки: озвучку — доиграть фразу, рабочий — дописать реплику


def _rms_db(audio) -> float:
    a = np.asarray(audio, dtype=np.float32)
    return 20 * np.log10(float(np.sqrt((a * a).mean())) + 1e-9) if a.size else -120.0


def _seg_key(seg: SpeechSegment) -> tuple:
    """Опознать фразу: черновик и итог совпадают по началу и длине (их собирает один vad._peek_segment)."""
    return (seg.start_time, len(seg.audio))


def _boost_thread(thread) -> None:
    """Windows: поднять приоритет потока-плеера discord.py. Он должен слать кадр каждые 20 мс,
    а whisper и VAD в соседних потоках его вытесняют — голос идёт рывками."""
    if thread is None or sys.platform != "win32":
        return
    try:
        import ctypes
        tid = getattr(thread, "native_id", None)
        if not tid:
            return
        k32 = ctypes.windll.kernel32
        h = k32.OpenThread(0x0020, False, int(tid))          # THREAD_SET_INFORMATION
        if h:
            k32.SetThreadPriority(h, 15)                     # THREAD_PRIORITY_TIME_CRITICAL
            k32.CloseHandle(h)
    except Exception:  # noqa: BLE001
        pass


def _peak_db(audio: np.ndarray) -> float:
    """Пик сегмента в дБ. Речь живого микрофона — от −20 до −6, ниже −25 whisper начинает гадать."""
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    return 20 * float(np.log10(peak)) if peak > 1e-6 else -120.0


def _boost_process() -> None:
    """Windows: таймер 1 мс (иначе sleep шагает по 15,6 мс и 20-мс кадры плывут) и приоритет процесса выше обычного."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00008000)  # ABOVE_NORMAL
    except Exception:  # noqa: BLE001
        pass


# «Ты не участник разговора» (24.10): вопросы собеседникам модель принимала на свой счёт и отвечала
# вместо перевода, а клон говорил ответ голосом Димы: «Ты меня слышишь? У меня перевод пропал.» →
# 聞こえてるぞ («слышу») 4 из 4, «Вы меня поняли?» → 了解した 4 из 4. Строка «вы/ты — это они» чинила
# слух, но превращала «ты» во «вы все» (お前ら). На 10 ловушках по 4 попытки: с правилом 40 из 40
TO_JA_PROMPT = """Ты переводишь реплики русского геймера на японский для озвучки голосом в Discord.
{domain}
{terms}Правила:
- Разговорный японский, как говорят японские геймеры в войсе: коротко, естественно, без вежливых канцеляризмов.
  Игровые термины — как принято у японских игроков (ульта = ウルト, вард = ワード, GG = GG、あざす).
- Говорит МУЖЧИНА, и звучит это его собственным голосом. Пиши мужской разговорной речью:
  «я» = 俺, концовки ～だ/～だろ/～な/～ぜ/～ぞ. Женские частицы и формы не используй.
  Примеры запрещённых форм НЕ вставляй в ответ и не обсуждай их — просто пиши сразу верно.
- Не заменяй обычные японские слова английскими кальками катаканой. «смотри» = 見て или ほら,
  а не ルック. Катакана — только для того, что японцы правда так называют (игровые термины, ники).
- Повелительное наклонение переводи повелительным: «купи слона» = 象を買って, а не 象を買う.
- Числа, цвета, позиции (верх, низ, лево, право, середина, первый, второй) и названия предметов
  переводи БУКВАЛЬНО и полностью, ничего не обобщая и не меняя местами. В кооперативных играх
  по ним действуют: «вторая сверху синяя» и «синяя снизу» — разные указания.
- Отвечай ТОЛЬКО японским текстом одной строкой: без ромадзи, кавычек, пояснений, без русского.
  Пиши обычным японским с кандзи, как пишут в чате (не одной каной): текст читает синтезатор речи,
  кандзи он читает сам. Латиницу и цифры пиши катаканой/словами (GG → ジージー, 7 дней → 一週間).
- Переводи ВСЮ фразу целиком, ничего не пропуская. Обрывок фразы переводи как обрывок, не додумывай.
  Только если реплика — одно междометие или бессмысленный набор звуков, ответь «…».
- Не комментируй, не отвечай на сказанное, не играй роль: ты только переводишь, о чём бы ни шла речь.
  Реплики обращены к собеседникам, а не к тебе: ты не участник разговора. Вопрос переводи вопросом,
  а не отвечай на него: «вы готовы?» = 準備できた？, «ты меня понимаешь?» = 俺の言ってること分かる？
  Даже если человек говорит о переводе, переводчике или задержке — это его слова им: переведи, а не отвечай.
- Речь распознана автоматически и может содержать ошибки: восстанавливай смысл по контексту.
{context}/no_think"""

# Общий контекст разговора для голоса (discord.voice_context): перед моей репликой — последние слова
# японцев. Задумано для коротких ответов: «второй» про провод и про человека по-японски разные слова
# (二本目 / 二人目). Но на логе 09.10 (bench_context.py) контекст в двух прогонах из двух менял смысл:
# «Говори на японском» → 話すぜ («буду говорить»), «лист» → 紙 («бумага», а японцы переспросили
# ハッパ). Ошибка в голосе дороже недосказанности — в пресете выключено. Блок идёт только в текущую реплику
TO_JA_CONTEXT = """- Перед репликой бывает блок <context> — последние слова японских собеседников, на которые говорящий,
  возможно, отвечает. Он только для понимания: по нему выбирай смысл коротких ответов («второй», «левый», «да»)
  и счётные слова. Сам блок не переводи и ничего из него не добавляй — переведи только реплику после </context>.
"""

# Имена и словарь игры для перевода СВОЕЙ речи. Без них «Рэт Кинг» и «Вараби» модель писала
# как получится, а японцы зовут их ラットキング и わらび. Слова-двойники («патроны» и Patron,
# «мина» и героиня Mina) — отдельной строкой: словарь не должен подменять обычные слова
TO_JA_NAMES = "Имена людей в разговоре (по-японски пиши так): {names}\n"
TO_JA_GAME = """Названия из игры — так их говорят японские игроки. Русская речь распознана автоматически,
и названия в ней бывают искажены («Абрамс» может прийти как «Абрам»): узнавай по звучанию и говори так: {terms}
Слово, похожее на название, но обычное по смыслу («нет патронов» = 弾がない, «поставил мину» = 地雷), переводи как обычное.
"""
# Предметы из данных игры (GameTerms.voice_terms) — только те, что прозвучали в реплике, и в конец подсказки
# этого запроса. Весь список (173 предмета) в подсказке голоса разбавлял правила: «Ты готов? Начинаем.»
# становился ответом 3 из 8, одни предметы — 2 из 12 (замер 05.11). Обычная фраза идёт как раньше
TO_JA_ITEMS = """
Предметы игры из этой реплики — в японском клиенте они называются так: {terms}
Если слово здесь обычное по смыслу, а не предмет («я в ярости»), переводи его как обычное.
"""


def _provider_note(tr) -> str:
    """«, провайдер google-ai-studio» — если переводчик спрашивает его первым."""
    p = getattr(tr, "provider", "")
    return f", провайдер {p}" if p and "openrouter.ai" in str(getattr(tr, "base_url", "")) else ""


def overrides_line(cfg) -> str:
    """Строка для лога: личный конфиг поверх пресета и что именно в нём своё."""
    ov = list(getattr(cfg, "overrides", []) or [])
    head = f"Личный конфиг поверх {cfg.source_preset}"
    if not ov:
        return head + ": своих настроек нет, всё из пресета"
    shown = ", ".join(ov[:12]) + (f" и ещё {len(ov) - 12}" if len(ov) > 12 else "")
    return f"{head}, твои настройки ({len(ov)}): {shown}"


def to_ja_terms(game_ru_ja: str = "", names_ru_ja: str = "") -> str:
    """Блок {terms} для TO_JA_PROMPT: пусто, если ни имён, ни словаря игры."""
    out = ""
    if names_ru_ja.strip():
        out += TO_JA_NAMES.format(names=names_ru_ja.strip())
    if game_ru_ja.strip():
        out += TO_JA_GAME.format(terms=game_ru_ja.strip())
    return out


@dataclass
class UserJob:
    user_id: int
    name: str
    lang: str
    segment: SpeechSegment
    speculative: bool = False      # черновик фразы: посчитать заранее, но не выдавать (_speculate)
    interim: bool = False          # начало длинной фразы собеседника: только субтитр на экран (_interim)
    queued_at: float = field(default_factory=time.perf_counter)
    picked_at: float = 0.0         # когда рабочий поток взял фразу (отчёт: сколько стояла в очереди)


@dataclass
class _MineDraft:
    """Своя фраза после whisper и ru→ja — посчитанная по итоговому сегменту или заранее, по черновику."""
    res: object = None             # TranscriptionResult; None — whisper ничего не услышал
    ja: str = ""
    t_asr: float = 0.0
    t_tr: float = 0.0
    cached: bool = False
    t_start: float = 0.0
    asr_state: object = None       # память расшифровщика (_last_text) сразу после этого прогона
    ctx: int = 0                   # сколько реплик собеседников перевод видел в общем контексте


class _UserStream:
    """Буфер + свой VAD на одного участника."""

    def __init__(self, cfg: AppConfig, user_id: int, name: str, lang: str, turn_detector=None,
                 on_tentative=None, on_interim=None):
        self.user_id, self.name, self.lang = user_id, name, lang
        # Своя речь: пауза длиннее, чтобы фраза уходила в перевод целиком, а не обрывками «и я…».
        # Со Smart Turn этот запас перестаёт стоить задержки: детектор закрывает фразу раньше,
        # как только она звучит законченной, а таймер остаётся только страховкой
        mine = user_id == LOCAL_ME_ID or (bool(cfg.discord.my_user_id) and user_id == cfg.discord.my_user_id)
        silence_s = max(cfg.vad.silence_s, cfg.discord.my_silence_s) if mine else cfg.vad.silence_s
        min_speech_s = max(cfg.vad.min_speech_s, 0.5) if mine else cfg.vad.min_speech_s
        self.silence_s = silence_s
        self.mine = mine
        # Детектор конца фразы — ТОЛЬКО на своей речи. Там он и нужен: это её ради мы ждём
        # лишние my_silence_s. На чужой речи выигрыша нет (пауза и так 0.5 с), а ошибка детектора
        # дробит фразу на огрызки, после которых whisper досочиняет слова из подсказки.
        # Поймано вживую на стриме 08.10: поток «Куро-сан…», «Айтем…» вместо реплик
        # Черновик фразы (спекулятивный старт) — тоже только своей речи, которую озвучиваем: после
        # паузы turn_check_silence_s ждём ещё до my_silence_s, и это время whisper с переводом
        # могут уже работать (VoiceTranslator._on_tentative). У собеседника пауза и так короткая
        speculate = (mine and on_tentative is not None and cfg.discord.speak
                     and getattr(cfg.discord, "speculate", False))
        # Промежуточные субтитры — наоборот, только собеседнику: 09.10 больше половины японской речи
        # шло кусками от 4.5 до 10 с, и субтитр появлялся, только когда кусок кончался
        interim_s = float(getattr(cfg.discord, "peer_interim_s", 0.0) or 0.0)
        interim = (not mine) and on_interim is not None and interim_s > 0
        self.vad = SileroVAD(threshold=cfg.vad.threshold, min_speech_s=min_speech_s,
                             silence_s=silence_s, soft_cut_s=cfg.vad.soft_cut_s,
                             soft_cut_prob=cfg.vad.soft_cut_prob, max_speech_s=cfg.vad.max_speech_s,
                             sample_rate=TARGET_SR,
                             turn_detector=turn_detector if mine else None,
                             turn_check_silence_s=cfg.vad.turn_check_silence_s,
                             speculate_silence_s=cfg.vad.turn_check_silence_s if speculate else 0.0,
                             on_tentative=(lambda seg: on_tentative(self, seg)) if speculate else None,
                             interim_every_s=interim_s if interim else 0.0,
                             on_interim=(lambda seg: on_interim(self, seg)) if interim else None,
                             pre_roll_s=cfg.vad.pre_roll_s, post_roll_s=cfg.vad.post_roll_s)
        self._buf = np.zeros(0, dtype=np.float32)
        self.last_audio = time.time()

    def feed(self, pcm_bytes: bytes) -> list[SpeechSegment]:
        pcm = np.frombuffer(pcm_bytes, dtype=np.int16)
        if pcm.size % 2 == 0:
            pcm = pcm.reshape(-1, 2).mean(axis=1)          # стерео → моно
        x = pcm.astype(np.float32) / 32768.0
        n = (x.size // 3) * 3
        x = x[:n].reshape(-1, 3).mean(axis=1)               # 48 кГц → 16 кГц (речи хватает)
        self._buf = np.concatenate([self._buf, x])
        self.last_audio = time.time()
        out = []
        while self._buf.size >= FRAME:
            frame, self._buf = self._buf[:FRAME], self._buf[FRAME:]
            seg = self.vad.process_frame(frame)
            if seg is not None:
                out.append(seg)
        return out

    def feed_f32(self, x: np.ndarray) -> list[SpeechSegment]:
        """Локальный режим: уже float32 моно 16 кГц (из local_audio.InputCapture)."""
        self._buf = np.concatenate([self._buf, np.asarray(x, dtype=np.float32)])
        self.last_audio = time.time()
        out = []
        while self._buf.size >= FRAME:
            frame, self._buf = self._buf[:FRAME], self._buf[FRAME:]
            seg = self.vad.process_frame(frame)
            if seg is not None:
                out.append(seg)
        return out

    def flush(self) -> Optional[SpeechSegment]:
        self._buf = np.zeros(0, dtype=np.float32)
        return self.vad.flush()


class VoiceTranslator:
    """Обработчик: очередь сегментов → whisper → перевод → оверлей/лог. Не зависит от Discord."""

    def __init__(self, cfg: AppConfig, on_status=None, on_line=None, overlay: Optional[SubtitleOverlay] = None,
                 debug: bool = False, on_debug=None):
        self.cfg = cfg
        self.debug = debug
        self._on_status = on_status or (lambda m: print(m, flush=True))
        # Технический поток (уровни, тайминги, длины сегментов) идёт отдельно: в консоли он полезен,
        # а в окне приложения забивает реплики так, что их не найти
        self._on_debug = on_debug or (lambda m: print(m, flush=True))
        self._on_line = on_line
        self._overlay = overlay
        self._q: queue.Queue = queue.Queue(maxsize=200)
        self._stop = threading.Event()
        self._stop_lock = threading.Lock()      # Стоп зовут окно и поток переводчика: второй ждёт первого
        self._lock = threading.Lock()
        self.streams: dict[int, _UserStream] = {}
        # Детектор конца фразы — один на процесс, общий для всех участников (ONNX-сессия потокобезопасна
        # на чтение, а держать по копии на человека незачем)
        self._turn = None
        # Словарь игры (_translation_terms): предметы из данных игры перевод своей речи берёт по реплике
        self._game = None
        self._warned_no_tr = False      # «перевода нет» говорим один раз, а не на каждой реплике
        self._warned_slow = False       # то же про медленный перевод
        self._warned_quiet = False      # и про тихий микрофон
        self._transcriber = None
        self._translator = None
        self._output: Optional[SessionOutput] = None
        self._thread: Optional[threading.Thread] = None
        self.t0 = time.time()
        # Шаг 2: моя речь → японский → озвучка в канал
        self._to_ja = None
        self._tts = None
        self._speak_q: queue.Queue = queue.Queue(maxsize=20)
        self._speaker_thread: Optional[threading.Thread] = None
        # build_bot подставляет функцию, возвращающую текущий VoiceClient (или None)
        self.get_vc = lambda: None
        # Локальный режим: вместо канала Discord озвучка играет в устройство (виртуальный микрофон)
        self.play_local: Optional[callable] = None
        # Сам плеер — чтобы окно могло крутить громкость клона прямо во время разговора
        self.player = None
        # Различение голосов собеседников в общем потоке (локальный режим). None = выключено
        self._diar = None
        # Спекулятивный старт своей речи: черновики фраз по user_id (см. _on_tentative)
        self._spec: dict[int, dict] = {}
        self._spec_lock = threading.Lock()
        self.spec_drafts = 0      # черновиков отдано в распознавание
        self.spec_used = 0        # из них подтвердилось и пошло в озвучку
        # Промежуточные субтитры длинных фраз собеседника (_interim): ключи фраз, по которым уже
        # показан финальный субтитр — промежуточный после него не должен его затереть
        self._interim_done: set = set()
        self.interims_shown = 0
        # Общий контекст разговора (_context): итоговые реплики обеих сторон — (время, моя ли, кто,
        # текст). Перевод моей речи видит последние слова собеседников, перевод собеседников — мои.
        # Пишет и читает только рабочий поток
        self._dialog: deque = deque(maxlen=40)
        # Итоги сессии: задержки по фразам, печатаются в конце и пишутся в JSON (session_stats.py)
        self.stats = SessionStats()

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        cfg = self.cfg
        # Личный конфиг поверх пресета: видно, что человек поменял у себя (и что там устарело)
        if getattr(cfg, "source_preset", ""):
            self._on_status(overrides_line(cfg))
        if unknown_line(cfg):
            self._on_status(unknown_line(cfg))
        from .turn_detector import make_turn_detector
        self._turn = make_turn_detector(cfg.vad, log=self._on_status)
        if cfg.discord.peer_diarization:
            from .diarizer_nemotron import NemotronDiarizer
            d = cfg.discord
            diar = NemotronDiarizer(variant=d.peer_diar_variant, provider=d.peer_diar_provider,
                                    threshold=d.peer_diar_threshold, log=self._on_status)
            try:
                diar.load()
                self._diar = diar
            except Exception as e:  # noqa: BLE001
                # Нет onnxruntime-gpu, нет сети на скачивание модели — не повод ронять перевод
                self._on_status(f"различение голосов не включилось ({type(e).__name__}: {e}), "
                                f"реплики будут без номера голоса")
        self._on_status(f"Загрузка ASR: {cfg.transcription.model}...")
        self._transcriber = make_transcriber(cfg.transcription)
        self._transcriber.load()
        names_ja_ru, game_ja_ru, terms_ru_ja, glossary = self._translation_terms()
        sub_n = int(getattr(cfg.discord, "subtitle_context", 0) or 0)
        voice_n = int(getattr(cfg.discord, "voice_context", 0) or 0)
        if sub_n or voice_n:
            self._on_status(f"Общий контекст разговора (за минуту): субтитры видят до {sub_n} твоих последних "
                            f"реплик, перевод твоей речи — до {voice_n} реплик собеседников")
        if cfg.translation.enabled:
            from .llm_translator import LLMTranslator
            t = cfg.translation
            # chat_tag=False: это разговор, не стрим — правило про озвученный чат здесь только вредит
            self._translator = LLMTranslator(base_url=t.llm_base_url, model=t.llm_model,
                                             api_key_env=t.llm_api_key_env, src_lang=t.src_lang,
                                             tgt_lang=t.tgt_lang, glossary=glossary, domain=t.domain,
                                             names=names_ja_ru, game_terms=game_ja_ru, chat_tag=False,
                                             context_lines=t.llm_context_lines,
                                             temperature=t.llm_temperature, timeout_s=t.llm_timeout_s,
                                             provider=getattr(t, "llm_provider", ""), shared_context=sub_n > 0)
            self._translator.cache_max_chars = t.cache_max_chars
            self._translator.load()
            self._on_status(f"Переводчик: {self._translator.model or t.llm_base_url}"
                            + _provider_note(self._translator)
                            + (f" — {self._translator.last_error}" if self._translator.last_error else ""))
        d = cfg.discord
        if d.speak:
            # В локальном режиме своя речь приходит с отдельного устройства (LOCAL_ME_ID),
            # и Discord ID не нужен. Предупреждение имеет смысл только для режима с ботом
            if not d.my_user_id and d.mode != "local":
                self._on_status("speak: true, но my_user_id = 0 — впиши свой Discord ID в config, иначе бот не знает, чью речь озвучивать")
            from .llm_translator import LLMTranslator
            from .tts_voicevox import VoicevoxTTS
            self._to_ja = LLMTranslator(base_url=d.to_ja_base_url, model=d.to_ja_model,
                                        api_key_env=d.to_ja_api_key_env, src_lang=d.my_lang, tgt_lang="ja",
                                        context_lines=4, temperature=0.3, timeout_s=15.0,
                                        system_prompt=TO_JA_PROMPT.format(domain=d.to_ja_domain,
                                                                          terms=terms_ru_ja,
                                                                          context=TO_JA_CONTEXT if voice_n else ""),
                                        provider=getattr(d, "to_ja_provider", ""), shared_context=voice_n > 0)
            self._to_ja.join_lines = True
            # «иду», «отходим», «спасибо» в войсе повторяются постоянно — повтор отдаём мгновенно
            self._to_ja.cache_max_chars = cfg.translation.cache_max_chars
            if not self._to_ja.api_key:
                self._on_status(f"нет ключа {d.to_ja_api_key_env} в переменных окружения — перевод ru→ja работать не будет")
            self._to_ja.load()
            self._on_status(f"Перевод ru→ja: {d.to_ja_model}" + _provider_note(self._to_ja)
                            + (f" — {self._to_ja.last_error}" if self._to_ja.last_error else ""))
            if d.tts_backend == "qwen":
                from .tts_qwen import QwenCloneTTS
                self._on_status("Загрузка клона голоса (Qwen3-TTS)... первый раз качает модель ~1.5 ГБ")
                self._tts = QwenCloneTTS(ref_audio=d.tts_ref_audio, ref_text=d.tts_ref_text, model=d.tts_model,
                                         icl=d.tts_icl)
            else:
                self._tts = VoicevoxTTS(base_url=d.tts_url, speaker=d.tts_speaker, speaker_name=d.tts_speaker_name,
                                        speed=d.tts_speed)
            if self._tts.load():
                self._on_status(f"Озвучка: {d.tts_backend}, голос {self._tts.resolved_name}")
                # На CPU синтез медленнее реального времени — пусть это видно сразу, а не «бот молчит»
                if getattr(self._tts, "env_note", ""):
                    self._on_status(f"  {self._tts.env_note}")
            else:
                self._on_status(self._tts.last_error + " Без него японский будет только текстом.")
                if d.tts_backend == "qwen":
                    vv = VoicevoxTTS(base_url=d.tts_url, speaker=d.tts_speaker, speaker_name=d.tts_speaker_name,
                                     speed=d.tts_speed)
                    if vv.load():
                        self._tts = vv
                        self._on_status(f"Запасной голос: VOICEVOX {vv.resolved_name}")
            self._speaker_thread = threading.Thread(target=self._speaker, daemon=True, name="discord-speaker")
            self._speaker_thread.start()
        # Что работает — в итоги сессии и JSON: окно перекрывает пресет, и по файлу должно быть видно,
        # какими моделями переводили на самом деле
        tts = self._tts
        self.stats.setup = {
            "распознавание": cfg.transcription.model,
            "субтитры": (f"{self._translator.model}{_provider_note(self._translator)}"
                         if self._translator is not None else "выкл"),
            "твоя речь": f"{self._to_ja.model}{_provider_note(self._to_ja)}" if self._to_ja is not None else "выкл",
            "голос": (f"{getattr(tts, 'resolved_name', '') or d.tts_backend}"
                      + (", поток" if d.tts_streaming else ", целиком")) if tts is not None else "выкл",
            "различение голосов": "вкл" if self._diar is not None else "выкл",
            "словарь игры": cfg.translation.game or "нет",
            "общий контекст": f"субтитры {sub_n}, голос {voice_n}",
        }
        self._output = SessionOutput(output_dir=cfg.output.dir, filename_template="discord_%Y%m%d_%H%M%S.json",
                                     console=False, rich_console=False)
        if self._overlay is not None:
            self._overlay.start()
        self._thread = threading.Thread(target=self._worker, daemon=True, name="discord-worker")
        self._thread.start()
        # Discord НЕ шлёт пакеты в паузах, а VAD закрывает сегмент только по «тихим» кадрам.
        # Сторож закрывает сегмент, когда от участника нет звука дольше silence_s.
        self._watchdog = threading.Thread(target=self._watch, daemon=True, name="discord-watchdog")
        self._watchdog.start()
        # Сколько стоит соединение с сервером перевода — в фоне, запуск его не ждёт
        threading.Thread(target=self._probe_net, daemon=True, name="net-probe").start()

    def _probe_net(self) -> None:
        """Переводчик открывает новое соединение на каждую фразу. Если у человека оно дорогое
        (сеть, VPN), это видно здесь — и тогда соединение выгодно держать открытым."""
        tr = self._to_ja or self._translator
        if tr is None or not str(tr.base_url).startswith("https://"):
            return
        res = probe_connection(tr.base_url, tr.api_key)
        self.stats.net = res
        self._on_status("· " + net_line(res))

    def _translation_terms(self) -> tuple[str, str, str, dict]:
        """Имена и словарь игры для обоих переводчиков.

        Возвращает: имена для ja→ru, словарь игры для ja→ru, блок {terms} для ru→ja и словарь
        подмен ja→ru. Имена берутся из translation.terms (окно, поле «Имена и термины») и, как
        раньше, из transcription.initial_prompt. В распознавание отсюда ничего не уходит.
        Словарь не загрузился — говорим причину и переводим без него, а не падаем.
        Сам словарь остаётся в self._game: предметы из данных игры перевод своей речи берёт по
        реплике (_translate), а не все сразу.
        """
        from .game_terms import load_game_terms, parse_names, ru_ja_names
        cfg = self.cfg
        t = cfg.translation
        pairs, names = parse_names(getattr(t, "terms", ""))
        glossary = {**(t.glossary or {}), **pairs}
        prompt = (cfg.transcription.initial_prompt or "").strip().rstrip("。")
        names_ja_ru = "、".join(x for x in [prompt, "、".join(names)] if x)
        game = None
        if getattr(t, "game", ""):
            try:
                game = load_game_terms(t.game)
                self._on_status(f"Словарь игры: {game.describe()} — подсказка переводу в обе стороны")
            except Exception as e:  # noqa: BLE001
                self._on_status(f"словарь игры не загрузился ({e}) — перевожу без него")
        self._game = game
        terms_ru_ja = to_ja_terms(game.ru_ja() if game else "", ru_ja_names(glossary, names))
        return names_ja_ru, (game.ja_ru() if game else ""), terms_ru_ja, glossary

    def _watch(self) -> None:
        while not self._stop.is_set():
            time.sleep(0.15)
            now = time.time()
            with self._lock:
                stale = [st for st in self.streams.values()
                         if st.vad._speech_start is not None and now - st.last_audio > max(0.4, st.silence_s)]
                segs = [(st, st.flush()) for st in stale]
            for st, seg in segs:
                if seg is not None:
                    self._enqueue(st, seg)

    def stop(self) -> None:
        """Остановить и записать итоги. Зовут и окно, и поток переводчика, бывает одновременно:
        второй вызов ждёт, пока первый допишет файл сессии, и ничего не делает."""
        with self._stop_lock:
            if self._stop.is_set():
                return                  # уже остановлен: итог второй раз не печатаем
            self._stop.set()
            # Будим потоки, не дожидаясь места в очереди. Блокирующий put вешал Стоп и закрытие окна
            # навсегда: поток озвучки по задумке завершается на любой ошибке, после этого его очередь
            # забивается до предела. Циклы и так проверяют _stop, метка лишь будит пустую очередь
            for q in (self._q, self._speak_q):
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            # Озвучка доигрывает фразу (устройство закрывают после нас, писать в закрытое нельзя),
            # рабочий поток дописывает реплику в файл сессии
            me = threading.current_thread()
            for t in (self._speaker_thread, self._thread):
                if t is not None and t is not me:
                    t.join(timeout=STOP_WAIT_S)
            stats = getattr(self, "stats", None)
            if stats is not None:
                interims = getattr(self, "interims_shown", 0)
                for line in stats.summary(self.spec_drafts, self.spec_used, interims):
                    self._on_status(line)
                if self._output:
                    self._output.meta["stats"] = stats.as_dict(self.spec_drafts, self.spec_used, interims)
            if self._output:
                self._output.finalize()
            self._free_models()

    def _free_models(self) -> None:
        """Отпустить модели на Стопе. Потоки собеседников держат колбэки переводчика, а такую связку
        по кругу освобождает только полный проход сборщика мусора. Без этого whisper, клон и детекторы
        оставались в видеопамяти, и каждый Старт грузил рядом ещё комплект (01.11)."""
        with self._lock:
            self.streams.clear()
        self._transcriber = self._translator = self._to_ja = self._tts = self._diar = self._turn = None
        line = release_gpu_memory()
        if line:
            self._on_status(line)

    # ------------------------------------------------------------ audio in
    def user_lang(self, user_id: int) -> str:
        d = self.cfg.discord
        if user_id == d.my_user_id:
            return d.my_lang
        return d.user_langs.get(str(user_id), d.default_lang)

    def stream_for(self, user_id: int, name: str, lang: Optional[str] = None) -> "_UserStream":
        """Поток участника; нет — создаётся со своим детектором речи. run_local зовёт заранее, до открытия
        устройств: иначе детектор грузился бы при первом звуке — в потоке приёма звука и под замком, и
        медленная загрузка останавливала бы приём звука. В режиме бота участники приходят по ходу — там
        поток создаёт feed."""
        with self._lock:
            st = self.streams.get(user_id)
            if st is None:
                st = _UserStream(self.cfg, user_id, name, lang or self.user_lang(user_id),
                                 turn_detector=self._turn, on_tentative=self._on_tentative,
                                 on_interim=self._on_interim)
                self.streams[user_id] = st
                self._on_status(f"Слушаю {name} ({st.lang})")
            return st

    def feed(self, user_id: int, name: str, pcm: bytes, f32: Optional[np.ndarray] = None,
             lang: Optional[str] = None) -> None:
        try:
            st = self.stream_for(user_id, name, lang)
            with self._lock:
                segs = st.feed_f32(f32) if f32 is not None else st.feed(pcm)
            for seg in segs:
                self._enqueue(st, seg)
        except Exception as e:  # noqa: BLE001
            # voice_recv глотает исключения из sink — печатаем сами, иначе тишина без причины
            if not getattr(self, "_feed_err_shown", False):
                self._feed_err_shown = True
                import traceback
                self._on_status(f"ошибка приёма звука: {e}\n{traceback.format_exc(limit=2)}")

    def speaking_stopped(self, user_id: int) -> None:
        with self._lock:
            st = self.streams.get(user_id)
            seg = st.flush() if st else None
        if st and seg is not None:
            self._enqueue(st, seg)

    def _label_speaker(self, job: UserJob) -> str:
        """Подпись реплики: «собеседник» или «собеседник:1», если включено различение голосов.

        Нужно только локальному режиму: там Voicemeeter отдаёт всех собеседников ОДНИМ потоком,
        и без этого две японские реплики подряд выглядят как речь одного человека. В режиме бота
        Discord даёт поток на участника — там имя известно и модель не нужна.
        """
        if self._diar is None or job.user_id != LOCAL_PEER_ID:
            return job.name
        try:
            order, _ = self._diar.speakers(job.segment.audio)
        except Exception as e:  # noqa: BLE001
            self._diar = None            # один раз отвалилась — дальше работаем без меток
            self._on_status(f"различение голосов выключено: {type(e).__name__}: {e}")
            return job.name
        if not order:
            return job.name
        if self.debug:
            self._on_debug(f"· голос {order[0] + 1} ({self._diar.last_ms:.0f} мс)")
        return f"{job.name}:{order[0] + 1}"

    def _turn_note(self, st: "_UserStream") -> str:
        """Метрики Smart Turn — только для потока, у которого детектор реально есть.

        last_prob/last_ms живут на общем детекторе, и в строке собеседника печаталось эхо
        последнего прогона на МОЕЙ речи: одинаковые «p=0.91 44мс» у каждой чужой реплики.
        Выглядело так, будто детектор режет и собеседника, хотя он его не трогает."""
        if getattr(st.vad, "turn_detector", None) is None:
            return ""
        if self._turn is None or not self._turn.calls:
            return ""
        return (f", smart-turn p={self._turn.last_prob:.2f} {self._turn.last_ms:.0f}мс"
                f" (досрочно {st.vad.turn_cuts})")

    def _on_interim(self, st: "_UserStream", seg: SpeechSegment) -> None:
        """Начало длинной фразы собеседника от VAD: показать субтитр, не дожидаясь конца.

        Лучшее усилие: если рабочий поток занят (там ждёт итоговая фраза или твоя речь), кусок
        пропускаем — промежуточный субтитр не имеет права задерживать настоящие. Субтитры без
        экрана никому не нужны, поэтому без оверлея не делаем ничего.
        Зовётся из потока приёма звука под self._lock — здесь только очередь.
        """
        ov = self._overlay
        if ov is None or not getattr(ov, "alive", False):
            return
        if self._q.qsize() > 0 or _rms_db(seg.audio) < SILENCE_DB:
            return
        try:
            self._q.put_nowait(UserJob(st.user_id, st.name, st.lang, seg, interim=True))
        except queue.Full:
            pass

    @staticmethod
    def _phrase_key(job: UserJob) -> tuple:
        """Фраза собеседника: промежуточные куски и итог начинаются в один момент (vad._speech_start)."""
        return (job.user_id, round(float(job.segment.start_time), 3))

    def _interim(self, job: UserJob) -> None:
        """Промежуточный субтитр: whisper и перевод сказанного на сейчас — только на экран.

        Ничего не оставляет следов: память расшифровщика откатывается (иначе фильтр повторов
        выбросил бы итог, совпавший с куском), перевод не идёт в контекст (commit=False), голоса
        не различаются (диаризатор запомнил бы те же кадры второй раз), в файл сессии и итоги
        не пишется. Итоговый субтитр той же фразы заменит эту строку на экране.
        """
        key = self._phrase_key(job)
        if key in self._interim_done or not self._q.empty():
            return                       # фраза уже закончилась или ждут дела поважнее
        tr_ = self._transcriber
        tr_.language = job.lang
        saved_last = getattr(tr_, "_last_text", None)
        try:
            res = tr_.transcribe(audio=job.segment.asr_audio(), sample_rate=TARGET_SR,
                                 start_time=job.segment.start_time, end_time=job.segment.end_time)
        finally:
            if saved_last is not None:
                tr_._last_text = saved_last
        if res is None or not res.text.strip() or key in self._interim_done:
            return
        text = ""
        if self._translator is not None and job.lang == self.cfg.translation.src_lang:
            text, _ = self._translate(self._translator, res.text, mine=False, commit=False)
        ov = self._overlay
        if ov is not None and getattr(ov, "alive", False) and key not in self._interim_done:
            ov.push(f"{job.name}: {text or res.text}", res.text if text else "", key=key, interim=True)
            self.interims_shown += 1

    def _on_tentative(self, st: "_UserStream", seg: Optional[SpeechSegment]) -> None:
        """Черновик своей фразы от VAD (seg) или его отмена (None — речь продолжилась).

        Зачем. На короткой паузе Smart Turn не всегда уверен, что фраза закончена, и тогда
        фраза ждёт до my_silence_s (0.8 с), а распознавание всё это время простаивает. Теперь
        whisper и перевод стартуют по черновику сразу. Договорил — результат выбрасываем,
        не договорил — он готов к моменту, когда пауза истечёт: до ~0.55 с на фразе.
        Качество то же: звук черновика и итога совпадает до сэмпла (vad._peek_segment),
        платим только лишним запросом перевода на ложных паузах.
        Зовётся из потока приёма звука под self._lock — здесь только очередь, без работы.
        """
        with self._spec_lock:
            if seg is None:
                self._spec.pop(st.user_id, None)
                return
            if _rms_db(seg.audio) < SILENCE_DB:
                return                      # итог отсеется в _enqueue тем же порогом
            self._spec[st.user_id] = {"key": _seg_key(seg)}
            self.spec_drafts += 1
        try:
            self._q.put_nowait(UserJob(st.user_id, st.name, st.lang, seg, speculative=True))
        except queue.Full:
            pass                            # не беда: итог распознаем как обычно

    def _enqueue(self, st: _UserStream, seg: SpeechSegment) -> None:
        # Почти тишина (щелчок, звук уведомления) → whisper галлюцинирует словами из подсказки («アンチ、アンチ»)
        rms_db = _rms_db(seg.audio)
        if rms_db < SILENCE_DB:
            if self.debug:
                self._on_debug(f"· сегмент {st.name}: {seg.end_time - seg.start_time:.1f}с — тишина ({rms_db:.0f} дБ), пропуск")
            return
        if self.debug:
            # Видно, закрыл ли фразу детектор (и за сколько) или досидел таймер — иначе причину
            # «почему реплика ушла именно сейчас» в логе не разглядеть
            self._on_status(f"· сегмент {st.name}: {seg.end_time - seg.start_time:.1f}с{self._turn_note(st)}")
        try:
            self._q.put_nowait(UserJob(st.user_id, st.name, st.lang, seg))
        except queue.Full:
            self._on_status("очередь переполнена, сегмент пропущен")

    # ------------------------------------------------------------- worker
    def _worker(self) -> None:
        while not self._stop.is_set():
            job = self._q.get()
            if job is None:
                break
            job.picked_at = time.perf_counter()
            try:
                self._process(job)
            except Exception as e:  # noqa: BLE001
                # Фраза, которую Стоп не дождался, падает на уже отпущенных моделях. Это не ошибка
                # сессии, и в лог после «остановлено» она не идёт
                if not self._stop.is_set():
                    self._on_status(f"ошибка обработки: {e}")

    # ------------------------------------------------------------ speak (шаг 2)
    def _warn_slow(self, dt: float, who: str) -> None:
        """Перевод дольше трёх секунд в живом разговоре не лечится терпением — говорим причину сразу.
        Чаще всего это модель с обязательными размышлениями: она сначала «думает», потом отвечает,
        и один ответ занимает больше десяти секунд (поймано у клиента 08.10 на gemini-3.8-flash)."""
        if dt < 3.0 or self._warned_slow:
            return
        self._warned_slow = True
        self._on_status(f"ВНИМАНИЕ: перевод {who} занял {dt:.0f} с. Для живого разговора это много. "
                        f"Попробуй модель google/gemini-3.5-flash-lite (в окне поле «перевод») "
                        f"или прогони bench_translate.py и выбери самую быструю у себя")

    def _speaker(self) -> None:
        """Играет озвучку в канал по очереди: следующая фраза ждёт, пока договорит предыдущая."""
        import io
        # discord.py нужен только для игры В КАНАЛ, и импортируется ниже, прямо перед vc.play.
        # Решать это здесь, на старте потока, нельзя: start() поднимает поток ДО того, как
        # run_local назначит play_local, поэтому локальный режим выглядел как «нужен discord»
        # и весь поток озвучки падал на ModuleNotFoundError (поймано у клиента 08.10)
        try:
            self._speak_loop(io)
        except Exception as e:  # noqa: BLE001
            # Поток озвучки умирал молча: перевод в логе есть, а голоса нет, и причину
            # видно только в stderr. Теперь говорим вслух (поймано у клиента 08.10)
            import traceback
            self._on_status(f"ОЗВУЧКА ОСТАНОВИЛАСЬ: {type(e).__name__}: {e}")
            self._on_debug(traceback.format_exc())

    def _mark_voice(self, rec: Optional[dict], t0: float, mode: str) -> None:
        """Клон зазвучал: записать в итоги, через сколько после конца фразы и после начала синтеза."""
        if rec is None:
            return
        now = time.perf_counter()
        rec["synth_s"] = now - t0
        rec["tts"] = mode
        if "_end" in rec:
            rec["voice_s"] = now - rec["_end"]
            if self.debug:
                self._on_status(f"· голос клона через {rec['voice_s']:.1f}с после конца фразы "
                                f"(синтез до звука {rec['synth_s']:.1f}с, {mode})")

    def _stream_speech(self, text: str, t0: float, rec: Optional[dict] = None) -> bool:
        """Играть фразу кусками, пока она ещё синтезируется. False = этот путь не применим.

        Обычный путь ждёт всю фразу: на длинной реплике это три секунды тишины в канале.
        Здесь звук уходит в микрофон, как только набрался буфер, а остальное догоняет.

        Буфер нужен обязательно: если играть первый же кусок, при просадке видеокарты (а рядом
        идёт игра) генерация не успеет за воспроизведением и фраза будет заикаться.
        """
        d = self.cfg.discord
        tts, player = self._tts, self.player
        if not (d.tts_streaming and player is not None and tts is not None and getattr(tts, "can_stream", False)):
            return False

        tts.stream_chunk = max(2, int(d.tts_stream_chunk))
        need = max(0.0, float(d.tts_prebuffer_s)) * 48000 * 4     # байт на prebuffer_s звука

        # Воспроизведение — в отдельном потоке. play_local пишет в устройство блокирующе, и пока
        # кусок играет, генератор в этом же потоке стоит: следующий кусок начинает считаться
        # только после того, как доиграл предыдущий. На стыках получались паузы — именно их
        # клиент и услышал как прерывания. Теперь генерация идёт, пока звук играет
        out: queue.Queue = queue.Queue(maxsize=16)

        def writer():
            while True:
                item = out.get()
                if item is None:
                    break
                try:
                    self.play_local(item)
                except Exception as e:  # noqa: BLE001
                    self._on_status(f"озвучка в устройство: {e}")

        pump = threading.Thread(target=writer, daemon=True, name="tts-stream-writer")
        pump.start()

        buf, played, started = bytearray(), 0.0, False
        try:
            for chunk in tts.synth_stream(text):
                buf += chunk
                if not started and len(buf) < need:
                    continue
                if not started:
                    started = True
                    peak = float(np.abs(np.frombuffer(bytes(buf), dtype=np.int16)).max()) / 32768.0
                    player.begin_stream(peak)     # уровень фразы — по первому буферу, дальше держим
                    self._mark_voice(rec, t0, "поток")
                    if self.debug:
                        wait = time.perf_counter() - t0
                        self._on_status(f"· поток: заговорил через {wait:.1f}с "
                                        f"(первый кусок {getattr(tts, 'first_chunk_ms', 0):.0f} мс)")
                played += len(buf) / (48000 * 4)
                out.put(bytes(buf))
                buf = bytearray()
            if buf:
                if not started:
                    peak = float(np.abs(np.frombuffer(bytes(buf), dtype=np.int16)).max()) / 32768.0
                    player.begin_stream(peak)
                    self._mark_voice(rec, t0, "поток")
                played += len(buf) / (48000 * 4)
                out.put(bytes(buf))
        finally:
            out.put(None)
            pump.join(timeout=30.0)      # дослушать очередь до конца, иначе фраза обрывается
            player.end_stream()

        if not played:
            self._on_status(f"озвучка не удалась: {tts.last_error or 'поток пуст'}")
            return True
        if self.debug:
            dt = time.perf_counter() - t0
            self._on_status(f"· синтез потоком {dt:.1f}с → {played:.1f}с звука, RTF {dt / played:.2f}")
        return True

    def _speak_loop(self, io) -> None:
        while not self._stop.is_set():
            item = self._speak_q.get()
            if item is None:
                break
            # Своя фраза приходит парой (текст, запись для итогов) — отметить, когда зазвучала
            rec = None
            if isinstance(item, tuple):
                item, rec = item
            t0 = time.perf_counter()
            if rec is not None and "_queued" in rec:
                rec["tts_wait_s"] = t0 - rec["_queued"]     # ждала, пока договорит прошлая фраза
            if isinstance(item, str):
                # Синтез здесь, а не в worker: медленный TTS не должен задерживать распознавание следующих фраз
                if self._stream_speech(item, t0, rec):
                    continue
                pcm = self._tts.synth(item) if self._tts is not None else b""
                if not pcm:
                    self._on_status(f"озвучка не удалась: {self._tts.last_error if self._tts else 'нет TTS'}")
                    continue
                if self.debug:
                    audio_s = len(pcm) / (48000 * 4)
                    dt = time.perf_counter() - t0
                    rtf = f", RTF {dt / audio_s:.2f}" if audio_s else ""
                    wasted = getattr(self._tts, "last_wasted_s", 0.0)
                    waste = f", тишины срезано {wasted:.1f}с" if wasted > 0.3 else ""
                    self._on_status(f"· синтез {dt:.1f}с → {audio_s:.1f}с звука{rtf}{waste}")
            else:
                pcm = item
            if self.play_local is not None:
                if self.debug:
                    # Строку уровня считаем ДО try и через getattr: отладочный вывод не должен
                    # решать, прозвучит ли фраза. С ним внутри try любая мелочь здесь молча
                    # съедала воспроизведение — поймано тестом сразу после добавления
                    p = getattr(self, "player", None)
                    gain = getattr(p, "last_gain", 1.0)
                    cut = " (подрезано до потолка)" if getattr(p, "clipped", False) else ""
                    lvl = f", пик {p.peak_db:.0f} дБ → x{gain:.1f}{cut}" if p is not None and gain != 1.0 else ""
                    self._on_debug(f"· говорю в микрофон: {len(pcm) / (48000 * 4):.1f}с{lvl}")
                self._mark_voice(rec, t0, "целиком")
                try:
                    self.play_local(pcm)
                except Exception as e:  # noqa: BLE001
                    self._on_status(f"озвучка в устройство: {e}")
                continue
            vc = self.get_vc()
            if vc is None or not vc.is_connected():
                continue
            try:
                import discord  # есть только в режиме бота; в локальном сюда не доходим
                while vc.is_playing():
                    time.sleep(0.05)
                if self.debug:
                    self._on_debug(f"· говорю в канал: {len(pcm) / (48000 * 4):.1f}с")
                self._mark_voice(rec, t0, "целиком")
                vc.play(discord.PCMAudio(io.BytesIO(pcm)))
                _boost_thread(getattr(vc, "_player", None))
            except Exception as e:  # noqa: BLE001
                self._on_status(f"озвучка в канал: {e}")

    def say(self, ja_text: str) -> None:
        """Озвучить японский текст в канал (проверка связи при входе)."""
        if self._tts is None:
            return
        try:
            self._speak_q.put_nowait(ja_text)
        except queue.Full:
            pass

    def _recognize_mine(self, job: UserJob, speculative: bool = False) -> _MineDraft:
        """whisper + ru→ja для своей фразы. speculative — по черновику: пока фраза не
        подтвердилась, не трогаем ни память расшифровщика, ни контекст переводчика."""
        seg = job.segment
        tr = self._transcriber
        tr.language = job.lang
        # Японская подсказка имён русской речи только мешает — на время своей реплики убираем
        saved_prompt = getattr(tr, "initial_prompt", None)
        if saved_prompt is not None:
            tr.initial_prompt = None
        # Короткие реплики модель угадывает хуже длинных, а именно они уходят в синтез — ищем шире
        saved_beam = getattr(tr, "beam_size", None)
        want_beam = self.cfg.discord.mine_beam_size
        if saved_beam is not None and want_beam:
            tr.beam_size = want_beam
        saved_last = getattr(tr, "_last_text", None)
        t0 = time.perf_counter()
        try:
            res = tr.transcribe(audio=seg.asr_audio(), sample_rate=TARGET_SR,
                                start_time=seg.start_time, end_time=seg.end_time)
        finally:
            if saved_prompt is not None:
                tr.initial_prompt = saved_prompt
            if saved_beam is not None and want_beam:
                tr.beam_size = saved_beam
        draft = _MineDraft(t_asr=time.perf_counter() - t0, t_start=t0,
                           asr_state=getattr(tr, "_last_text", None))
        if speculative and saved_last is not None:
            # Расшифровщик помнит прошлый текст и выкидывает новый, если тот в нём целиком
            # (фильтр эха). Запомни он черновик «Иду.», а человек после паузы лишь кашлянет —
            # итоговое «Иду.» ушло бы в мусор как повтор. Откатываем; состояние «после»
            # применим, когда черновик подтвердится (_take_draft)
            tr._last_text = saved_last
        if res is None or not res.text.strip():
            return draft
        draft.res = res
        if self._to_ja is not None:
            hits0 = self._to_ja.cache_hits
            t1 = time.perf_counter()
            draft.ja, draft.ctx = self._translate(self._to_ja, res.text, mine=True, commit=not speculative)
            draft.t_tr = time.perf_counter() - t1
            draft.cached = self._to_ja.cache_hits > hits0
        return draft

    def _speculate(self, job: UserJob) -> None:
        """Посчитать черновик своей фразы, пока досиживается пауза. Ничего не выдаёт: результат
        ждёт итоговый сегмент (_take_draft) и выбрасывается, если человек договорил."""
        key = _seg_key(job.segment)
        with self._spec_lock:
            spec = self._spec.get(job.user_id)
            if spec is None or spec.get("key") != key:
                return                      # договорил, пока черновик стоял в очереди
        draft = self._recognize_mine(job, speculative=True)
        with self._spec_lock:
            spec = self._spec.get(job.user_id)
            if spec is not None and spec.get("key") == key:
                spec["draft"] = draft

    def _take_draft(self, job: UserJob) -> Optional[_MineDraft]:
        """Готовый результат черновика этой фразы — если он есть и звук совпал с итогом."""
        spec_map = getattr(self, "_spec", None)
        if spec_map is None:
            return None
        with self._spec_lock:
            spec = spec_map.pop(job.user_id, None)
        if spec is None or spec.get("key") != _seg_key(job.segment) or "draft" not in spec:
            return None
        draft = spec["draft"]
        tr = self._transcriber
        if draft.asr_state is not None and hasattr(tr, "_last_text"):
            tr._last_text = draft.asr_state      # как если бы распознали сейчас (см. _recognize_mine)
        self.spec_used += 1
        if self.debug:
            # Без черновика работа началась бы с приходом итога: выигрыш — сколько её уже сделано
            ahead = max(0.0, min(draft.t_asr + draft.t_tr, job.queued_at - draft.t_start))
            self._on_status(f"· черновик пригодился: распознавание начато заранее, выиграно ~{ahead:.1f}с "
                            f"(пригодилось {self.spec_used} из {self.spec_drafts})")
        return draft

    def _phrase_rec(self, job: UserJob) -> dict:
        """Запись фразы для итогов: конец речи = закрытие фразы минус прождённая тишина."""
        seg = job.segment
        now = time.perf_counter()
        tail = float(getattr(seg, "tail_s", 0.0) or 0.0)
        queued = getattr(job, "queued_at", now)
        picked = getattr(job, "picked_at", 0.0) or now
        return {"t": round(float(seg.start_time), 1), "wait_s": tail,
                "queue_s": max(0.0, picked - queued), "_end": queued - tail}

    def _context(self, of_mine: bool) -> tuple[str, int]:
        """Последние реплики одной стороны разговора — подсказка переводчику другой.

        of_mine=True — мои слова (их видит перевод собеседников, не больше discord.subtitle_context
        строк), False — собеседников (их видит перевод моей речи, не больше discord.voice_context).
        Не старше DIALOG_WINDOW_S. Время — по часам, а не по сегментам: у каждого потока свой счёт
        кадров, а в режиме бота Discord в паузах кадров не шлёт. Возвращает текст и число строк;
        ("", 0) — контекста нет.
        """
        n = int(getattr(self.cfg.discord, "subtitle_context" if of_mine else "voice_context", 0) or 0)
        dialog = getattr(self, "_dialog", None)
        if n <= 0 or not dialog:
            return "", 0
        now = time.time()
        lines = [(who, text) for t, mine, who, text in dialog
                 if mine == of_mine and now - t <= DIALOG_WINDOW_S][-n:]
        if of_mine:
            return "\n".join(text for _, text in lines), len(lines)
        # «собеседник:1» → «собеседник 1: …», иначе двоеточие подписи сливается с двоеточием строки
        return "\n".join(f"{who.replace(':', ' ')}: {text}" for who, text in lines), len(lines)

    def _translate(self, tr, text: str, mine: bool, **kw) -> tuple[str, int]:
        """Перевод с общим контекстом разговора: моя фраза (mine) — со словами собеседников перед
        ней, фраза собеседника — с моими. Без контекста вызов тот же, что и раньше.
        Моя фраза с предметом игры — ещё и с его японским названием (TO_JA_ITEMS), только в этот запрос.
        Возвращает перевод и число строк контекста (для итогов сессии)."""
        game = getattr(self, "_game", None)
        items = game.voice_terms(text) if mine and game is not None else ""
        if items:
            kw["extra_system"] = TO_JA_ITEMS.format(terms=items)
        ctx, n = self._context(of_mine=not mine)
        out = tr.translate(text, context=ctx, **kw) if ctx else tr.translate(text, **kw)
        return out, n

    def _note_line(self, mine: bool, who: str, text: str) -> None:
        """Итоговая реплика — в общий контекст. Черновики и промежуточные куски сюда не идут."""
        dialog = getattr(self, "_dialog", None)
        if dialog is not None and text.strip():
            dialog.append((time.time(), mine, who, text.strip()))

    def _process_mine(self, job: UserJob) -> None:
        seg = job.segment
        stats = getattr(self, "stats", None)
        rec = self._phrase_rec(job)
        draft = self._take_draft(job)
        rec["draft"] = draft is not None
        if draft is None:
            draft = self._recognize_mine(job)
        elif draft.res is not None and self._to_ja is not None:
            if draft.ja:
                # Фраза подтвердилась — перевод черновика становится частью контекста
                self._to_ja.remember(draft.res.text, draft.ja)
            else:
                # Перевод черновика не удался (сеть мигнула) — ещё раз, уже как обычно
                t1 = time.perf_counter()
                draft.ja, draft.ctx = self._translate(self._to_ja, draft.res.text, mine=True)
                draft.t_tr = time.perf_counter() - t1
        res, ja = draft.res, draft.ja
        if res is None:
            if stats is not None:
                stats.add_empty("mine")
            if self.debug:
                self._on_debug(f"· whisper({job.lang}): пусто ({seg.end_time - seg.start_time:.1f}с)")
            return
        self._note_line(True, job.name, res.text)
        rec.update(asr_s=draft.t_asr, tr_s=draft.t_tr, cached=draft.cached, chars=len(res.text), ctx=draft.ctx)
        if stats is not None:
            stats.add("mine", rec)
        self._warn_slow(draft.t_tr, "ru→ja")
        peak_db = _peak_db(seg.audio)
        if self.debug:
            cached = " (из кэша)" if draft.cached else ""
            self._on_status(f"· whisper {draft.t_asr:.1f}с (пик {peak_db:.0f} дБ, уверенность {res.confidence:.2f}), "
                            f"перевод {draft.t_tr:.1f}с{cached}")
        # Тихий вход — главная причина подмены слов («купи слона» → «пишет слона»): модель
        # угадывает по огрызкам. Ниже −25 дБ на самой фразе это уже слышно, говорим один раз
        if peak_db < -25.0 and not self._warned_quiet:
            self._warned_quiet = True
            self._on_status(f"ВНИМАНИЕ: твоя речь приходит тихой (пик {peak_db:.0f} дБ, надо выше −25). "
                            f"Whisper на таком подменяет слова. Подними уровень записи микрофона в Windows "
                            f"(Параметры → Звук → Ввод → Уровни) или discord.local_mic_gain в конфиге")
        if not ja:
            self._on_status(f"[я] {res.text}\n        ru→ja не удался: {self._to_ja.last_error if self._to_ja else 'переводчик выключен'}")
            return
        print(f"[я] {res.text}\n        → {ja}", flush=True)
        if self._output:
            self._output.add_segment(SpeakerSegment(text=res.text, speaker=job.name, start_time=res.start_time,
                                                    end_time=res.end_time, language=res.language,
                                                    confidence=res.confidence, translation=ja, source="Discord"))
        if self._overlay is not None and self._overlay.alive:
            self._overlay.push(f"я → {ja}", res.text)
        if self._tts is None:
            return
        rec["_queued"] = time.perf_counter()
        try:
            # синтез — в потоке озвучки, чтобы не тормозить распознавание; запись — чтобы отметить голос
            self._speak_q.put_nowait((ja, rec))
        except queue.Full:
            self._on_status("очередь озвучки переполнена, фраза пропущена")

    def _process(self, job: UserJob) -> None:
        if job.speculative:
            self._speculate(job)
            return
        if job.interim:
            self._interim(job)
            return
        d = self.cfg.discord
        mine = job.user_id == LOCAL_ME_ID or bool(job.user_id == d.my_user_id and d.my_user_id)
        if mine:
            if d.speak:
                self._process_mine(job)
                return
            if not d.translate_me:
                if not getattr(self, "_skip_shown", False):
                    self._skip_shown = True
                    self._on_status("своя речь пропущена: в config discord.speak = false (и translate_me = false)")
                return
        seg = job.segment
        stats = getattr(self, "stats", None)
        rec = self._phrase_rec(job)
        name = self._label_speaker(job)
        if ":" in name:
            rec["label"] = name
        self._transcriber.language = job.lang
        t_asr = time.perf_counter()
        res = self._transcriber.transcribe(audio=seg.asr_audio(), sample_rate=TARGET_SR,
                                           start_time=seg.start_time, end_time=seg.end_time)
        rec["asr_s"] = time.perf_counter() - t_asr
        if res is None:
            if stats is not None:
                stats.add_empty("peer")
            if self.debug:
                self._on_debug(f"· whisper: пусто ({name}, {seg.end_time - seg.start_time:.1f}с)")
            return
        tr = ""
        if self._translator is not None and job.lang == self.cfg.translation.src_lang:
            t_tr = time.perf_counter()
            tr, rec["ctx"] = self._translate(self._translator, res.text, mine=False)
            rec["tr_s"] = time.perf_counter() - t_tr
            self._warn_slow(rec["tr_s"], "субтитров")
            # Без перевода реплика собеседника выглядит просто японской строкой, и это легко
            # принять за норму: ровно так клиент 08.10 полчаса смотрел на оригинал, не зная, что
            # переводчик стучится в незапущенный LM Studio. Говорим вслух, но один раз
            if not tr and not self._warned_no_tr:
                self._warned_no_tr = True
                why = self._translator.last_error or "ответ пустой"
                self._on_status(f"ПЕРЕВОДА НЕТ, показываю оригинал. Причина: {why}")
        self._note_line(mine, name, res.text)
        entry = SpeakerSegment(text=res.text, speaker=name, start_time=res.start_time,
                               end_time=res.end_time, language=res.language, confidence=res.confidence,
                               translation=tr, source="Discord")
        if self._output:
            self._output.add_segment(entry)
        line = f"[{name}] {tr or res.text}"
        if self._on_line:
            self._on_line(entry)
        else:
            print(line + (f"\n        {res.text}" if tr else ""), flush=True)
        if self._overlay is not None and self._overlay.alive:
            # С ключом фразы: если её начало уже висит промежуточным субтитром, итог встанет на его место
            key = self._phrase_key(job)
            self._overlay.push(f"{name}: {tr or res.text}", res.text if tr else "", key=key)
            done = getattr(self, "_interim_done", None)
            if done is not None:
                if len(done) > 2000:
                    done.clear()
                done.add(key)
        rec["shown_s"] = time.perf_counter() - rec["_end"]
        if stats is not None:
            stats.add("peer", rec)


# ------------------------------------------------------------------ discord
def _patch_voice_recv_dave(on_status) -> None:
    """DAVE (E2EE голоса Discord, обязателен с марта 2026): после транспортной расшифровки кадры остаются
    MLS-шифротекстом, и opus падает с «corrupted stream», а поток приёма умирает. discord-ext-voice-recv 0.5.2
    этого не умеет (PR #58 в апстриме не слит) — расшифровываем сами через DaveSession, который discord.py>=2.7
    уже держит для отправки. Плюс: OpusError на одном кадре не должен убивать весь приём."""
    from discord.ext.voice_recv import opus as vr_opus

    dec = vr_opus.PacketDecoder
    if hasattr(dec, "_dave_decrypt"):
        return  # апстрим уже умеет
    try:
        import davey
    except ImportError:
        davey = None
        on_status("нет пакета davey: если Discord шифрует канал (DAVE), звук не расшифруется. "
                  "В venv: pip install -U \"discord.py[voice]\"")

    def _dave_decrypt(self, packet) -> None:
        if davey is None or not packet or not packet.decrypted_data:
            return
        st = getattr(self.sink.voice_client, "_connection", None)
        session = getattr(st, "dave_session", None)
        if session is None or not session.ready or getattr(st, "dave_protocol_version", 0) == 0:
            return
        if self._cached_id is None:
            return  # ssrc ещё не сопоставлен с пользователем — без него не выбрать ключ
        try:
            packet.decrypted_data = session.decrypt(int(self._cached_id), davey.MediaType.audio,
                                                    bytes(packet.decrypted_data))
            if not getattr(dec, "_dave_ok_shown", False):
                dec._dave_ok_shown = True
                on_status("DAVE: расшифровка голоса работает")
        except Exception:  # noqa: BLE001
            pass  # незашифрованные кадры (тишина/keepalive) — оставляем как есть

    def _process_packet(self, packet):
        member = self._get_cached_member()
        if member is None:
            self._cached_id = self.sink.voice_client._get_id_from_ssrc(self.ssrc)
            member = self._get_cached_member()
        self._dave_decrypt(packet)
        pcm = None
        if not self.sink.wants_opus():
            try:
                packet, pcm = self._decode_packet(packet)
            except Exception as e:  # noqa: BLE001  (discord.opus.OpusError и т.п.)
                n = getattr(self, "_decode_errors", 0) + 1
                self._decode_errors = n
                if n in (1, 50, 500):
                    on_status(f"opus не смог декодировать кадр ({n}-й): {e}")
                pcm = b""
        data = vr_opus.VoiceData(packet, member, pcm=pcm)
        self._last_seq = packet.sequence
        self._last_ts = packet.timestamp
        return data

    dec._dave_decrypt = _dave_decrypt
    dec._process_packet = _process_packet


def build_bot(cfg: AppConfig, vt: VoiceTranslator):
    import discord
    from discord import app_commands
    from discord.ext import voice_recv

    _patch_voice_recv_dave(vt._on_status)

    intents = discord.Intents.default()
    intents.voice_states = True
    client = discord.Client(intents=intents)
    tree = app_commands.CommandTree(client)
    state = {"vc": None}
    vt.get_vc = lambda: state["vc"]

    class Sink(voice_recv.AudioSink):
        def wants_opus(self) -> bool:
            return False

        def write(self, user, data) -> None:
            if user is None or not getattr(data, "pcm", None):
                return
            name = getattr(user, "display_name", None) or getattr(user, "name", str(user.id))
            vt.feed(user.id, name, data.pcm)

        @voice_recv.AudioSink.listener()
        def on_voice_member_speaking_stop(self, member) -> None:
            vt.speaking_stopped(member.id)

        def cleanup(self) -> None:
            pass

    @client.event
    async def on_ready():
        # Глобальный sync Discord раскатывает до часа; на конкретный сервер — мгновенно.
        try:
            for g in client.guilds:
                tree.copy_global_to(guild=g)
                await tree.sync(guild=g)
            await tree.sync()
        except Exception as e:  # noqa: BLE001
            print(f"sync команд: {e}", flush=True)
        print(f"Бот в сети как {client.user}. В Discord: /join в голосовом канале", flush=True)
        if cfg.discord.channel_id:
            ch = client.get_channel(cfg.discord.channel_id)
            if ch is not None:
                await _join(ch)

    async def _join(channel) -> None:
        if state["vc"] is not None:
            try:
                await state["vc"].disconnect(force=True)
            except Exception:  # noqa: BLE001
                pass
        vc = await channel.connect(cls=voice_recv.VoiceRecvClient)
        vc.listen(Sink())
        state["vc"] = vc
        vt._on_status(f"Подключён к «{channel.name}», слушаю")
        if cfg.discord.speak:
            # Проверка связи: если этого не слышно в канале — проблема в воспроизведении, а не в переводе
            await asyncio.sleep(1.5)
            await asyncio.get_running_loop().run_in_executor(None, vt.say, "翻訳ボット、接続しました。テスト、テスト。")

    @tree.command(name="join", description="Переводчик заходит в твой голосовой канал")
    async def join(interaction: discord.Interaction):
        ch = getattr(getattr(interaction.user, "voice", None), "channel", None)
        if ch is None:
            await interaction.response.send_message("Сначала зайди в голосовой канал", ephemeral=True)
            return
        await interaction.response.send_message(f"Захожу в «{ch.name}»", ephemeral=True)
        await _join(ch)

    @tree.command(name="leave", description="Переводчик выходит из канала")
    async def leave(interaction: discord.Interaction):
        vc = state["vc"]
        if vc is None:
            await interaction.response.send_message("Я не в канале", ephemeral=True)
            return
        vc.stop_listening()
        await vc.disconnect(force=True)
        state["vc"] = None
        await interaction.response.send_message("Вышел", ephemeral=True)

    return client


# Столько секунд одних нулей из Discord — строка в лог. 06.11 Voicemeeter был выключен, из Discord 13 минут
# шли нули, и окно молчало. Нули бывают и когда в канале просто молчат — поэтому одна строка, а не тревога
ZEROS_WARN_S = 120.0
VOICEMEETER_EXE = re.compile(r'"voicemeeter[^"]*\.exe"', re.I)


def voicemeeter_in(tasklist: str) -> bool:
    """Есть ли Voicemeeter (обычный, Banana, Potato) в выводе tasklist /FO CSV."""
    return bool(VOICEMEETER_EXE.search(tasklist or ""))


def voicemeeter_running() -> Optional[bool]:
    """Запущен ли Voicemeeter. None — не узнать (не Windows, tasklist не ответил)."""
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, timeout=5,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except Exception:  # noqa: BLE001
        return None
    return voicemeeter_in(out.decode("latin-1", errors="replace"))


def run_local(cfg: AppConfig, vt: VoiceTranslator, stop: Optional[threading.Event] = None) -> None:
    """Без бота: слушаем вывод Discord с виртуального кабеля и свой микрофон, озвучку играем в виртуальный микрофон.

    stop: событие для остановки снаружи. Из консоли не нужно (там Ctrl+C), а окну приложения
    нужен способ попросить выйти, не убивая процесс.

    На выходе — по Стопу или когда устройство не открылось — закрывает всё, что успело открыться, и
    останавливает переводчик. Порядок важен: входы, потом переводчик (озвучка доигрывает фразу), и
    только потом выход, в который она пишет. Раньше устройства открывались до try: не нашёлся
    микрофон — выход и звук Discord оставались открытыми и кормили брошенный переводчик."""
    from .local_audio import InputCapture, OutputPlayer

    d = cfg.discord
    player = peer = mic = None
    try:
        if "voicemeeter" in f"{d.local_discord_in} {d.local_tts_out}".lower() and voicemeeter_running() is False:
            vt._on_status("ВНИМАНИЕ: Voicemeeter не запущен — звук Discord не дойдёт до переводчика, а клон — до "
                          "твоего микрофона в Discord. Запусти Voicemeeter и нажми Старт ещё раз")
        if d.speak:
            player = OutputPlayer(d.local_tts_out, volume=d.tts_volume, target_db=d.tts_target_db)
            player.start()
            vt.play_local = player.play
            vt.player = player              # окну нужен доступ к громкости на лету
            norm = f", уровень {d.tts_target_db:g} дБ" if d.tts_target_db is not None else ", без нормализации"
            vol = (f", громкость x{d.tts_volume:g}" if d.tts_volume != 1.0 else "") + norm
            vt._on_status(f"Озвучка идёт в устройство: {player.device_name}{vol}")
            # Устройства — в итоги сессии: 06.11 Voicemeeter был выключен, и по файлу этого не понять
            vt.stats.setup["клон в"] = player.device_name
        # Детекторы речи — до открытия устройств, не в потоке приёма звука (VoiceTranslator.stream_for)
        vt.stream_for(LOCAL_PEER_ID, "собеседник", d.default_lang)
        if d.speak:
            vt.stream_for(LOCAL_ME_ID, "я", d.my_lang)
        peer = InputCapture(d.local_discord_in,
                            lambda x: vt.feed(LOCAL_PEER_ID, "собеседник", b"", f32=x, lang=d.default_lang))
        peer.start()
        vt._on_status(f"Слушаю Discord с устройства: {peer.device_name} ({d.default_lang})")
        vt.stats.setup["звук Discord"] = peer.device_name
        if "voicemeeter" not in peer.device_name.lower():
            vt._on_status("ВНИМАНИЕ: звук Discord должен идти с устройства Voicemeeter (Out B2), а не с микрофона. "
                          "Проверь discord.local_discord_in в config-discord.yaml")
        if d.speak:
            # Тихий микрофон (запись клиента была −46 дБ) → VAD не срабатывает. АРУ подтягивает до рабочего уровня
            mic = InputCapture(d.local_mic_in, lambda x: vt.feed(LOCAL_ME_ID, "я", b"", f32=x, lang=d.my_lang),
                               gain=d.local_mic_gain, auto_gain=d.local_mic_gain <= 0)
            mic.start()
            vt._on_status(f"Слушаю мой микрофон: {mic.device_name} ({d.my_lang}), "
                          + ("автоусиление" if mic.auto_gain else f"усиление x{mic.gain:g}"))
            vt.stats.setup["микрофон"] = mic.device_name
            if mic.device_name == peer.device_name:
                vt._on_status("ВНИМАНИЕ: микрофон и звук Discord — одно устройство, так работать не будет")
            vt.say("翻訳、接続しました。テスト、テスト。")
        vt._on_status("Локальный режим работает.")
        tick = 0
        warned_zeros = False
        while not (stop is not None and stop.is_set()):
            time.sleep(0.5)
            tick += 1
            silent = time.monotonic() - peer.last_sound
            if silent >= ZEROS_WARN_S and not warned_zeros:
                warned_zeros = True
                vt._on_status(f"ВНИМАНИЕ: из Discord уже {ago(silent)} одни нули — переводчик не слышит канал. "
                              "Если в канале говорят: проверь, что запущен Voicemeeter, в Discord устройство "
                              "вывода — Voicemeeter Aux Input, а у полосы AUX в Voicemeeter горит B2")
            elif silent < ZEROS_WARN_S:
                warned_zeros = False            # звук вернулся — следующая долгая тишина снова в лог
            if vt.debug and tick % 6 == 0:
                # Индикатор уровней: громче всего за эти 3 секунды, а не случайный блок.
                # Речь должна давать −20…−6 дБ, тишина ≈ −60…−120. Ниже −25 на речи whisper гадает
                parts = [f"Discord {peer.take_peak():.0f} дБ" + ("" if peer.blocks else " (нет данных!)")]
                if mic:
                    parts.append(f"микрофон {mic.take_peak():.0f} дБ" + ("" if mic.blocks else " (нет данных!)")
                                 + (f", x{mic.gain:.1f}" if mic.auto_gain else ""))
                vt._on_debug("· уровни: " + ", ".join(parts))
    except KeyboardInterrupt:
        pass
    finally:
        for dev in (mic, peer):
            if dev is not None:
                dev.stop()
        vt.stop()
        if player is not None:
            player.stop()


def main() -> None:
    p = argparse.ArgumentParser(description="Discord voice translator")
    p.add_argument("-c", "--config", default="config-discord.yaml")
    p.add_argument("--no-overlay", action="store_true")
    p.add_argument("--debug", action="store_true", help="печатать сегменты и пустые ответы whisper")
    p.add_argument("--local", action="store_true", help="без бота: звук с аудиоустройств (Voicemeeter), см. discord.mode")
    p.add_argument("--list-devices", action="store_true", help="показать имена аудиоустройств и выйти")
    a = p.parse_args()
    if a.list_devices:
        from .local_audio import list_audio_devices
        for dev in list_audio_devices():
            if dev["loopback"]:
                continue
            kind = "запись" if dev["in"] > 0 else "вывод"
            print(f"[{kind:6}] {dev['name']}")
        return
    cfg = load_config(a.config)
    local = a.local or cfg.discord.mode == "local"
    token = os.environ.get(cfg.discord.token_env, "")
    if not token and not local:
        print(f"Нет токена: задай переменную окружения {cfg.discord.token_env}", file=sys.stderr)
        sys.exit(2)
    overlay = None
    if cfg.overlay.enabled and not a.no_overlay:
        overlay = SubtitleOverlay.from_config(cfg.overlay)
    from .dpi import enable_dpi_awareness
    enable_dpi_awareness()       # до создания окна оверлея, иначе промах мимо второго монитора
    _boost_process()
    vt = VoiceTranslator(cfg, overlay=overlay, debug=a.debug)
    vt.start()
    if local:
        try:
            run_local(cfg, vt)
        finally:
            vt.stop()
        return
    client = build_bot(cfg, vt)
    import logging
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        client.run(token, log_handler=None)
    finally:
        vt.stop()


if __name__ == "__main__":
    main()
