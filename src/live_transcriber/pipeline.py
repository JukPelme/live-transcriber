"""Оркестратор: связывает захват, VAD, транскрибацию и диаризацию в realtime-пайплайн."""

from __future__ import annotations

import os
import queue
import signal
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .audio_capture import AudioCapture, find_loopback_device, list_devices
from .config import AppConfig, unknown_line
from .diarizer import HybridDiarizer, SpeakerSegment
from .gpu_memory import release_gpu_memory
from .output import SessionOutput
from .overlay import SubtitleOverlay
from .session_stats import SessionStats, ago
from .speaker import SpeakerEmbedder, VoiceEnroller, VoiceProfile
from .twitch_chat import TwitchChat, tts_duration_s
from .transcriber import REJECT_EMPTY, WhisperTranscriber, TranscriptionResult, make_transcriber
from .translator import NLLBTranslator
from .vad import SileroVAD, SpeechSegment
from .source_monitor import SourceMonitor

SILENCE_DB = -50.0     # тише — не распознаём (тот же порог, что у Discord-переводчика)


def _rms_db(audio) -> float:
    a = np.asarray(audio, dtype=np.float32)
    return 20 * np.log10(float(np.sqrt((a * a).mean())) + 1e-9) if a.size else -120.0


@dataclass
class _Job:
    """Фраза в очереди на распознавание: когда VAD её отдал и не промежуточный ли это кусок."""
    segment: SpeechSegment
    interim: bool = False
    queued_at: float = field(default_factory=time.perf_counter)


def _suppress_warnings() -> None:
    """Подавляет неинформативные warnings от torchcodec, lightning и т.д."""
    warnings.filterwarnings("ignore", message=".*torchcodec.*")
    warnings.filterwarnings("ignore", message=".*libtorchcodec.*")
    warnings.filterwarnings("ignore", message=".*Redirecting import.*")
    warnings.filterwarnings("ignore", message=".*ModelCheckpoint.*")
    warnings.filterwarnings("ignore", message=".*upgrade_checkpoint.*")
    warnings.filterwarnings("ignore", message=".*task-dependent loss.*")
    warnings.filterwarnings("ignore", message=".*Found keys that are not in the model.*")
    warnings.filterwarnings("ignore", message=".*triton not found.*")
    # CUDA compatibility warning (не подавляем — пусть видит)
    os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"


class Pipeline:
    """Realtime pipeline: Capture → VAD → Whisper → [NLLB] → Diarization → Output/[Overlay].

    Архитектура:
    - Основной поток: аудио захват (sounddevice callback)
    - VAD поток: обрабатывает фреймы, формирует сегменты речи
    - Worker поток: транскрибация + перевод + диаризация (GPU-bound)
    - Overlay поток: tkinter-окно с субтитрами (если включён)
    """

    def __init__(self, config: AppConfig, debug: bool = False,
                 on_segment=None, on_status=None, keyboard: bool = True,
                 overlay: Optional[SubtitleOverlay] = None):
        """
        on_segment(SpeakerSegment) — колбэк для GUI на каждую реплику (из worker-потока).
        on_status(str) — колбэк для статусных сообщений (загрузка моделей, ошибки).
        keyboard — читать клавиши из консоли (False для GUI без консоли).
        overlay — готовый экземпляр оверлея (GUI создаёт его с master=окно приложения).
        """
        self._external_overlay = overlay
        self._last_mt_error = ""
        self.config = config
        self._running = False
        self._paused = False
        self._debug = debug
        self._on_segment = on_segment
        self._on_status = on_status
        self._keyboard = keyboard

        # Очереди между потоками
        self._audio_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=500)
        self._speech_queue: queue.Queue[Optional[SpeechSegment]] = queue.Queue(maxsize=50)

        # Компоненты (инициализируются в start)
        self._capture: Optional[AudioCapture] = None
        self._vad: Optional[SileroVAD] = None
        self._transcriber: Optional[WhisperTranscriber] = None
        self._diarizer: Optional[HybridDiarizer] = None
        self._output: Optional[SessionOutput] = None
        self._translator: Optional[NLLBTranslator] = None
        # Словарь игры (только у перевода LLM): предметы и способности из данных игры идут в запрос той
        # фразы, где прозвучали (_mt), а не все в каждый
        self._game = None
        self._overlay: Optional[SubtitleOverlay] = None
        # Фильтр голоса стримера
        self._embedder: Optional[SpeakerEmbedder] = None
        self._profile: Optional[VoiceProfile] = None
        self._enroller: Optional[VoiceEnroller] = None
        self._enroll_name: str = ""
        self._enroll_done_cb = None
        self.dropped_segments: int = 0
        # Чат Twitch
        self._chat: Optional[TwitchChat] = None
        self._t0_wall: float = 0.0
        self.chat_hits: int = 0
        # Итоги сессии: задержка от конца речи до субтитра и что выкинуто по дороге (session_stats.py).
        # Стрим 09.10 показал ~45% сказанного, а где терялось остальное, в файле сессии не было
        self.stats = SessionStats()
        self._lost_frames_s: float = 0.0          # кадры, не влезшие в очередь VAD
        # Когда в последний раз пришёл не ноль (sound_status): «ждём речь…» не отличала молчание стримера от
        # звука, который до окна не доходит вовсе
        self._last_sound: float = 0.0
        self._silence_warned = False
        self._dead_warned = False
        # Промежуточные субтитры длинных фраз (_interim): ключи фраз, у которых уже показан итог
        self._interim_done: set = set()
        self.interims_shown: int = 0

        # Потоки
        self._vad_thread: Optional[threading.Thread] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._keyboard_thread: Optional[threading.Thread] = None

        # Мониторинг источников аудио
        self._source_monitor: Optional[SourceMonitor] = None

        # Событие остановки
        self._stop_event = threading.Event()

    def start(self) -> None:
        """Инициализирует компоненты и запускает пайплайн."""
        _suppress_warnings()

        cfg = self.config
        self._running = True
        # Личный config-my-stream.yaml поверх пресета: видно, что человек поменял у себя
        if getattr(cfg, "source_preset", ""):
            ov = list(cfg.overrides or [])
            self._print_status(f"Личный конфиг поверх {cfg.source_preset}"
                               + (f", твои настройки ({len(ov)}): {', '.join(ov[:12])}"
                                  + (f" и ещё {len(ov) - 12}" if len(ov) > 12 else "") if ov
                                  else ": своих настроек нет, всё из пресета"))
        if unknown_line(cfg):
            self._print_status(unknown_line(cfg))

        # 1. Output
        self._output = SessionOutput(
            output_dir=cfg.output.dir,
            filename_template=cfg.output.filename_template,
            console=cfg.output.console,
            rich_console=cfg.output.rich_console,
        )

        # 2. Загрузка моделей
        self._print_status("Загрузка Silero VAD...")
        # На стриме детектор конца фразы по умолчанию выключен (config-stream.yaml): пауза тут и так
        # короткая, ускорять нечего, а ошибка детектора рубит речь на огрызки — проверено 08.10
        from .turn_detector import make_turn_detector
        self._turn = make_turn_detector(cfg.vad, log=self._print_status)
        # Промежуточные субтитры: 09.10 треть речи стримерши шла кусками от 4.5 до 10 с, и субтитр
        # ждал конца куска. Только на оверлее — без него показывать их негде
        interim_s = float(getattr(cfg.overlay, "interim_s", 0.0) or 0.0) if cfg.overlay.enabled else 0.0
        self._vad = SileroVAD(
            threshold=cfg.vad.threshold,
            min_speech_s=cfg.vad.min_speech_s,
            silence_s=cfg.vad.silence_s,
            soft_cut_s=cfg.vad.soft_cut_s,
            soft_cut_prob=cfg.vad.soft_cut_prob,
            max_speech_s=cfg.vad.max_speech_s,
            sample_rate=cfg.audio.sample_rate,
            turn_detector=self._turn,
            turn_check_silence_s=cfg.vad.turn_check_silence_s,
            interim_every_s=interim_s,
            on_interim=self._on_interim if interim_s > 0 else None,
            pre_roll_s=cfg.vad.pre_roll_s,
            post_roll_s=cfg.vad.post_roll_s,
        )

        self._print_status(f"Загрузка ASR: {cfg.transcription.qwen_model if cfg.transcription.backend == 'qwen3-asr' else cfg.transcription.model}...")
        self._transcriber = make_transcriber(cfg.transcription)
        self._transcriber.load()

        # 2b. Перевод — грузим сразу, чтобы первая реплика не ждала модель
        if cfg.translation.enabled and cfg.translation.backend == "llm":
            from .llm_translator import LLMTranslator
            self._print_status(f"Переводчик LLM: {cfg.translation.llm_base_url} "
                               f"({cfg.translation.src_lang}→{cfg.translation.tgt_lang})...")
            # Словарь игры (герои, объекты карты): только подсказка переводу, в whisper не идёт.
            # Не загрузился — переводим без него, стрим из-за словаря не встаёт. В подсказке — ручной
            # словарь (герои, сокращения японцев), предметы и способности из данных игры — по фразе (_mt)
            game_ja_ru = ""
            if getattr(cfg.translation, "game", ""):
                from .game_terms import load_game_terms
                try:
                    game = load_game_terms(cfg.translation.game)
                    game_ja_ru = game.ja_ru(game_data=False)
                    self._game = game
                    self._print_status(f"Словарь игры: {game.describe()}" + (
                        "; предметы и способности — в запрос той фразы, где прозвучали" if game.from_game_data else ""))
                except Exception as e:  # noqa: BLE001
                    self._print_status(f"словарь игры не загрузился ({e}) — перевожу без него")
            self._translator = LLMTranslator(
                base_url=cfg.translation.llm_base_url,
                model=cfg.translation.llm_model,
                api_key_env=cfg.translation.llm_api_key_env,
                src_lang=cfg.translation.src_lang,
                tgt_lang=cfg.translation.tgt_lang,
                glossary=cfg.translation.glossary,
                domain=cfg.translation.domain,
                names=cfg.transcription.initial_prompt,
                game_terms=game_ja_ru,
                provider=getattr(cfg.translation, "llm_provider", ""),
                context_lines=cfg.translation.llm_context_lines,
                temperature=cfg.translation.llm_temperature,
                timeout_s=cfg.translation.llm_timeout_s,
            )
            self._translator.cache_max_chars = cfg.translation.cache_max_chars
            self._translator.load()
            if self._translator.last_error:
                self._print_status(f"ВНИМАНИЕ: {self._translator.last_error}")
            else:
                self._print_status(f"LLM модель: {self._mt_name()}")
        elif cfg.translation.enabled:
            self._print_status(f"Загрузка переводчика {cfg.translation.model} "
                               f"({cfg.translation.src_lang}→{cfg.translation.tgt_lang})...")
            self._translator = NLLBTranslator(
                model_name=cfg.translation.model,
                src_lang=cfg.translation.src_lang,
                tgt_lang=cfg.translation.tgt_lang,
                device=cfg.translation.device,
                compute_type=cfg.translation.compute_type,
                num_beams=cfg.translation.num_beams,
                glossary=cfg.translation.glossary,
            )
            self._translator.load()

        # 2c. Оверлей субтитров
        if cfg.overlay.enabled and self._external_overlay is not None:
            self._overlay = self._external_overlay
            self._overlay.start()
            self._print_status("Оверлей субтитров: " + ((("запущен: " + self._overlay.describe()) if self._overlay.alive else "НЕ ПОДНЯЛСЯ " + getattr(self._overlay, "last_error", ""))))
        elif cfg.overlay.enabled:
            self._overlay = SubtitleOverlay.from_config(cfg.overlay)
            self._overlay.start()
            self._print_status("Оверлей субтитров: " + ((("запущен: " + self._overlay.describe()) if self._overlay.alive else "НЕ ПОДНЯЛСЯ " + getattr(self._overlay, "last_error", ""))))

        # 2d. Отпечаток голоса стримера (фильтр чужих голосов / бота-озвучки)
        if cfg.speaker.enabled or cfg.speaker.profile:
            try:
                self._embedder = SpeakerEmbedder(model_dir=cfg.speaker.model_dir, sample_rate=cfg.audio.sample_rate)
                self._print_status("Загрузка модели голоса (WeSpeaker ONNX, 26 МБ)...")
                self._embedder.load()
                if cfg.speaker.profile:
                    self._profile = VoiceProfile.load(cfg.speaker.profile)
                    if self._profile.features != self._embedder.features:
                        self._print_status(f"ВНИМАНИЕ: профиль записан признаками «{self._profile.features}», сейчас "
                                           f"«{self._embedder.features}» — перезапиши голос")
                    self._profile.threshold = cfg.speaker.threshold
                    self._print_status(f"Фильтр голоса: {self._profile.name}, порог {self._profile.threshold:.2f}"
                                       + ("" if cfg.speaker.enabled else " (выключен)"))
            except Exception as e:  # noqa: BLE001
                self._print_status(f"Фильтр голоса не поднялся: {e}")
                self._embedder = None
                self._profile = None

        # 2e. Чат Twitch по IRC
        if cfg.twitch.enabled and cfg.twitch.channel:
            self._chat = TwitchChat(cfg.twitch.channel,
                                    on_message=(self._on_chat_message if cfg.twitch.show_chat else None))
            self._chat.start()
            self._print_status(f"Чат Twitch: #{self._chat.channel}, задержка стрима {cfg.twitch.delay_s:.0f} с")

        # 3. Мониторинг источников и диаризация
        self._start_diarization()

        # 4. Аудио-устройство
        self._capture = AudioCapture(
            device_name=cfg.audio.device,
            sample_rate=cfg.audio.sample_rate,
            channels=cfg.audio.channels,
            block_ms=cfg.audio.block_ms,
            on_audio=self._on_audio_frame,
        )
        self._print_status(f"Захват аудио: {self._capture.device_name}")

        # 5. Запуск потоков
        self._vad_thread = threading.Thread(target=self._vad_loop, daemon=True, name="vad")
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True, name="worker")
        self._keyboard_thread = threading.Thread(target=self._keyboard_loop, daemon=True, name="keyboard")
        self._vad_thread.start()
        self._worker_thread.start()
        if self._keyboard:
            self._keyboard_thread.start()

        # 6. Запуск захвата
        import time as _time
        self._t0_wall = _time.time()
        self._last_sound = time.monotonic()
        self._capture.start()
        keys = "[Q] выход  [P] пауза  [M] маркер"
        if self._overlay is not None:
            keys += "  [O] показать/скрыть оверлей"
        self._print_status(f"Запущено! Клавиши: {keys}\n")
        # Что работает — в итоги сессии и JSON: модель стримового переводчика 09.10 нигде не записана
        t, spk = cfg.transcription, cfg.speaker
        asr = t.qwen_model if t.backend == "qwen3-asr" else f"{t.model} ({t.compute_type})"
        on = self._profile is not None and spk.enabled
        self.stats.setup = {
            # С какого устройства слушали: 06.11 по файлу было не понять, слышало ли окно стрим вообще
            "звук": self._capture.device_name,
            "распознавание": asr,
            "перевод": self._mt_name() if self._translator is not None else "выкл",
            "словарь игры": cfg.translation.game or "нет",
            "фильтр голоса": f"{self._profile.name}, порог {spk.threshold:.2f}" if on else "выкл",
            "промежуточные субтитры": f"каждые {interim_s:g} с" if interim_s else "выкл",
        }

    def _start_diarization(self) -> None:
        """Монитор источников и метки говорящих — только если диаризация включена. В пресете стрима она
        выключена (говорит одна стримерша), а монитор всё равно опрашивал звуковые сессии Windows раз
        в секунду, и результат никто не читал."""
        cfg = self.config
        if not cfg.diarization.enabled:
            return
        self._source_monitor = SourceMonitor(poll_interval=1.0)
        self._source_monitor.start()
        self._print_status("Мониторинг источников аудио...")
        self._print_status("Инициализация диаризации (pitch/energy)...")
        self._diarizer = HybridDiarizer(
            source_monitor=self._source_monitor,
            pitch_threshold=cfg.diarization.pitch_threshold,
            energy_weight=cfg.diarization.energy_weight,
            centroid_weight=cfg.diarization.centroid_weight,
            max_speakers=cfg.diarization.max_speakers,
            memory_s=cfg.diarization.memory_s,
        )

    def _mt_name(self) -> str:
        """«google/gemini-3.5-flash-lite через google-ai-studio» — что на самом деле переводит."""
        tr, t = self._translator, self.config.translation
        if t.backend != "llm":
            return f"NLLB {t.model.split('/')[-1]}"
        name = getattr(tr, "model", "") or "первая модель сервера"
        prov = getattr(tr, "provider", "")
        return name + (f" через {prov}" if prov and "openrouter.ai" in str(getattr(tr, "base_url", "")) else "")

    def stop(self) -> None:
        """Останавливает пайплайн. Не зависает."""
        if not self._running:
            return
        self._running = False
        self._stop_event.set()

        # Останавливаем захват первым делом
        if self._capture:
            try:
                self._capture.stop()
            except Exception:
                pass

        # Очищаем очереди чтобы потоки не блокировались
        self._drain_queue(self._audio_queue)
        self._drain_queue(self._speech_queue)

        # Sentinel-ы
        try:
            self._audio_queue.put_nowait(None)
        except queue.Full:
            pass
        try:
            self._speech_queue.put_nowait(None)
        except queue.Full:
            pass

        # Останавливаем монитор источников
        if self._source_monitor:
            self._source_monitor.stop()

        if self._overlay:
            self._overlay.stop()
        if self._chat:
            self._chat.stop()

        # Ждём потоки с коротким таймаутом
        for t in [self._vad_thread, self._worker_thread]:
            if t and t.is_alive():
                t.join(timeout=2)

        self._report()

        # Финализация
        if self._output:
            path = self._output.finalize()
            self._print_status(f"\nСессия сохранена: {path}")
            self._print_status(f"Сегментов: {self._output.segment_count}, "
                               f"Спикеров: {self._diarizer.speaker_count if self._diarizer else 0}")

            # Автоэкспорт в TXT
            if self._output.segment_count > 0:
                try:
                    from .export import export_txt
                    txt_path = export_txt(path)
                    self._print_status(f"Текст: {txt_path}")
                except Exception:
                    pass
        self._free_models()

    def _free_models(self) -> None:
        """Отпустить модели на Стопе. Окно держит конвейер до своего события «остановлено», а внутри
        него связки по кругу (захват звука и незапущенный поток клавиш держат колбэки конвейера).
        Без этого whisper оставался в видеопамяти, и каждый Старт грузил рядом ещё один (01.11)."""
        self._transcriber = self._translator = self._embedder = self._enroller = None
        line = release_gpu_memory()
        if line:
            self._print_status(line)

    def _report(self) -> None:
        """Итоги сессии в лог и в JSON (поле stats): задержка субтитра и куда делась речь."""
        stats = getattr(self, "stats", None)
        if stats is None:
            return
        vad = self._vad
        if vad is not None and getattr(vad, "short_dropped_s", 0.0):
            stats.add_drop(f"обрывки короче {vad.min_speech_s:g} с", vad.short_dropped_s, count=vad.short_dropped)
        if self._lost_frames_s:
            stats.add_drop("кадры не влезли в очередь", self._lost_frames_s, count=0)
        for line in stats.summary(interims=self.interims_shown, peer_title="Речь стрима"):
            self._print_status(line)
        if self._output:
            self._output.meta["stats"] = stats.as_dict(interims=self.interims_shown)

    def wait(self) -> None:
        """Ожидает завершения (Ctrl+C или Q)."""
        def handler(sig, frame):
            self._print_status("\nОстановка...")
            self._stop_event.set()

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

        # Ждём сигнала остановки
        self._stop_event.wait()
        self.stop()

    def toggle_pause(self) -> None:
        """Переключает паузу."""
        self._paused = not self._paused
        state = "ПАУЗА" if self._paused else "ЗАПИСЬ"
        self._print_status(f"\n>>> {state} <<<\n")

    def add_marker(self) -> None:
        """Добавляет маркер в текущую позицию."""
        if self._output:
            import time
            marker_time = time.time() - self._output._start_time.timestamp()
            self._output.add_marker(marker_time)
            self._print_status(f"\n>>> МАРКЕР [{self._output._format_time(marker_time)}] <<<\n")

    def _keyboard_loop(self) -> None:
        """Поток обработки клавиатуры."""
        try:
            if sys.platform == "win32":
                import msvcrt
                while self._running:
                    if msvcrt.kbhit():
                        key = msvcrt.getch().decode("utf-8", errors="ignore").lower()
                        if key == "q":
                            self._print_status("\nВыход...")
                            self._stop_event.set()
                            return
                        elif key == "p":
                            self.toggle_pause()
                        elif key == "m":
                            self.add_marker()
                        elif key == "o" and self._overlay is not None:
                            self._overlay.toggle_visible()
                    else:
                        self._stop_event.wait(timeout=0.1)
            else:
                # Linux/macOS
                import select
                import tty
                import termios
                old_settings = termios.tcgetattr(sys.stdin)
                try:
                    tty.setcbreak(sys.stdin.fileno())
                    while self._running:
                        if select.select([sys.stdin], [], [], 0.1)[0]:
                            key = sys.stdin.read(1).lower()
                            if key == "q":
                                self._print_status("\nВыход...")
                                self._stop_event.set()
                                return
                            elif key == "p":
                                self.toggle_pause()
                            elif key == "m":
                                self.add_marker()
                            elif key == "o" and self._overlay is not None:
                                self._overlay.toggle_visible()
                finally:
                    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        except Exception:
            pass  # Если терминал не поддерживает — просто не обрабатываем клавиши

    def _on_audio_frame(self, frame: np.ndarray) -> None:
        """Callback от AudioCapture — кладёт фрейм в очередь VAD."""
        if frame.size and float(np.abs(frame).max()) > 1e-6:
            self._last_sound = time.monotonic()
        sec = len(frame) / self.config.audio.sample_rate
        if self._paused:
            self.stats.paused_s += sec
            return
        try:
            self._audio_queue.put_nowait(frame)
        except queue.Full:
            self._lost_frames_s += sec          # VAD не успевает: звук пропадает, пишем в итоги

    SOUND_SHOW_S = 30.0     # столько без звука — «звука нет N с» в строке «Сейчас» окна
    SOUND_WARN_S = 120.0    # а столько — одна строка в лог (и в logs/)

    def sound_status(self) -> tuple[str, str]:
        """(кусок строки «Сейчас», строка в лог или ""). Окно зовёт раз в 5 с.

        06.11 окно стрима не переводило, пока всё не перезапустили, а «Сейчас» писала «ждём речь…» — так же,
        как когда стример просто молчит. Теперь видно, что звук не приходит вовсе и с какого устройства его
        ждём. Захват, который сам остановился (WASAPI бросает поток, когда устройство пропало или его забрали),
        — отдельно: его лечит только Стоп и Старт."""
        cap = self._capture
        if cap is None or not self._running:
            return "", ""
        if not getattr(cap, "alive", True):
            warn = "" if self._dead_warned else (f"ВНИМАНИЕ: захват звука с «{cap.device_name}» остановился "
                                                 "(устройство пропало или переключилось). Нажми Стоп и Старт")
            self._dead_warned = True
            return "захват звука остановился — нажми Стоп и Старт", warn
        self._dead_warned = False
        silent = time.monotonic() - self._last_sound
        if silent < self.SOUND_SHOW_S:
            self._silence_warned = False
            return "", ""
        warn = ""
        if silent >= self.SOUND_WARN_S and not self._silence_warned:
            self._silence_warned = True
            warn = (f"ВНИМАНИЕ: {ago(silent)} нет звука с «{cap.device_name}». Если стрим играет — звук идёт мимо: "
                    "выбери в поле «Устройство» то, куда играет браузер, и нажми Стоп и Старт")
        return f"звука нет {ago(silent)} · устройство «{cap.device_name}»", warn

    def _vad_loop(self) -> None:
        """Поток VAD: читает фреймы, детектит речь, отправляет сегменты."""
        import time as _time
        _last_level_print = 0
        _frame_count = 0
        _max_level = 0.0

        while self._running:
            try:
                frame = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if frame is None:
                break

            # Диагностика: уровень аудио каждые 3 сек (только --debug)
            _frame_count += 1
            if self._debug:
                rms = float(np.sqrt(np.mean(frame ** 2)))
                _max_level = max(_max_level, rms)
                now = _time.time()
                if now - _last_level_print >= 3.0:
                    peak_db = 20 * np.log10(_max_level + 1e-10)
                    bars = int(min(_max_level * 200, 30))
                    bar_str = chr(9608) * bars + chr(9617) * (30 - bars)
                    self._print_status(f"  Audio: [{bar_str}] peak={peak_db:.0f}dB  frames={_frame_count}")
                    _last_level_print = now
                    _max_level = 0.0

            segment = self._vad.process_frame(frame)
            if segment is not None:
                if self._debug:
                    dur = segment.end_time - segment.start_time
                    self._print_status(f"  VAD: segment {dur:.1f}s")
                self._enqueue(segment)

    def _enqueue(self, segment: SpeechSegment) -> None:
        try:
            self._speech_queue.put(_Job(segment), timeout=1.0)
        except queue.Full:
            # Распознавание не успевает за речью — фраза пропадает. Раньше молча
            self._drop("очередь переполнена", segment.end_time - segment.start_time)

    def _worker_loop(self) -> None:
        """Поток обработки: транскрибация + диаризация."""
        while self._running:
            try:
                job = self._speech_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if job is None:
                break
            picked = time.perf_counter()
            try:
                if not isinstance(job, _Job):
                    self._process_segment(job)                   # голый сегмент — как раньше
                elif job.interim:
                    self._interim(job.segment)
                else:
                    self._process_segment(job.segment, queued_at=job.queued_at, picked_at=picked)
            except Exception as e:  # noqa: BLE001
                # Раньше исключение здесь молча убивало поток: субтитры кончались до конца стрима
                self._print_status(f"ошибка обработки фразы: {type(e).__name__}: {e}")

    def _process_segment(self, segment: SpeechSegment, queued_at: Optional[float] = None,
                         picked_at: Optional[float] = None) -> None:
        """Транскрибирует и диаризирует один сегмент."""
        if not self._running:
            return
        # Запись для итогов: «конец речи» = момент, когда VAD отдал фразу, минус прождённая тишина
        now = time.perf_counter()
        queued = queued_at if queued_at is not None else now
        tail = float(getattr(segment, "tail_s", 0.0) or 0.0)
        rec = {"t": round(float(segment.start_time), 1), "wait_s": tail,
               "queue_s": max(0.0, (picked_at or now) - queued), "_end": queued - tail}
        # Ключ фразы — по началу ДО обрезки чужого голоса: по нему итог встанет на место промежуточного
        key = self._phrase_key(segment)

        segment = self._screen(segment, final=True)
        if segment is None:
            return
        rec["dur"] = segment.end_time - segment.start_time

        t_asr = time.perf_counter()
        result = self._transcriber.transcribe(
            audio=segment.asr_audio(),                  # с запасом 0.3 с до и после (vad.pre_roll_s)
            sample_rate=segment.sample_rate,
            start_time=segment.start_time,
            end_time=segment.end_time,
        )
        rec["asr_s"] = time.perf_counter() - t_asr
        if result is None:
            self._drop(getattr(self._transcriber, "last_reject", "") or REJECT_EMPTY, rec["dur"])
            return
        # Фраза осталась, но куски её whisper отсеял (низкая уверенность, петля повторов)
        for reason, sec in (getattr(self._transcriber, "last_drops", None) or {}).items():
            self._drop(reason, sec)
            rec["dur"] = max(0.0, rec["dur"] - sec)

        # Диаризация: source monitor + pitch/energy (или один говорящий)
        if self.config.diarization.enabled:
            speaker = self._diarizer.identify(
                audio=segment.audio,
                sample_rate=segment.sample_rate,
                timestamp=segment.start_time,
            )
        else:
            speaker = "Stream"

        # Перевод: ошибка переводчика не должна ронять транскрибацию
        translation = ""
        if self._translator is not None:
            t_tr = time.perf_counter()
            try:
                translation = self._mt(self._translator, result.text)
                err = getattr(self._translator, "last_error", "")
                if not translation and err and err != self._last_mt_error:
                    self._last_mt_error = err
                    self._print_status(f"Перевод не удался: {err}")
            except Exception as e:  # noqa: BLE001
                # Ошибки сети переводчик ловит сам (last_error) — сюда долетают только баги кода.
                # Раньше без --debug их глотали: субтитры шли оригиналом, а в логе ни слова
                err = f"{type(e).__name__}: {e}"
                if err != self._last_mt_error:
                    self._last_mt_error = err
                    self._print_status(f"Перевод упал: {err}")
            rec["tr_s"] = time.perf_counter() - t_tr

        speaker_segment = SpeakerSegment(
            text=result.text,
            speaker=speaker,
            start_time=result.start_time,
            end_time=result.end_time,
            language=result.language,
            confidence=result.confidence,
            translation=translation if translation != result.text else "",
        )
        self._output.add_segment(speaker_segment)

        if self._overlay is not None and self._overlay.alive:
            # С ключом фразы: если её начало уже висит промежуточным субтитром, итог встанет на его место
            self._overlay.push(speaker_segment.translation or result.text, result.text, key=key)
            if len(self._interim_done) > 2000:
                self._interim_done.clear()
            self._interim_done.add(key)
        rec["shown_s"] = time.perf_counter() - rec["_end"]
        self.stats.add("peer", rec)

        if self._on_segment is not None:
            try:
                self._on_segment(speaker_segment)
            except Exception:  # noqa: BLE001
                pass

    def _screen(self, segment: SpeechSegment, final: bool = True) -> Optional[SpeechSegment]:
        """Фильтры до whisper: озвучка чата и чужой голос. Возвращает сегмент (возможно, обрезанный
        по краям) или None — выкинут. final=False — промежуточный кусок: ничего не печатаем и не
        считаем, запись голоса не трогаем (пока она идёт, промежуточных субтитров нет)."""
        dur = segment.end_time - segment.start_time
        # Чат Twitch: сообщение пришло → через delay_s бот читает его на стриме. Если сегмент попадает
        # в это окно — он «чатовый»: порог голоса ужесточаем, а без профиля просто выкидываем.
        chat_suspect = False
        thr_shift = 0.0
        if self._chat is not None and self._t0_wall:
            tw = self.config.twitch
            seg_a = self._t0_wall + segment.start_time
            seg_b = self._t0_wall + segment.end_time
            # сообщения, чья озвучка могла пересечься с сегментом
            cands = self._chat.recent(seg_a - tw.delay_s - 20.0, seg_b - tw.delay_s + 1.0)
            for m in cands:
                read_a = m.t_wall + tw.delay_s - 1.0
                read_b = m.t_wall + tw.delay_s + tw.window_after_s + tts_duration_s(m.text)
                if read_a <= seg_b and seg_a <= read_b:
                    chat_suspect = True
                    break
            if chat_suspect:
                if final:
                    self.chat_hits += 1
                thr_shift = tw.threshold_boost
                if self._profile is None or not self.config.speaker.enabled:
                    if tw.drop_without_profile:
                        if final:
                            self.dropped_segments += 1
                            self._drop("озвучка чата", dur)
                            self._print_status(f"· пропуск {dur:.1f}с: озвучка чата")
                        return None
            else:
                thr_shift = -tw.threshold_relax

        # Отпечаток голоса: запись профиля и/или фильтр. Считаем до whisper — экономим GPU
        if self._embedder is not None and (self._enroller is not None or
                                           (self._profile is not None and self.config.speaker.enabled)):
            if self._enroller is not None and not final:
                return None
            try:
                emb = self._embedder.embed(segment.audio)
            except Exception as e:  # noqa: BLE001
                emb = None
                if self._debug and final:
                    self._print_status(f"  speaker error: {e}")
            if self._enroller is not None:
                if emb is not None:
                    self._enroller.add(segment.audio, segment.sample_rate)
                self._print_status(f"Запись голоса: {self._enroller.seconds:.0f}/{self._enroller.min_seconds:.0f} с")
                if self._enroller.done:
                    self._finish_enroll()
            elif (self._profile is not None and self.config.speaker.enabled and emb is not None
                  and dur >= self.config.speaker.min_check_s):
                thr = min(0.9, max(0.1, self._profile.threshold + thr_shift))
                kept, a, b, sim = self._profile.trim(self._embedder, segment.audio, thr)
                if kept is None:
                    if final:
                        self.dropped_segments += 1
                        self._drop("чужой голос", dur)
                        tag = ", чат" if chat_suspect else ""
                        self._print_status(f"· пропуск {dur:.1f}с, похожесть {sim:.2f} < {thr:.2f}{tag}")
                    return None
                cut = dur - (b - a)
                if cut >= 0.8:
                    # Обрезали чужой голос по краям: whisper получит только стримера
                    if final:
                        self._drop("чужой голос по краям", cut)
                        self._print_status(f"· обрезано {cut:.1f}с чужого голоса из {dur:.1f}с")
                    segment = SpeechSegment(audio=kept, start_time=segment.start_time + a,
                                            end_time=segment.start_time + b, sample_rate=segment.sample_rate)
        return segment

    def _drop(self, reason: str, seconds: float) -> None:
        """Речь выкинута до субтитра — в итоги сессии (раньше пропадала молча)."""
        stats = getattr(self, "stats", None)
        if stats is not None:
            stats.add_drop(reason, seconds)

    @staticmethod
    def _phrase_key(segment: SpeechSegment) -> tuple:
        """Фраза: промежуточные куски и итог начинаются в один момент (vad._speech_start)."""
        return ("stream", round(float(segment.start_time), 3))

    # ------------------------------------------------- промежуточные субтитры
    def _on_interim(self, segment: SpeechSegment) -> None:
        """Начало длинной фразы от VAD: показать субтитр, не дожидаясь конца.

        Лучшее усилие: если рабочий поток занят (в очереди ждёт итоговая фраза), кусок пропускаем —
        промежуточный субтитр не имеет права задерживать настоящие. Зовётся из потока VAD.
        """
        ov = self._overlay
        if ov is None or not getattr(ov, "alive", False) or self._paused:
            return
        if not self._speech_queue.empty() or _rms_db(segment.audio) < SILENCE_DB:
            return
        try:
            self._speech_queue.put_nowait(_Job(segment, interim=True))
        except queue.Full:
            pass

    def _interim(self, segment: SpeechSegment) -> None:
        """Промежуточный субтитр: whisper и перевод сказанного на сейчас — только на экран.

        Следов не оставляет: память расшифровщика откатывается (иначе фильтр повторов выбросил бы
        итог, совпавший с куском), перевод не идёт в контекст (commit=False), в файл сессии и итоги
        не пишется. Фильтры чата и голоса — те же, что у итога: иначе на экране мелькала бы
        озвучка чата, которую итог потом выкинет. Итоговый субтитр той же фразы заменит строку.
        """
        key = self._phrase_key(segment)
        ov = self._overlay
        if (key in self._interim_done or not self._speech_queue.empty()
                or ov is None or not getattr(ov, "alive", False)):
            return                      # фраза уже закончилась или ждут дела поважнее
        segment = self._screen(segment, final=False)
        if segment is None:
            return
        tr_ = self._transcriber
        saved_last = getattr(tr_, "_last_text", None)
        try:
            res = tr_.transcribe(audio=segment.asr_audio(), sample_rate=segment.sample_rate,
                                 start_time=segment.start_time, end_time=segment.end_time)
        finally:
            if saved_last is not None:
                tr_._last_text = saved_last
        if res is None or not res.text.strip() or key in self._interim_done:
            return
        text = ""
        if self._translator is not None:
            try:
                # NLLB контекста не помнит и commit не знает; LLM — помнит, черновик туда не пишем
                tr = self._translator
                text = self._mt(tr, res.text, commit=False) if hasattr(tr, "remember") else tr.translate(res.text)
            except Exception:  # noqa: BLE001
                text = ""
        if key not in self._interim_done and ov.alive:
            ov.push(text or res.text, res.text if text else "", key=key, interim=True)
            self.interims_shown += 1

    def _mt(self, tr, text: str, **kw) -> str:
        """Перевод фразы LLM: предметы и способности игры, похожие на её слова, — в конец подсказки только
        этого запроса (GAME_ITEMS). Обычная фраза идёт как раньше. Словарь есть только у LLM (start)."""
        game = getattr(self, "_game", None)
        items = game.subtitle_terms(text) if game is not None else ""
        if items:
            from .llm_translator import GAME_ITEMS
            kw["extra_system"] = GAME_ITEMS.format(terms=items)
        return tr.translate(text, **kw)

    @staticmethod
    def _drain_queue(q: queue.Queue) -> None:
        """Очищает очередь."""
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def _on_chat_message(self, m) -> None:
        self._print_status(f"· чат {m.nick}: {m.text[:80]}")

    # ---------------------------------------------------------- голос
    def start_enroll(self, name: str, on_done=None) -> bool:
        """Начать запись отпечатка: следующие ~enroll_seconds речи усредняются в профиль <name>."""
        if self._embedder is None:
            try:
                self._embedder = SpeakerEmbedder(model_dir=self.config.speaker.model_dir,
                                                 sample_rate=self.config.audio.sample_rate)
                self._embedder.load()
            except Exception as e:  # noqa: BLE001
                self._print_status(f"Модель голоса не поднялась: {e}")
                return False
        self._enroll_name = name.strip() or "streamer"
        self._enroll_done_cb = on_done
        self._enroller = VoiceEnroller(self._embedder, min_seconds=self.config.speaker.enroll_seconds)
        self._print_status(f"Запись голоса «{self._enroll_name}»: говорить должен только стример, "
                           f"нужно ~{self.config.speaker.enroll_seconds:.0f} с речи")
        return True

    def cancel_enroll(self) -> None:
        self._enroller = None

    def _finish_enroll(self) -> None:
        enr, self._enroller = self._enroller, None
        prof = enr.build(self._enroll_name, threshold=self.config.speaker.threshold)
        if prof is None:
            self._print_status("Запись голоса не удалась: речи не было")
            return
        pdir = Path(self.config.speaker.profiles_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        path = pdir / f"{self._enroll_name}.json"
        prof.save(path)
        self._profile = prof
        self.config.speaker.profile = str(path)
        self._print_status(f"Голос записан: {path} ({prof.n_samples} кусков, {enr.seconds:.0f} с)")
        if self._enroll_done_cb:
            try:
                self._enroll_done_cb(str(path))
            except Exception:  # noqa: BLE001
                pass

    def set_speaker_filter(self, enabled: bool, threshold: Optional[float] = None) -> None:
        self.config.speaker.enabled = enabled
        if threshold is not None:
            self.config.speaker.threshold = threshold
            if self._profile is not None:
                self._profile.threshold = threshold

    @property
    def enrolling(self) -> bool:
        return self._enroller is not None

    def toggle_overlay(self) -> None:
        """Показать/скрыть оверлей (для GUI)."""
        if self._overlay is not None:
            self._overlay.toggle_visible()

    def recenter_overlay(self) -> None:
        """Вернуть оверлей на главный экран (для GUI, если он уехал на другой монитор)."""
        if self._overlay is not None:
            self._overlay.recenter()

    @property
    def paused(self) -> bool:
        return self._paused

    def _print_status(self, msg: str) -> None:
        """Печатает статусное сообщение (консоль и/или GUI-колбэк)."""
        if self._on_status is not None:
            try:
                self._on_status(msg.strip())
            except Exception:  # noqa: BLE001
                pass
        if self._output and self._output._rich_console:
            self._output._rich_console.print(f"[dim]{msg}[/dim]")
        elif self.config.output.console:
            print(msg)
