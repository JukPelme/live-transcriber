"""Оркестратор: связывает захват, VAD, транскрибацию и диаризацию в realtime-пайплайн."""

from __future__ import annotations

import os
import queue
import signal
import sys
import threading
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

from .audio_capture import AudioCapture, find_loopback_device, list_devices
from .config import AppConfig
from .diarizer import HybridDiarizer, SpeakerSegment
from .output import SessionOutput
from .overlay import SubtitleOverlay
from .speaker import SpeakerEmbedder, VoiceEnroller, VoiceProfile
from .twitch_chat import TwitchChat, tts_duration_s
from .transcriber import WhisperTranscriber, TranscriptionResult, make_transcriber
from .translator import NLLBTranslator
from .vad import SileroVAD, SpeechSegment
from .source_monitor import SourceMonitor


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
            # Не загрузился — переводим без него, стрим из-за словаря не встаёт
            game_ja_ru = ""
            if getattr(cfg.translation, "game", ""):
                from .game_terms import load_game_terms
                try:
                    game = load_game_terms(cfg.translation.game)
                    game_ja_ru = game.ja_ru()
                    self._print_status(f"Словарь игры: {game.name}, {len(game.entries)} названий")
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
                self._print_status(f"LLM модель: {self._translator.model}")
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
            self._overlay = SubtitleOverlay(
                badge_text=cfg.overlay.badge_text,
                badge_color=cfg.overlay.badge_color,
                lines=cfg.overlay.lines,
                font_size=cfg.overlay.font_size,
                font=cfg.overlay.font,
                show_original=cfg.overlay.show_original,
                fade_s=cfg.overlay.fade_s,
                position=cfg.overlay.position,
                margin_px=cfg.overlay.margin_px,
                width_ratio=cfg.overlay.width_ratio,
            )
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

        # 3. Мониторинг источников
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
        self._capture.start()
        keys = "[Q] выход  [P] пауза  [M] маркер"
        if self._overlay is not None:
            keys += "  [O] показать/скрыть оверлей"
        self._print_status(f"Запущено! Клавиши: {keys}\n")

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
        if self._paused:
            return
        try:
            self._audio_queue.put_nowait(frame)
        except queue.Full:
            pass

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
                try:
                    self._speech_queue.put(segment, timeout=1.0)
                except queue.Full:
                    pass

    def _worker_loop(self) -> None:
        """Поток обработки: транскрибация + диаризация."""
        while self._running:
            try:
                segment = self._speech_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if segment is None:
                break

            self._process_segment(segment)

    def _process_segment(self, segment: SpeechSegment) -> None:
        """Транскрибирует и диаризирует один сегмент."""
        if not self._running:
            return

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
                self.chat_hits += 1
                thr_shift = tw.threshold_boost
                if self._profile is None or not self.config.speaker.enabled:
                    if tw.drop_without_profile:
                        self.dropped_segments += 1
                        self._print_status(f"· пропуск {segment.end_time - segment.start_time:.1f}с: озвучка чата")
                        return
            else:
                thr_shift = -tw.threshold_relax

        # Отпечаток голоса: запись профиля и/или фильтр. Считаем до whisper — экономим GPU
        if self._embedder is not None and (self._enroller is not None or
                                           (self._profile is not None and self.config.speaker.enabled)):
            try:
                emb = self._embedder.embed(segment.audio)
            except Exception as e:  # noqa: BLE001
                emb = None
                if self._debug:
                    self._print_status(f"  speaker error: {e}")
            if self._enroller is not None:
                if emb is not None:
                    self._enroller.add(segment.audio, segment.sample_rate)
                self._print_status(f"Запись голоса: {self._enroller.seconds:.0f}/{self._enroller.min_seconds:.0f} с")
                if self._enroller.done:
                    self._finish_enroll()
            elif (self._profile is not None and self.config.speaker.enabled and emb is not None
                  and (segment.end_time - segment.start_time) >= self.config.speaker.min_check_s):
                dur = segment.end_time - segment.start_time
                thr = min(0.9, max(0.1, self._profile.threshold + thr_shift))
                kept, a, b, sim = self._profile.trim(self._embedder, segment.audio, thr)
                if kept is None:
                    self.dropped_segments += 1
                    tag = ", чат" if chat_suspect else ""
                    self._print_status(f"· пропуск {dur:.1f}с, похожесть {sim:.2f} < {thr:.2f}{tag}")
                    return
                cut = dur - (b - a)
                if cut >= 0.8:
                    # Обрезали чужой голос по краям: whisper получит только стримера
                    self._print_status(f"· обрезано {cut:.1f}с чужого голоса из {dur:.1f}с")
                    segment = SpeechSegment(audio=kept, start_time=segment.start_time + a,
                                            end_time=segment.start_time + b, sample_rate=segment.sample_rate)

        result = self._transcriber.transcribe(
            audio=segment.audio,
            sample_rate=segment.sample_rate,
            start_time=segment.start_time,
            end_time=segment.end_time,
        )
        if result is None:
            return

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
            try:
                translation = self._translator.translate(result.text)
                err = getattr(self._translator, "last_error", "")
                if not translation and err and err != self._last_mt_error:
                    self._last_mt_error = err
                    self._print_status(f"Перевод не удался: {err}")
            except Exception as e:  # noqa: BLE001
                if self._debug:
                    self._print_status(f"  MT error: {e}")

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
            self._overlay.push(speaker_segment.translation or result.text, result.text)

        if self._on_segment is not None:
            try:
                self._on_segment(speaker_segment)
            except Exception:  # noqa: BLE001
                pass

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
