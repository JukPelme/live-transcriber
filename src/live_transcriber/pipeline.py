"""Оркестратор: связывает захват, VAD, транскрибацию и диаризацию в realtime-пайплайн."""

from __future__ import annotations

import os
import queue
import signal
import sys
import threading
import warnings
from typing import Optional

import numpy as np

from .audio_capture import AudioCapture, find_loopback_device, list_devices
from .config import AppConfig
from .diarizer import OnlineDiarizer, SpeakerSegment
from .output import SessionOutput
from .transcriber import WhisperTranscriber, TranscriptionResult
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
    """Realtime pipeline: Capture → VAD → Whisper → Diarization → Output.

    Архитектура:
    - Основной поток: аудио захват (sounddevice callback)
    - VAD поток: обрабатывает фреймы, формирует сегменты речи
    - Worker поток: транскрибация + диаризация (GPU-bound)
    """

    def __init__(self, config: AppConfig, debug: bool = False):
        self.config = config
        self._running = False
        self._paused = False
        self._debug = debug

        # Очереди между потоками
        self._audio_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=500)
        self._speech_queue: queue.Queue[Optional[SpeechSegment]] = queue.Queue(maxsize=50)

        # Компоненты (инициализируются в start)
        self._capture: Optional[AudioCapture] = None
        self._vad: Optional[SileroVAD] = None
        self._transcriber: Optional[WhisperTranscriber] = None
        self._diarizer: Optional[OnlineDiarizer] = None
        self._output: Optional[SessionOutput] = None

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

        # 1. Output
        self._output = SessionOutput(
            output_dir=cfg.output.dir,
            filename_template=cfg.output.filename_template,
            console=cfg.output.console,
            rich_console=cfg.output.rich_console,
        )

        # 2. Загрузка моделей
        self._print_status("Загрузка Silero VAD...")
        self._vad = SileroVAD(
            threshold=cfg.vad.threshold,
            min_speech_s=cfg.vad.min_speech_s,
            silence_s=cfg.vad.silence_s,
            max_speech_s=cfg.vad.max_speech_s,
            sample_rate=cfg.audio.sample_rate,
        )

        self._print_status("Загрузка Whisper модели...")
        self._transcriber = WhisperTranscriber(
            model_name=cfg.transcription.model,
            device=cfg.transcription.device,
            compute_type=cfg.transcription.compute_type,
            language=cfg.transcription.language,
            beam_size=cfg.transcription.beam_size,
        )
        self._transcriber.load()

        self._print_status("Загрузка модели диаризации...")
        self._diarizer = OnlineDiarizer(
            embedding_model=cfg.diarization.embedding_model,
            hf_token=cfg.diarization.hf_token,
            similarity_threshold=cfg.diarization.similarity_threshold,
            max_speakers=cfg.diarization.max_speakers,
            device=cfg.transcription.device,
        )
        self._diarizer.load()

        # 3. Мониторинг источников
        self._source_monitor = SourceMonitor(poll_interval=1.0)
        self._source_monitor.start()
        self._print_status("Мониторинг источников аудио...")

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
        self._keyboard_thread.start()

        # 6. Запуск захвата
        self._capture.start()
        self._print_status("Запущено! Клавиши: [Q] выход  [P] пауза  [M] маркер\n")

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

    # Сегменты длиннее этого — пробуем разделить по спикерам через окна
    LONG_SEGMENT_THRESHOLD = 5.0

    def _process_segment(self, segment: SpeechSegment) -> None:
        """Транскрибирует и диаризирует один сегмент."""
        if not self._running:
            return

        result = self._transcriber.transcribe(
            audio=segment.audio,
            sample_rate=segment.sample_rate,
            start_time=segment.start_time,
            end_time=segment.end_time,
        )
        if result is None:
            return

        # Определяем источник аудио
        source = ""
        if self._source_monitor:
            source = self._source_monitor.get_active_source_label()

        duration = segment.end_time - segment.start_time

        # Длинный сегмент + есть 2+ спикера + есть word timestamps → оконное разделение
        if (duration >= self.LONG_SEGMENT_THRESHOLD
                and self._diarizer.speaker_count >= 2
                and result.words):
            self._process_long_segment(segment, result, source)
        else:
            # Обычная диаризация (создаёт спикеров)
            speaker = self._diarizer.identify(
                audio=segment.audio,
                sample_rate=segment.sample_rate,
            )
            speaker_segment = SpeakerSegment(
                text=result.text,
                speaker=speaker,
                start_time=result.start_time,
                end_time=result.end_time,
                language=result.language,
                confidence=result.confidence,
                source=source,
            )
            self._output.add_segment(speaker_segment)

    def _process_long_segment(self, segment, result, source: str) -> None:
        """Длинный сегмент — разбиваем по спикерам через окна."""
        # Получаем спикеров по окнам (только существующие, без создания новых)
        speaker_windows = self._diarizer.assign_windowed(
            audio=segment.audio,
            sample_rate=segment.sample_rate,
        )

        # Один спикер — выводим как обычно
        speakers_set = set(w[2] for w in speaker_windows)
        if len(speakers_set) == 1:
            speaker_segment = SpeakerSegment(
                text=result.text,
                speaker=speaker_windows[0][2],
                start_time=result.start_time,
                end_time=result.end_time,
                language=result.language,
                confidence=result.confidence,
                source=source,
            )
            self._output.add_segment(speaker_segment)
            return

        # Несколько спикеров — разрезаем текст по word timestamps
        words = result.words
        if not words:
            return

        def get_speaker_for_time(t):
            for w_start, w_end, spk in speaker_windows:
                if w_start <= t < w_end:
                    return spk
            return speaker_windows[-1][2]

        # Группируем слова по спикеру
        groups = []
        cur_spk = None
        cur_words = []
        cur_start = 0.0

        for w in words:
            spk = get_speaker_for_time(w.start)
            if spk != cur_spk:
                if cur_words and cur_spk:
                    text = " ".join(cw.word for cw in cur_words)
                    groups.append((cur_spk, text, cur_start, cur_words[-1].end))
                cur_spk = spk
                cur_words = [w]
                cur_start = w.start
            else:
                cur_words.append(w)

        if cur_words and cur_spk:
            text = " ".join(cw.word for cw in cur_words)
            groups.append((cur_spk, text, cur_start, cur_words[-1].end))

        for spk, text, g_start, g_end in groups:
            if not text.strip():
                continue
            speaker_segment = SpeakerSegment(
                text=text.strip(),
                speaker=spk,
                start_time=segment.start_time + g_start,
                end_time=segment.start_time + g_end,
                language=result.language,
                confidence=result.confidence,
                source=source,
            )
            self._output.add_segment(speaker_segment)

    @staticmethod
    def _drain_queue(q: queue.Queue) -> None:
        """Очищает очередь."""
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def _print_status(self, msg: str) -> None:
        """Печатает статусное сообщение."""
        if self._output and self._output._rich_console:
            self._output._rich_console.print(f"[dim]{msg}[/dim]")
        else:
            print(msg)
