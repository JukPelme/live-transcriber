"""Оркестратор: связывает захват, VAD, транскрибацию и диаризацию в realtime-пайплайн."""

from __future__ import annotations

import queue
import signal
import threading
import time
from typing import Optional

import numpy as np

from .audio_capture import AudioCapture, find_loopback_device, list_devices
from .config import AppConfig
from .diarizer import OnlineDiarizer, SpeakerSegment
from .output import SessionOutput
from .transcriber import WhisperTranscriber, TranscriptionResult
from .vad import SileroVAD, SpeechSegment


class Pipeline:
    """Realtime pipeline: Capture → VAD → Whisper → Diarization → Output.

    Архитектура:
    - Основной поток: аудио захват (sounddevice callback)
    - VAD поток: обрабатывает фреймы, формирует сегменты речи
    - Worker поток: транскрибация + диаризация (GPU-bound)
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self._running = False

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

    def start(self) -> None:
        """Инициализирует компоненты и запускает пайплайн."""
        cfg = self.config
        self._running = True

        # 1. Output
        self._output = SessionOutput(
            output_dir=cfg.output.dir,
            filename_template=cfg.output.filename_template,
            console=cfg.output.console,
            rich_console=cfg.output.rich_console,
        )

        # 2. Загрузка моделей (последовательно, показываем прогресс)
        self._print_status("Загрузка Silero VAD...")
        self._vad = SileroVAD(
            threshold=cfg.vad.threshold,
            min_speech_s=cfg.vad.min_speech_s,
            silence_s=cfg.vad.silence_s,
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

        # 3. Аудио-устройство (WASAPI Loopback на Windows)
        self._capture = AudioCapture(
            device_name=cfg.audio.device,
            sample_rate=cfg.audio.sample_rate,
            channels=cfg.audio.channels,
            block_ms=cfg.audio.block_ms,
            on_audio=self._on_audio_frame,
        )
        self._print_status(f"Захват аудио: {self._capture.device_name}")

        # 4. Запуск потоков
        self._vad_thread = threading.Thread(target=self._vad_loop, daemon=True, name="vad")
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True, name="worker")
        self._vad_thread.start()
        self._worker_thread.start()

        # 5. Запуск захвата
        self._capture.start()
        self._print_status("Запущено! Нажмите Ctrl+C для остановки.\n")

    def stop(self) -> None:
        """Останавливает пайплайн."""
        self._running = False

        # Останавливаем захват
        if self._capture:
            self._capture.stop()

        # Отправляем sentinel-ы в очереди
        self._audio_queue.put(None)
        self._speech_queue.put(None)

        # Ждём потоки
        if self._vad_thread and self._vad_thread.is_alive():
            self._vad_thread.join(timeout=3)
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5)

        # Flush VAD
        if self._vad:
            seg = self._vad.flush()
            if seg is not None:
                self._process_segment(seg)

        # Финализация
        if self._output:
            path = self._output.finalize()
            self._print_status(f"\nСессия сохранена: {path}")
            self._print_status(f"Сегментов: {self._output.segment_count}, "
                               f"Спикеров: {self._diarizer.speaker_count if self._diarizer else 0}")

    def wait(self) -> None:
        """Ожидает завершения (Ctrl+C)."""
        stop_event = threading.Event()

        def handler(sig, frame):
            self._print_status("\nОстановка...")
            stop_event.set()

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

        stop_event.wait()
        self.stop()

    def _on_audio_frame(self, frame: np.ndarray) -> None:
        """Callback от AudioCapture — кладёт фрейм в очередь VAD."""
        try:
            self._audio_queue.put_nowait(frame)
        except queue.Full:
            pass  # Пропускаем фрейм при переполнении

    def _vad_loop(self) -> None:
        """Поток VAD: читает фреймы, детектит речь, отправляет сегменты."""
        while self._running:
            try:
                frame = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if frame is None:
                break

            segment = self._vad.process_frame(frame)
            if segment is not None:
                try:
                    self._speech_queue.put(segment, timeout=1.0)
                except queue.Full:
                    pass  # Пропускаем при переполнении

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
        # Транскрибация
        result = self._transcriber.transcribe(
            audio=segment.audio,
            sample_rate=segment.sample_rate,
            start_time=segment.start_time,
            end_time=segment.end_time,
        )
        if result is None:
            return

        # Диаризация
        speaker = self._diarizer.identify(
            audio=segment.audio,
            sample_rate=segment.sample_rate,
        )

        # Вывод
        speaker_segment = SpeakerSegment(
            text=result.text,
            speaker=speaker,
            start_time=result.start_time,
            end_time=result.end_time,
            language=result.language,
            confidence=result.confidence,
        )
        self._output.add_segment(speaker_segment)

    def _print_status(self, msg: str) -> None:
        """Печатает статусное сообщение."""
        if self._output and self._output._rich_console:
            self._output._rich_console.print(f"[dim]{msg}[/dim]")
        else:
            print(msg)
