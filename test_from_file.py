#!/usr/bin/env python3
"""Тестовый скрипт: прогоняет WAV/MP3 файл через пайплайн.

Использование:
    python test_from_file.py recording.wav
    python test_from_file.py interview.mp3 --model small --realtime
    python test_from_file.py meeting.wav --language auto
"""

import argparse
import sys
import queue
import threading
from pathlib import Path

from live_transcriber.config import load_config
from live_transcriber.file_input import FileAudioSource
from live_transcriber.vad import SileroVAD
from live_transcriber.transcriber import WhisperTranscriber
from live_transcriber.diarizer import OnlineDiarizer, SpeakerSegment
from live_transcriber.output import SessionOutput


def main():
    parser = argparse.ArgumentParser(description="Test transcription from audio file")
    parser.add_argument("file", help="Путь к аудио-файлу (WAV, MP3, FLAC, OGG)")
    parser.add_argument("-c", "--config", default="config.yaml", help="Конфиг")
    parser.add_argument("--model", default=None, help="Модель Whisper")
    parser.add_argument("--language", default=None, help="Язык (ru/en/auto)")
    parser.add_argument("--realtime", action="store_true", help="Эмулировать realtime скорость")
    args = parser.parse_args()

    if not Path(args.file).exists():
        print(f"Файл не найден: {args.file}")
        sys.exit(1)

    cfg = load_config(args.config)
    if args.model:
        cfg.transcription.model = args.model
    if args.language:
        cfg.transcription.language = args.language

    # Инициализация
    print("Загрузка VAD...")
    vad = SileroVAD(
        threshold=cfg.vad.threshold,
        min_speech_s=cfg.vad.min_speech_s,
        silence_s=cfg.vad.silence_s,
        sample_rate=cfg.audio.sample_rate,
    )

    print(f"Загрузка Whisper ({cfg.transcription.model})...")
    transcriber = WhisperTranscriber(
        model_name=cfg.transcription.model,
        device=cfg.transcription.device,
        compute_type=cfg.transcription.compute_type,
        language=cfg.transcription.language,
        beam_size=cfg.transcription.beam_size,
    )
    transcriber.load()

    print("Загрузка модели диаризации...")
    diarizer = OnlineDiarizer(
        embedding_model=cfg.diarization.embedding_model,
        hf_token=cfg.diarization.hf_token,
        similarity_threshold=cfg.diarization.similarity_threshold,
        max_speakers=cfg.diarization.max_speakers,
        device=cfg.transcription.device,
    )
    diarizer.load()

    output = SessionOutput(
        output_dir=cfg.output.dir,
        filename_template=cfg.output.filename_template,
        console=cfg.output.console,
        rich_console=cfg.output.rich_console,
    )

    # Загрузка файла
    print(f"Загрузка аудио: {args.file}")
    speech_queue = queue.Queue()

    def on_frame(frame):
        seg = vad.process_frame(frame)
        if seg is not None:
            speech_queue.put(seg)

    source = FileAudioSource(
        file_path=args.file,
        sample_rate=cfg.audio.sample_rate,
        block_ms=cfg.audio.block_ms,
        realtime=args.realtime,
        on_audio=on_frame,
    )
    duration = source.load()
    print(f"Длительность: {duration:.1f} сек")
    mode = "realtime" if args.realtime else "fast"
    print(f"Режим: {mode}")
    print("=" * 50)

    # Обработчик сегментов в отдельном потоке
    done = threading.Event()

    def worker():
        while not done.is_set() or not speech_queue.empty():
            try:
                seg = speech_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            result = transcriber.transcribe(
                audio=seg.audio,
                sample_rate=seg.sample_rate,
                start_time=seg.start_time,
                end_time=seg.end_time,
            )
            if result is None:
                continue

            speaker = diarizer.identify(seg.audio, seg.sample_rate)

            output.add_segment(SpeakerSegment(
                text=result.text,
                speaker=speaker,
                start_time=result.start_time,
                end_time=result.end_time,
                language=result.language,
                confidence=result.confidence,
            ))

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    # Стримим аудио
    source.stream()

    # Flush VAD
    last_seg = vad.flush()
    if last_seg:
        speech_queue.put(last_seg)

    done.set()
    worker_thread.join(timeout=30)

    # Результат
    path = output.finalize()
    print("=" * 50)
    print(f"Сегментов: {output.segment_count}")
    print(f"Спикеров: {diarizer.speaker_count}")
    print(f"JSON: {path}")


if __name__ == "__main__":
    main()
