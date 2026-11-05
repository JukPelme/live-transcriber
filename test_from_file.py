#!/usr/bin/env python3
"""Тестовый скрипт: прогоняет аудио-файл через пайплайн (VAD → Whisper → [NLLB] → диаризация).

Нужен, чтобы отладить перевод на записи стрима ДО live-запуска: не надо ждать эфира.

Использование:
    python test_from_file.py recording.wav
    python test_from_file.py stream.mp3 -c config-stream.yaml          # японский + перевод + оверлей
    python test_from_file.py stream.mp3 -c config-stream.yaml --no-overlay --realtime
    python test_from_file.py meeting.wav --language auto
"""

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

from live_transcriber.config import load_config
from live_transcriber.diarizer import HybridDiarizer, SpeakerSegment
from live_transcriber.file_input import FileAudioSource
from live_transcriber.output import SessionOutput
from live_transcriber.overlay import SubtitleOverlay
from live_transcriber.transcriber import make_transcriber
from live_transcriber.translator import NLLBTranslator
from live_transcriber.vad import SileroVAD


def main():
    parser = argparse.ArgumentParser(description="Test transcription/translation from audio file")
    parser.add_argument("file", help="Путь к аудио-файлу (WAV, MP3, FLAC, OGG)")
    parser.add_argument("-c", "--config", default="config.yaml", help="Конфиг")
    parser.add_argument("--model", default=None, help="Модель Whisper")
    parser.add_argument("--asr", default=None, choices=["whisper", "qwen3-asr"], help="Движок распознавания")
    parser.add_argument("--language", default=None, help="Язык (ru/ja/en/auto)")
    parser.add_argument("--translate", default=None, metavar="SRC:TGT", help="Перевод, напр. ja:ru")
    parser.add_argument("--no-translate", action="store_true", help="Выключить перевод из конфига")
    parser.add_argument("--overlay", action="store_true", help="Показывать оверлей")
    parser.add_argument("--no-overlay", action="store_true", help="Не показывать оверлей")
    parser.add_argument("--realtime", action="store_true", help="Эмулировать realtime скорость")
    args = parser.parse_args()

    if not Path(args.file).exists():
        print(f"Файл не найден: {args.file}")
        sys.exit(1)

    cfg = load_config(args.config)
    if args.model:
        cfg.transcription.model = args.model
    if args.asr:
        cfg.transcription.backend = args.asr
    if args.language:
        cfg.transcription.language = args.language
    if args.translate:
        src, _, tgt = args.translate.partition(":")
        cfg.translation.enabled = True
        cfg.translation.src_lang, cfg.translation.tgt_lang = src, tgt
        cfg.transcription.language = src
    if args.no_translate:
        cfg.translation.enabled = False
    if args.overlay:
        cfg.overlay.enabled = True
    if args.no_overlay:
        cfg.overlay.enabled = False

    # Инициализация
    print("Загрузка VAD...")
    vad = SileroVAD(
        threshold=cfg.vad.threshold,
        min_speech_s=cfg.vad.min_speech_s,
        silence_s=cfg.vad.silence_s,
        soft_cut_s=cfg.vad.soft_cut_s,
        soft_cut_prob=cfg.vad.soft_cut_prob,
        max_speech_s=cfg.vad.max_speech_s,
        sample_rate=cfg.audio.sample_rate,
        pre_roll_s=cfg.vad.pre_roll_s,
        post_roll_s=cfg.vad.post_roll_s,
    )

    print(f"Загрузка Whisper ({cfg.transcription.model}, {cfg.transcription.language})...")
    transcriber = make_transcriber(cfg.transcription)
    transcriber.load()

    translator = None
    if cfg.translation.enabled:
        print(f"Загрузка переводчика ({cfg.translation.src_lang}→{cfg.translation.tgt_lang})...")
        translator = NLLBTranslator(
            model_name=cfg.translation.model,
            src_lang=cfg.translation.src_lang,
            tgt_lang=cfg.translation.tgt_lang,
            device=cfg.translation.device,
            compute_type=cfg.translation.compute_type,
            num_beams=cfg.translation.num_beams,
            glossary=cfg.translation.glossary,
        )
        translator.load()

    overlay = None
    if cfg.overlay.enabled:
        overlay = SubtitleOverlay(
            lines=cfg.overlay.lines, font_size=cfg.overlay.font_size, font=cfg.overlay.font,
            show_original=cfg.overlay.show_original, fade_s=cfg.overlay.fade_s,
            position=cfg.overlay.position, margin_px=cfg.overlay.margin_px,
            width_ratio=cfg.overlay.width_ratio,
        )
        overlay.start()

    # Без source_monitor: один источник "File"
    diarizer = HybridDiarizer(
        pitch_threshold=cfg.diarization.pitch_threshold,
        energy_weight=cfg.diarization.energy_weight,
        centroid_weight=cfg.diarization.centroid_weight,
        max_speakers=cfg.diarization.max_speakers,
        memory_s=cfg.diarization.memory_s,
    )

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
    print(f"Режим: {'realtime' if args.realtime else 'fast'}")
    print("=" * 50)

    done = threading.Event()
    stats = {"asr_s": 0.0, "mt_s": 0.0, "n": 0}

    def worker():
        while not done.is_set() or not speech_queue.empty():
            try:
                seg = speech_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            t0 = time.perf_counter()
            result = transcriber.transcribe(
                audio=seg.asr_audio(), sample_rate=seg.sample_rate,
                start_time=seg.start_time, end_time=seg.end_time,
            )
            stats["asr_s"] += time.perf_counter() - t0
            if result is None:
                continue

            translation = ""
            if translator is not None:
                t0 = time.perf_counter()
                try:
                    translation = translator.translate(result.text)
                except Exception as e:  # noqa: BLE001
                    print(f"  MT error: {e}")
                stats["mt_s"] += time.perf_counter() - t0
                if translation == result.text:
                    translation = ""
            stats["n"] += 1

            speaker = diarizer.identify(seg.audio, seg.sample_rate, source="File",
                                        timestamp=seg.start_time)
            output.add_segment(SpeakerSegment(
                text=result.text, speaker=speaker,
                start_time=result.start_time, end_time=result.end_time,
                language=result.language, confidence=result.confidence,
                translation=translation,
            ))
            if overlay is not None and overlay.alive:
                overlay.push(translation or result.text, result.text)

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    source.stream()
    last_seg = vad.flush()
    if last_seg:
        speech_queue.put(last_seg)

    done.set()
    worker_thread.join(timeout=600)
    if overlay is not None:
        overlay.stop()

    path = output.finalize()
    print("=" * 50)
    print(f"Сегментов: {output.segment_count}, спикеров: {diarizer.speaker_count}")
    if stats["n"]:
        print(f"Среднее на реплику: ASR {stats['asr_s'] / stats['n']:.2f}s"
              + (f", MT {stats['mt_s'] / stats['n']:.2f}s" if translator else ""))
    print(f"JSON: {path}")


if __name__ == "__main__":
    main()
