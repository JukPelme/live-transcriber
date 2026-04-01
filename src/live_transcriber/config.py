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
    threshold: float = 0.5
    min_speech_s: float = 0.3
    silence_s: float = 0.6
    max_speech_s: float = 3.0


@dataclass
class TranscriptionConfig:
    model: str = "large-v3"
    device: str = "auto"
    compute_type: str = "float16"
    language: str = "ru"
    beam_size: int = 5


@dataclass
class DiarizationConfig:
    embedding_model: str = "pyannote/embedding"
    hf_token: Optional[str] = None
    similarity_threshold: float = 0.65
    max_speakers: int = 0


@dataclass
class OutputConfig:
    dir: str = "./sessions"
    filename_template: str = "session_%Y%m%d_%H%M%S.json"
    console: bool = True
    rich_console: bool = True


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _merge(dc_class, data: dict):
    """Создаёт dataclass из словаря, игнорируя лишние ключи."""
    if not data:
        return dc_class()
    valid = {f.name for f in dc_class.__dataclass_fields__.values()}
    return dc_class(**{k: v for k, v in data.items() if k in valid})


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Загружает конфиг из YAML-файла, дополняя дефолтами."""
    p = Path(path)
    if not p.exists():
        return AppConfig()

    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = AppConfig(
        audio=_merge(AudioConfig, raw.get("audio")),
        vad=_merge(VADConfig, raw.get("vad")),
        transcription=_merge(TranscriptionConfig, raw.get("transcription")),
        diarization=_merge(DiarizationConfig, raw.get("diarization")),
        output=_merge(OutputConfig, raw.get("output")),
    )

    # HF_TOKEN из окружения (приоритет над конфигом)
    env_token = os.environ.get("HF_TOKEN")
    if env_token:
        cfg.diarization.hf_token = env_token

    # auto device -> cuda/cpu
    if cfg.transcription.device == "auto":
        try:
            import torch
            cfg.transcription.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            cfg.transcription.device = "cpu"

    return cfg
