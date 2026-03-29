# Live Transcriber

Консольное приложение для **realtime** транскрибации системного звука с диаризацией спикеров.

Захватывает аудио через VB-Cable (или любой loopback), транскрибирует через Whisper,
определяет спикеров через pyannote embeddings. Результат — JSON с таймстемпами и speaker ID.

## Системные требования

- **OS**: Windows 11 (также Linux)
- **GPU**: NVIDIA с 6+ GB VRAM (рекомендуется 16 GB)
- **RAM**: 16+ GB (рекомендуется 32 GB)
- **CPU**: AMD Ryzen 5 3600 или аналог
- **Python**: 3.10–3.12

## Установка

### 1. Установить VB-Cable (Windows)

Скачать и установить: https://vb-audio.com/Cable/

После установки в системе появится виртуальное аудиоустройство **CABLE Output**.

Настройка: **Параметры звука Windows → Звук → Выходное устройство**:
- Поставить **CABLE Input** как устройство вывода, ИЛИ
- В конкретном приложении (Zoom, Teams) выбрать **CABLE Input** как динамик

### 2. Установить CUDA Toolkit

Скачать CUDA 12.x: https://developer.nvidia.com/cuda-downloads

Проверить:
```bash
nvidia-smi
nvcc --version
```

### 3. Установить Python-зависимости

```bash
# Клонировать проект
git clone <repo-url>
cd live-transcriber

# Создать виртуальное окружение
python -m venv .venv

# Активировать (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Активировать (Windows CMD)
.\.venv\Scripts\activate.bat

# Активировать (Linux/macOS)
source .venv/bin/activate

# Установить PyTorch с CUDA
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Установить проект
pip install -e .
```

### 4. HuggingFace Token (для pyannote)

Модели pyannote — gated. Нужен токен:

1. Зарегистрируйтесь на https://huggingface.co/
2. Примите условия моделей:
   - https://huggingface.co/pyannote/embedding
3. Создайте токен: https://huggingface.co/settings/tokens
4. Задайте переменную окружения:

```bash
# Windows PowerShell
$env:HF_TOKEN = "hf_xxxxxxxxxxxxxxxx"

# Linux/macOS
export HF_TOKEN="hf_xxxxxxxxxxxxxxxx"
```

## Использование

### Показать доступные аудиоустройства

```bash
live-transcriber --list-devices
```

### Запуск с дефолтным конфигом

```bash
live-transcriber
```

При первом запуске модели загрузятся автоматически (~3 GB для large-v3).

### Запуск с параметрами

```bash
# Указать устройство и модель
live-transcriber --device "CABLE Output" --model large-v3 --language ru

# Указать свой конфиг
live-transcriber -c my_config.yaml
```

### Конфигурация

Все параметры в `config.yaml`. Ключевые:

| Параметр | Описание | По умолчанию |
|----------|----------|--------------|
| `audio.device` | Имя устройства (подстрока) | null (выбор вручную) |
| `transcription.model` | Модель Whisper | large-v3 |
| `transcription.language` | Язык (ru/en/auto) | ru |
| `transcription.compute_type` | Точность (float16/int8) | float16 |
| `vad.threshold` | Порог VAD (0.0–1.0) | 0.5 |
| `vad.silence_s` | Пауза для завершения фразы | 0.6 |
| `diarization.similarity_threshold` | Порог для нового спикера | 0.65 |
| `output.dir` | Папка для JSON | ./sessions |

## Формат вывода (JSON)

```json
{
  "session_start": "2026-03-29T14:30:00",
  "segments_count": 42,
  "segments": [
    {
      "speaker": "SPEAKER_01",
      "text": "Добрый день, начнём совещание",
      "start": 0.5,
      "end": 2.3,
      "language": "ru",
      "confidence": -0.25
    },
    {
      "speaker": "SPEAKER_02",
      "text": "Да, у меня есть обновления по проекту",
      "start": 3.1,
      "end": 5.8,
      "language": "ru",
      "confidence": -0.18
    }
  ]
}
```

## Архитектура

```
Capture (sounddevice)
    │ audio frames (30ms)
    ▼
VAD (Silero)
    │ speech segments
    ▼
Whisper (faster-whisper, GPU)
    │ transcribed text
    ▼
Diarizer (pyannote embeddings + online clustering)
    │ speaker-labeled segments
    ▼
Output (JSON file + console)
```

Три потока: capture (callback), VAD, worker (Whisper + diarization).
Связь через thread-safe очереди.

## Портирование на другой ПК

1. Скопировать папку проекта
2. Установить Python 3.10–3.12 + CUDA
3. `pip install -e .`
4. Задать `HF_TOKEN`
5. Установить VB-Cable (Windows)
6. Готово

## Решение проблем

**Нет звука / тишина**: Проверьте что в приложении (Zoom/Teams) выход звука = CABLE Input

**CUDA out of memory**: Уменьшите модель (`--model medium` или `--model small`)

**Много ложных спикеров**: Увеличьте `diarization.similarity_threshold` (0.7–0.8)

**Слишком длинные/короткие фразы**: Настройте `vad.silence_s` (больше = длиннее фразы)
