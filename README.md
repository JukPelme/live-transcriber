# Live Transcriber

Консольное приложение для **realtime** транскрибации системного звука с диаризацией спикеров.

Захватывает системный звук через WASAPI Loopback (без VB-Cable и прочих виртуальных кабелей),
транскрибирует через Whisper, определяет спикеров через pyannote embeddings.
Результат — JSON с таймстемпами и speaker ID.

## Как работает захват звука

На Windows используется **WASAPI Loopback** — встроенный механизм Windows для перехвата
системного аудио. Никаких дополнительных драйверов или виртуальных кабелей не нужно.
Приложение просто слушает то, что играет через ваши колонки/наушники.

## Системные требования

- **OS**: Windows 11 (Linux/macOS — через sounddevice fallback)
- **GPU**: NVIDIA с 6+ GB VRAM (рекомендуется 16 GB)
- **RAM**: 16+ GB (рекомендуется 32 GB)
- **CPU**: AMD Ryzen 5 3600 или аналог
- **Python**: 3.10–3.12

## Установка

### 1. Установить CUDA Toolkit

Скачать CUDA 12.x: https://developer.nvidia.com/cuda-downloads

Проверить:
```bash
nvidia-smi
nvcc --version
```

### 2. Установить Python-зависимости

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
# RTX 50xx (Blackwell) — нужен cu128, cu121 ядра не соберёт
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# Установить проект
pip install -e .
```

### 3. HuggingFace Token (для pyannote)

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

### Приложение (окно, без консоли)

Двойной клик по `LiveTranscriber.bat` — откроется окно: Старт/Стоп, устройство, модели,
перевод, оверлей, живой лог реплик. Настройки запоминаются в `app_settings.json` и перекрывают
выбранный yaml. Если окно не открылось — `LiveTranscriber-debug.bat` покажет ошибку в консоли,
ещё ошибки старта пишутся в `app_error.log`.

Или из активированного venv: `live-transcriber-app`.

### Показать доступные аудиоустройства

```bash
live-transcriber --list-devices
```

### Запуск

```bash
# Дефолтное устройство (наушники/колонки)
live-transcriber

# Указать устройство
live-transcriber --device "Speakers"

# Указать модель и язык
live-transcriber --model large-v3 --language ru

# Свой конфиг
live-transcriber -c my_config.yaml
```

При первом запуске модели загрузятся автоматически (~3 GB для large-v3).

### Live-перевод стрима (японский → русский субтитрами)

Пайплайн: WASAPI loopback → VAD → Whisper turbo (ja) → NLLB-200 (ja→ru напрямую) → оверлей поверх браузера.

```bash
# Пресет для японских Twitch-стримов: turbo-модель, перевод, оверлей, глоссарий ников
live-transcriber -c config-stream.yaml

# То же вручную поверх обычного конфига
live-transcriber --language ja --translate ja:ru --overlay --model large-v3-turbo

# Оверлей мешает — только консоль
live-transcriber -c config-stream.yaml --no-overlay
```

Первый запуск скачает NLLB-200-distilled-600M (~2.4 ГБ) в кэш HuggingFace. VRAM: turbo ~6 ГБ + NLLB ~1.5 ГБ.

Оверлей — окно tkinter поверх всех окон, прозрачный фон (Windows), последние 3 реплики: перевод крупно,
оригинал мелко над ним. Строки гаснут через `overlay.fade_s`. Окно без рамки: закрывается вместе с программой (Q).

Настраивается мышью прямо на стриме (курсор над текстом субтитра, прозрачные места клики пропускают):

| Действие | Что делает |
|---|---|
| ЛКМ + тянуть | переместить |
| колесо | размер шрифта |
| Ctrl + колесо | ширина окна |
| двойной клик | оригинал вкл/выкл |
| ПКМ | меню: шрифт, ширина, число строк (1–6), оригинал, сброс, спрятать |
| O в консоли | показать/скрыть оверлей |

Положение, размер, шрифт, число строк запоминаются в `overlay_state.json` (в папке запуска) и переживают перезапуск.
Значения из `config.yaml` — стартовые, файл состояния их перекрывает. Удалить файл = вернуть дефолты.

Лаг перевода = длина фразы (VAD режет по паузам) + ASR + MT. На RTX 5080 ожидаемо 1.5–4 с.
Крутилки, если лаг велик: `vad.soft_cut_s` (3 → 2), `vad.silence_s` (0.5 → 0.4), `translation.num_beams` (2 → 1).
Если качество перевода хромает: `num_beams: 4`, или модель `facebook/nllb-200-distilled-1.3B` (~5 ГБ VRAM).

Глоссарий (`translation.glossary`) подменяет ники и термины в японском тексте ДО перевода — NLLB
копирует кириллицу как есть. Пример в `config-stream.yaml`.

#### Перевод через LLM (рекомендуется)

NLLB переводит каждую фразу в вакууме и не знает сленг стримов (配信 → «распространение»). LLM видит
последние реплики, глоссарий и описание стрима: держит род, имена, обрывки фраз. `translation.backend: llm`.

Локально через LM Studio:
1. Загрузить модель (на 16 ГБ рядом с Whisper: Qwen3.5-9B Q4 ≈ 6.6 ГБ; Gemma 4 12B тоже влезает).
2. Developer → Start Server (порт 1234 по умолчанию). Если у модели есть reasoning — выключить в настройках
   модели, иначе она думает вместо ответа (программа это заметит и напишет в лог).
3. `llm_model` пустой = первая модель с сервера. Или точный id из LM Studio.

Через интернет (OpenRouter, ~$0.01 за час речи на 9B): `llm_base_url: https://openrouter.ai/api/v1`,
`llm_model: qwen/qwen3.5-9b`, `llm_api_key_env: OPENROUTER_API_KEY`.

`domain` — одна фраза про стрим (кто говорит и какого пола, игра). Это дешёвый и сильный рычаг качества.
`initial_prompt` в `transcription` — имена и слова через запятую для Whisper: 吾輩, ホロライブ, クロヱ без него коверкаются.

Отладка на записи стрима без эфира:

```bash
python test_from_file.py stream.mp3 -c config-stream.yaml --no-overlay
```

В конце печатает среднее время ASR и MT на реплику — по нему видно, что тормозит.

#### Итоги сессии: куда делась речь

На остановке в лог и в JSON сессии (поле `stats`) пишется, через сколько после конца фразы появился
субтитр (по этапам: пауза · очередь · whisper · перевод) и сколько секунд речи выкинуто по дороге и почему:

```
Речь стрима: 412 реплик. Субтитр после конца фразы: медиана 1.6 с
  медианы: пауза 0.5 · очередь 0.0 · whisper 0.3 · перевод 0.6
Речь: до субтитров дошло 1630 с из 2100 (78%). Выкинуто по дороге:
  чужой голос 310 с (95) · низкая уверенность 84 с (40) · озвучка чата 52 с (18) · ...
```

Причины: озвучка чата, чужой голос (целиком и по краям — фильтр голоса стримера), whisper (ничего не
расслышал, низкая уверенность, петля повторов, галлюцинация, повтор прошлой фразы, эхо подсказки),
переполненная очередь, обрывки короче `vad.min_speech_s`. Раньше всё это пропадало молча: стрим 09.10
показал около 45% сказанного (115 русских символов в минуту против 262 в полном переводе по всему аудио),
и было не понять, где остальное. Пауза считается отдельно — это не потеря.

#### Промежуточные субтитры длинных фраз

09.10 треть речи стримерши шла кусками от 4.5 до 10 с, и субтитр появлялся только после конца куска.
Теперь каждые `overlay.interim_s` секунд (в пресете 2.5) на оверлее тусклым, с «…», появляется перевод
уже сказанного, а в конце фразы на его месте встаёт итоговый. Только на оверлее: в окне и в файле сессии —
итоговые. Кусок проходит те же фильтры чата и голоса, что и итог, и не задерживает настоящие фразы:
если распознавание занято, кусок пропускается. 0 — выключить. В Discord то же самое — `discord.peer_interim_s`.

### Тестирование из файла (без микрофона)

```bash
# Быстрый прогон
python test_from_file.py recording.wav

# Эмуляция realtime
python test_from_file.py meeting.mp3 --realtime
```

### Конфигурация

Все параметры в `config.yaml`. Ключевые:

| Параметр | Описание | По умолчанию |
|----------|----------|--------------|
| `audio.device` | Устройство вывода (подстрока) | null (дефолтное) |
| `transcription.model` | Модель Whisper | large-v3 |
| `transcription.language` | Язык (ru/ja/en/auto) | ru |
| `translation.enabled` | Перевод через NLLB-200 | false |
| `translation.src_lang` / `tgt_lang` | Пара языков (ja/ru/en/ko/zh или код FLORES) | ja / ru |
| `overlay.enabled` | Субтитры поверх всех окон | false |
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
WASAPI Loopback (системный звук)
    │ audio frames (30ms)
    ▼
VAD (Silero)
    │ speech segments
    ▼
Whisper (faster-whisper, GPU)
    │ transcribed text
    ▼
NLLB-200 (опционально, translation.enabled)
    │ text + translation
    ▼
Diarizer (source monitor + pitch/energy)
    │ speaker-labeled segments
    ▼
Output (JSON file + console) ──▶ Overlay (tkinter, опционально)
```

Четыре потока: capture (callback), VAD, worker (Whisper + NLLB + diarization), overlay (tkinter mainloop).
Связь через thread-safe очереди.

Ядро отделено от CLI — к нему можно подключить GUI без переписывания.

## Портирование на другой ПК

1. Скопировать папку проекта
2. Установить Python 3.10–3.12 + CUDA
3. `pip install -e .`
4. Задать `HF_TOKEN`
5. Готово — VB-Cable и прочие драйверы НЕ нужны

## Решение проблем

**Нет звука / тишина**: Убедитесь что звук совещания играет через то устройство,
которое используется для захвата. Проверьте `--list-devices`.

**CUDA out of memory**: Уменьшите модель (`--model medium` или `--model small`)

**Много ложных спикеров**: Увеличьте `diarization.similarity_threshold` (0.7–0.8)

**Слишком длинные/короткие фразы**: Настройте `vad.silence_s` (больше = длиннее фразы)

**Linux/macOS**: WASAPI недоступен, используется sounddevice. Нужен PulseAudio/PipeWire monitor.
