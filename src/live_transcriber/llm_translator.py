"""Перевод через LLM по OpenAI-совместимому API (LM Studio локально, OpenRouter и т.п.).

Зачем вместо NLLB: NMT видит одну фразу без контекста и не знает лексику стримов.
LLM получает последние N реплик (оригинал+перевод), глоссарий и описание стрима —
держит род говорящего, имена и сленг.

Только stdlib (urllib): без лишних зависимостей в venv клиента.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict, deque
from typing import Optional

LANG_NAMES = {"ja": "японского", "ru": "русский", "en": "английский", "ko": "корейского", "zh": "китайского"}

SYSTEM_TEMPLATE = """Ты синхронный переводчик {what} с {src} на {tgt}.
{domain}
Переводи РАЗГОВОРНО, коротко, {style}. Сохраняй сленг и эмоции.
Род говорящего (он/она, «сказал/сказала») бери из контекста {ctx} выше и держи его во всех репликах.
Словарь (соблюдай строго; в тексте эти слова уже могут стоять по-русски — оставляй как есть): {glossary}
Имена и термины, которые могут встретиться (распознавание речи их иногда коверкает — восстанавливай по смыслу): {names}
{game}Правила:
- Отвечай ТОЛЬКО переводом последней реплики, одной строкой, без кавычек и пояснений.
- Обрывок фразы переводи как обрывок, не додумывай смысл.
- Числа, цвета и позиции (верх, низ, лево, право, середина, первый, второй, «самый верхний»)
  переводи буквально и целиком, не обобщая и не меняя порядок: в кооперативных играх по ним
  действуют, и «вторая сверху синяя» — совсем не то же, что «синяя снизу».
- Если реплика — междометие или неразборчивый мусор, ответь одним словом или «…».
- Не дублируй оригинал, не пиши на исходном языке. «（笑）» — это смех: передавай как «ха-ха» или опускай.
{voice}{context}{chat}/no_think"""

# Только для разговора (Discord). В войсе японцы командуют английскими словами катаканой —
# アップ、レッドアップ («вверх, красный вверх»), イエロー («жёлтый»), プリーズ. Без этого правила перевод
# их транслитерировал: «Ап, ап, ред ап», «Синий яблочный флис» (лог 09.10, BOMBANANA, ~75 таких реплик
# за 83 минуты) — а в кооперативной игре по этим словам режут провода
VOICE_RULES = """- Английские слова, записанные катаканой (アップ, ダウン, レッド, イエロー, ブルー, グリーン, カット, エンド,
  プリーズ, ストップ, レフト, ライト), переводи по смыслу, как сказал бы русский игрок: アップ = вверх,
  ダウン = вниз, イエロー = жёлтый, カット = режь, エンド = конец, プリーズ = пожалуйста — не транслитом
  («ап», «еллоу», «энд»). Названия из словаря игры, ники и имена оставляй как в словаре.
"""

# Общий контекст разговора (Discord, discord.subtitle_context): перед репликой японца — что перед этим
# сказал по-русски тот, кому переводим. Японец часто отвечает ему, и без вопроса не понять, «二番目» —
# это «вторая» кнопка или «второй» провод. Блок идёт только в текущую реплику, в историю не пишется
CONTEXT_RULE = """- Перед репликой бывает блок <context> — что перед этим сказал по-русски человек, для которого ты
  переводишь (собеседники отвечают ему). Он только для понимания: по нему выбирай смысл, род и падеж
  коротких ответов. Сам блок не переводи и ничего из него не добавляй — переведи только реплику после </context>.
"""

# Правило про озвученный чат — только для стрима. В разговоре в Discord чата нет, а правило
# всё равно срабатывало: 09.10 одна реплика японца из 688 ушла в субтитры с меткой [Чат]
CHAT_RULE = """- На стриме бот озвучивает чат. Начинай перевод с метки [Чат], если реплика НАЧИНАЕТСЯ с ника зрителя
  (ники есть в списке имён выше; типичные: クロッくん96, ルナスーラル, wawawa4, アスカナ) и дальше идёт короткое
  сообщение («добрый вечер», «хочу сыграть», «милая»), либо если реплика — набор ников и приветствий подряд.
  Ответы стримера, чтение писем и комментарии к ним — без метки. Ники не переводи.
"""

# Словарь игры (game_terms.py): отдельной строкой, а не в списке имён — иначе правило про чат
# («реплика начинается с ника из списка») приняло бы героя за ник зрителя
GAME_LINE = """Названия из игры (герои, объекты карты — не ники и не имена людей). Распознавание их искажает,
узнавай по звучанию и пиши по-русски так: {terms}
Слово, похожее на название, но обычное по смыслу, переводи как обычное: «ポケットに入れた» = «положил в карман»,
«セブンイレブン行ってくる» = «схожу в магазин». Название — только когда речь правда о герое или объекте игры.
"""

# Предметы и способности из данных игры (GameTerms.subtitle_terms) — окну стрима только похожие на слова реплики,
# в конец подсказки этого запроса (translate(extra_system=...)). Весь список, 12.7 тыс. знаков в каждом запросе,
# на qwen3.5-9b стоил вчетверо дороже: там повтор подсказки не кэшируется (07.11). Короткий список модель
# применяет охотнее длинного, поэтому сказано, что он подобран по сходству знаков: с прежней строкой «похожие на
# слова этой реплики, узнавай по звучанию» обычное слово становилось названием 17 раз из 45, с этой — 9
# (по трём знакам; по четырём и без хираганы — 3, со всем списком — 5)
GAME_ITEMS = """
Похожие по написанию предметы и способности игры (подобраны по сходству знаков, большая часть может быть ни при чём): {terms}
Название ставь, только если реплика правда о предмете или способности: распознавание их искажает, узнавай по звучанию. Иначе переводи слово как обычное («チャンネルポイント» = «баллы канала»).
"""

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)
# Ошибка 400 — про наши поля «не думай» (Gemini: «Reasoning is mandatory», сервер не знает поле)
REASONING_400_RE = re.compile(r"reason|think|chat_template_kwargs", re.I)
# Модель повторила блок контекста в ответе — в субтитр и тем более в озвучку он попасть не должен
CONTEXT_RE = re.compile(r"<context>.*?</context>\s*|</?context>", re.S)
# Метка озвученного чата живёт только в ответе. В контекст следующих запросов её не пишем:
# модель продолжала узор — на стриме 09.10 после шести меток подряд ставила [Чат] на 94% реплик,
# без них — на 2%, и 39 из 40 реплик самой стримерши за четыре минуты ушли в «чат».
# По той же причине реплику с меткой не кэшируем: тот же текст в другой раз скажет стримерша
CHAT_TAG_RE = re.compile(r"^\s*\[Чат\]\s*")
LAUGH_RE = re.compile(r"(?<![A-Za-z0-9\s])[wｗ]+(?=[、。！？!?\s]|$)")


class LLMTranslator:
    """Потокобезопасный переводчик с контекстом предыдущих реплик."""

    def __init__(self, base_url: str = "http://localhost:1234/v1", model: str = "",
                 api_key: str = "", api_key_env: str = "",
                 src_lang: str = "ja", tgt_lang: str = "ru",
                 glossary: Optional[dict[str, str]] = None, domain: str = "", names: str = "",
                 context_lines: int = 6, temperature: float = 0.2,
                 max_tokens: int = 120, timeout_s: float = 20.0, system_prompt: str = "",
                 game_terms: str = "", chat_tag: bool = True, provider: str = "",
                 shared_context: bool = False):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or (os.environ.get(api_key_env, "") if api_key_env else "")
        if not self.api_key and "openrouter.ai" in base_url:
            self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        self.src_lang, self.tgt_lang = src_lang, tgt_lang
        self.glossary = glossary or {}
        self.domain = domain
        self.names = names
        # Словарь игры (GameTerms.ja_ru()) и правило про озвученный чат: chat_tag=False — разговор,
        # а не стрим (Discord): без метки [Чат] и без слова «стрим» в подсказке
        self.game_terms = game_terms.strip()
        self.chat_tag = chat_tag
        # Перед репликой бывает блок <context> (translate(context=...)) — правило о нём в подсказке.
        # Свою подсказку (system_prompt) вызывающий собирает сам, вместе с правилом
        self.shared_context = shared_context
        # OpenRouter: какого провайдера модели спрашивать первым («google-ai-studio»; можно через
        # запятую). Модель та же, а ответ разный по скорости: 21.10 flash-lite у AI Studio отвечал на
        # ~0.24 с быстрее, чем у Vertex, куда OpenRouter шлёт по умолчанию. Запасные разрешены —
        # провайдер упал или не держит модель, запрос уйдёт другому, перевод не встанет
        self.provider = provider.strip()
        self._provider_off = False
        self.context_lines = max(0, context_lines)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.big_max_tokens = 1500          # бюджет, если сервер не даёт выключить thinking
        self.timeout_s = timeout_s
        self._budget = max_tokens
        self._cut_by_thinking = False
        # Часть моделей (Gemini на OpenRouter) отвечает 400 на поля выключения reasoning — тогда шлём без них
        self._no_reasoning_fields = False
        self._reasoning_minimal = False

        # LM Studio: родной /api/v1/chat умеет reasoning:"off", OpenAI-совместимый /v1 — нет.
        # Включаем для локального сервера, при 404/ошибке откатываемся на /v1/chat/completions.
        m = re.match(r"^(https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(?::\d+)?)/v1/?$", self.base_url)
        self._native_url: Optional[str] = f"{m.group(1)}/api/v1/chat" if m else None

        self._history: deque[tuple[str, str]] = deque(maxlen=self.context_lines)
        self._lock = threading.Lock()
        # Кэш коротких реплик: в войсе «иду», «отходим», «спасибо», «подожди» повторяются десятки раз
        # за сессию, и каждый раз это секунда ожидания и запрос в сеть. Длинные фразы НЕ кэшируем —
        # их перевод зависит от контекста разговора, повтор текста ещё не значит повтор смысла
        self.cache_max_chars = 24
        self.cache_max_items = 200
        self._cache: "OrderedDict[str, str]" = OrderedDict()
        self.cache_hits = 0
        # Свой системный промпт (ru→ja для озвучки в Discord) вместо стримового шаблона
        self._system = system_prompt.strip() or self._build_system()
        self.last_error: str = ""
        self.avg_latency_s: float = 0.0
        self._n = 0

    # ---------------------------------------------------------------- setup
    def _build_system(self) -> str:
        gl = ", ".join(f"{k} = {v}" for k, v in self.glossary.items()) or "нет"
        stream = self.chat_tag
        return SYSTEM_TEMPLATE.format(
            what="живого стрима" if stream else "голосового чата",
            style="как говорят стримеры" if stream else "как говорят в войсе",
            ctx="стрима" if stream else "разговора",
            src=LANG_NAMES.get(self.src_lang, self.src_lang),
            tgt=LANG_NAMES.get(self.tgt_lang, self.tgt_lang),
            domain=(f"Контекст {'стрима' if stream else 'разговора'}: {self.domain}") if self.domain else "",
            glossary=gl,
            names=self.names.strip().rstrip("。") or "нет",
            game=GAME_LINE.format(terms=self.game_terms) if self.game_terms else "",
            chat=CHAT_RULE if stream else "",
            voice="" if stream else VOICE_RULES,
            context=CONTEXT_RULE if self.shared_context else "",
        )

    def load(self) -> None:
        """Проверяет, что сервер отвечает. Не падает: ошибка уйдёт в статус, перевод попробует позже."""
        try:
            req = urllib.request.Request(f"{self.base_url}/models", headers=self._headers())
            with urllib.request.urlopen(req, timeout=5) as r:
                data = json.load(r)
            ids = [m.get("id", "") for m in data.get("data", [])]
            if self.model and ids and self.model not in ids:
                self.last_error = f"модель '{self.model}' не в списке сервера: {ids[:5]}"
            elif not self.model and ids:
                self.model = ids[0]
        except Exception as e:  # noqa: BLE001
            self.last_error = f"LLM-сервер {self.base_url} не отвечает: {e}"

    @property
    def loaded(self) -> bool:
        return True

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    # ------------------------------------------------------------ translate
    def translate(self, text: str, commit: bool = True, context: str = "", extra_system: str = "") -> str:
        """Перевод с контекстом прошлых реплик.

        commit=False — перевести, но в контекст не записывать. Так считается черновик фразы,
        которая ещё может продолжиться (спекулятивный старт в discord_bot): если человек
        договорит, этот кусок в истории только мешал бы. Подтвердилась — remember().
        context — последние реплики другой стороны разговора (discord_bot, общий контекст):
        идут блоком <context> только в этот запрос, в историю пишется сама реплика. Повтор
        короткой реплики из кэша отдаётся как раньше, без запроса.
        extra_system — добавка в конец подсказки только этого запроса (названия предметов, что прозвучали
        в реплике): начало подсказки у всех запросов одинаковое.
        """
        text = text.strip()
        if not text:
            return text
        ckey = self._cache_key(text)
        if ckey:
            with self._lock:
                hit = self._cache.get(ckey)
                if hit is not None:
                    self._cache.move_to_end(ckey)
                    self.cache_hits += 1
                    # В историю всё равно пишем: иначе контекст порвётся на каждом повторе
                    if commit:
                        self._history.append((text, hit))
            if hit is not None:
                return hit
        messages = [{"role": "system", "content": self._system + extra_system}]
        with self._lock:
            hist = list(self._history)
        for src, tgt in hist:
            messages.append({"role": "user", "content": src})
            messages.append({"role": "assistant", "content": tgt})
        # Словарь подставляем в исходник детерминированно: маленькие модели промпт-словарь
        # соблюдают через раз (Куро-сан ↔ «Крокун»). Длинные ключи первыми, чтобы ミッドボス не съел ボス.
        # «w»/«ｗ» в конце фразы — японский смех в письме; иначе LLM тащит букву в перевод
        src_text = LAUGH_RE.sub("（笑）", text)
        for k in sorted(self.glossary, key=len, reverse=True):
            v = self.glossary[k]
            if len(k) >= 2 and v and k in src_text:
                src_text = src_text.replace(k, v)
        if context.strip():
            src_text = f"<context>\n{context.strip()}\n</context>\n{src_text}"
        messages.append({"role": "user", "content": src_text})

        t0 = time.perf_counter()
        out = self._request(messages, self._budget)
        if out is None:
            return ""
        if not out and self._cut_by_thinking:
            # Сервер проигнорировал флаги и модель думала вместо ответа. Даём большой бюджет:
            # ответ придёт после размышлений (медленнее, но работает). Запоминаем на будущее.
            self._budget = self.big_max_tokens
            if "openrouter.ai" in self.base_url:
                self.last_error = ""   # Gemini: reasoning обязателен — просто работаем с большим бюджетом
            else:
                self.last_error = ("модель тратит токены на рассуждения (thinking), сервер флаги игнорирует. "
                                   "Пробую с большим бюджетом (медленно). Выключи «Enable Thinking» в LM Studio: "
                                   "правая панель модели → Inference")
            out = self._request(messages, self._budget)
            if out is None:
                return ""

        out = self._clean(out)
        dt = time.perf_counter() - t0
        self._n += 1
        self.avg_latency_s += (dt - self.avg_latency_s) / self._n
        if out:
            with self._lock:
                if commit:
                    self._history.append((text, CHAT_TAG_RE.sub("", out)))
                if ckey and not CHAT_TAG_RE.match(out):
                    self._cache[ckey] = out
                    while len(self._cache) > self.cache_max_items:
                        self._cache.popitem(last=False)
        return out

    def remember(self, text: str, out: str) -> None:
        """Записать в контекст пару, переведённую заранее с commit=False, когда фраза подтвердилась."""
        text = text.strip()
        if text and out:
            with self._lock:
                self._history.append((text, CHAT_TAG_RE.sub("", out)))

    def _cache_key(self, text: str) -> str:
        """Ключ кэша для короткой реплики или пустая строка, если кэшировать нельзя.
        Нормализуем регистр и пунктуацию: «Отходим!», «отходим…» и «Отходим» — одна реплика."""
        if self.cache_max_chars <= 0 or len(text) > self.cache_max_chars:
            return ""
        key = re.sub(r"[\s]+", " ", re.sub(r"[.,!?…。、！？\-–—\"'«»]", "", text.lower())).strip()
        return key if len(key) >= 2 else ""

    def _request(self, messages: list, max_tokens: int) -> Optional[str]:
        """Один запрос. None = ошибка сети/HTTP (last_error заполнен), "" = пустой ответ."""
        if self._native_url:
            out = self._request_lmstudio(messages, max_tokens)
            if out is not None:
                return out
            # родной API не сработал — дальше по OpenAI-пути
        return self._request_openai(messages, max_tokens)

    def _request_lmstudio(self, messages: list, max_tokens: int) -> Optional[str]:
        """LM Studio /api/v1/chat с reasoning:"off". None = не вышло (и native отключаем, если это 404)."""
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        body = {
            "model": self.model,
            "system_prompt": system,
            "input": [m for m in messages if m["role"] != "system"],
            "reasoning": "off",
            "temperature": self.temperature,
            "max_output_tokens": max_tokens,
            "store": False,
            "stream": False,
        }
        try:
            req = urllib.request.Request(self._native_url, data=json.dumps(body).encode(), headers=self._headers())
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                data = json.load(r)
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode("utf-8", "ignore")[:300]
            except Exception:  # noqa: BLE001
                detail = ""
            if e.code == 404:
                self._native_url = None      # старый LM Studio без v1 API
                return None
            if "reasoning" in detail.lower():
                # модель не поддерживает выключение reasoning — шлём без поля
                body.pop("reasoning", None)
                try:
                    req = urllib.request.Request(self._native_url, data=json.dumps(body).encode(),
                                                 headers=self._headers())
                    with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                        data = json.load(r)
                except Exception as e2:  # noqa: BLE001
                    self.last_error = f"LM Studio API: {e2}"
                    return None
            else:
                self.last_error = f"LM Studio API HTTP {e.code}: {detail}"
                return None
        except Exception as e:  # noqa: BLE001
            self.last_error = f"LM Studio API: {e}"
            return None

        texts = []
        for item in data.get("output", []):
            if item.get("type") != "message":
                continue
            c = item.get("content", "")
            if isinstance(c, list):
                c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
            if c:
                texts.append(c)
        return "\n".join(texts)

    def _request_openai(self, messages: list, max_tokens: int) -> Optional[str]:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if not self._no_reasoning_fields:
            # Выключить «размышления»: chat_template_kwargs — llama.cpp/LM Studio,
            # reasoning — OpenRouter, reasoning_effort — часть OpenAI-совместимых серверов.
            body["chat_template_kwargs"] = {"enable_thinking": False}
            body["reasoning"] = {"enabled": False}
            body["reasoning_effort"] = "none"
        elif self._reasoning_minimal:
            # Gemini 3.x на OpenRouter: выключить нельзя («mandatory»), но можно попросить минимум
            body["reasoning"] = {"effort": "minimal"}
        if self.provider and not self._provider_off and "openrouter.ai" in self.base_url:
            body["provider"] = {"order": [x.strip() for x in self.provider.split(",") if x.strip()],
                                "allow_fallbacks": True}
        self._cut_by_thinking = False
        try:
            req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                         data=json.dumps(body).encode(), headers=self._headers())
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                data = json.load(r)
            choice = data["choices"][0]
            msg = choice["message"]
            out = msg.get("content") or ""
            # Размышления съели бюджет (Gemini: reasoning обязателен, ~100 токенов) — ответ пустой или обрезан
            # на полуслове. Сигналим наверх: повтор с большим бюджетом.
            if choice.get("finish_reason") == "length":
                self._cut_by_thinking = True
                return ""
            return out
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode("utf-8", "ignore")[:200]
            except Exception:  # noqa: BLE001
                detail = ""
            if e.code == 404 and "provider" in body and "no endpoints" in detail.lower():
                # Ни один провайдер не прошёл фильтр маршрута — дальше без предпочтения, перевод важнее.
                # Только этот случай: в ответе 400 про обязательные рассуждения тоже есть слова
                # «endpoint» и «provider_name», и широкая проверка снимала бы провайдера зря
                self._provider_off = True
                self.last_error = f"провайдер «{self.provider}» не принят ({detail[:80]}), перевожу без него"
                return self._request_openai(messages, max_tokens)
            # Режим меняем, только если 400 про рассуждения (или текста ошибки нет). Раньше так понимался
            # любой 400: один посторонний («Provider returned error») — и до перезапуска модель, которая
            # умеет не думать (qwen3.5-9b), думала перед каждым ответом
            about_reasoning = not detail or bool(REASONING_400_RE.search(detail))
            if e.code == 400 and not self._no_reasoning_fields and about_reasoning:
                # Модель не принимает поля reasoning — повторяем без них и запоминаем
                self._no_reasoning_fields = True
                self._reasoning_minimal = True
                return self._request_openai(messages, max_tokens)
            if e.code == 400 and self._reasoning_minimal and about_reasoning:
                self._reasoning_minimal = False
                return self._request_openai(messages, max_tokens)
            self.last_error = f"HTTP {e.code}: {detail}"
            return None
        except Exception as e:  # noqa: BLE001
            self.last_error = str(e)
            return None

    # True = склеивать строки ответа (Gemini переносит длинную фразу; для озвучки нужна вся).
    # False = первая непустая строка (маленькие локальные модели со второй строки пишут пояснения)
    join_lines: bool = False

    def _clean(self, s: str) -> str:
        s = CONTEXT_RE.sub("", THINK_RE.sub("", s)).strip()
        lines = [ln.strip().strip('"«»“”').strip() for ln in s.splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            return ""
        if self.join_lines:
            # Пояснения в скобках отдельной строкой — выкидываем
            keep = [ln for ln in lines if not (ln.startswith("(") or ln.startswith("（") or ln.lower().startswith("note"))]
            return " ".join(keep or lines[:1])
        return lines[0]

    def reset_context(self) -> None:
        with self._lock:
            self._history.clear()
