"""Тест кэша коротких реплик в LLMTranslator: в сеть не ходим, подменяем _request.

Зачем кэш: в войсе «иду», «отходим», «спасибо» повторяются десятки раз за сессию, и каждый раз
это ~1 с ожидания и платный запрос. Длинные фразы кэшировать нельзя — их перевод зависит от контекста.

Запуск: python test_translate_cache.py   (нужен только stdlib)
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

path = Path(__file__).parent / "src" / "live_transcriber" / "llm_translator.py"
spec = importlib.util.spec_from_file_location("lt_llm", path)
LT = importlib.util.module_from_spec(spec)
sys.modules["lt_llm"] = LT
spec.loader.exec_module(LT)


def make(**kw):
    """Переводчик с подменённым транспортом: считаем запросы, отвечаем «ja:<текст>»."""
    t = LT.LLMTranslator(base_url="http://localhost:1234/v1", model="stub", **kw)
    t.requests = []

    def fake_request(messages, max_tokens):
        t.requests.append(messages[-1]["content"])
        return "ja:" + messages[-1]["content"]

    t._request = fake_request
    return t


def main() -> int:
    bad = 0

    # 1. Повтор короткой реплики берётся из кэша, запрос не уходит
    t = make()
    a = t.translate("Отходим")
    b = t.translate("отходим!")          # другой регистр и пунктуация — та же реплика
    c = t.translate("Отходим…")
    ok = a == b == c == "ja:Отходим" and len(t.requests) == 1 and t.cache_hits == 2
    print(f"{'OK  ' if ok else 'FAIL'} короткая реплика: запросов {len(t.requests)} (ждём 1), "
          f"попаданий в кэш {t.cache_hits} (ждём 2)")
    bad += not ok

    # 2. Контекст не рвётся: повтор тоже попадает в историю
    ok = len(t._history) == 3 and t._history[-1] == ("Отходим…", "ja:Отходим")
    print(f"{'OK  ' if ok else 'FAIL'} история: {len(t._history)} реплик (ждём 3), последняя из кэша")
    bad += not ok

    # 3. Длинная фраза НЕ кэшируется — её смысл зависит от контекста
    t = make()
    long_text = "Жди, я куплю вард и поставлю его на руну у реки"
    t.translate(long_text)
    t.translate(long_text)
    ok = len(t.requests) == 2 and t.cache_hits == 0
    print(f"{'OK  ' if ok else 'FAIL'} длинная фраза ({len(long_text)} симв.): запросов "
          f"{len(t.requests)} (ждём 2, без кэша)")
    bad += not ok

    # 4. Кэш выключается
    t = make()
    t.cache_max_chars = 0
    t.translate("Иду")
    t.translate("Иду")
    ok = len(t.requests) == 2 and t.cache_hits == 0
    print(f"{'OK  ' if ok else 'FAIL'} cache_max_chars=0: запросов {len(t.requests)} (ждём 2)")
    bad += not ok

    # 5. Пустой ответ модели в кэш не попадает (иначе немой перевод залипнет навсегда)
    t = make()
    t._request = lambda messages, mt: ""
    t.translate("Ага")
    t._request = lambda messages, mt: "ja:Ага"
    out = t.translate("Ага")
    ok = out == "ja:Ага" and t.cache_hits == 0
    print(f"{'OK  ' if ok else 'FAIL'} пустой ответ не кэшируется: получили '{out}'")
    bad += not ok

    # 6. Вытеснение старых записей
    t = make()
    t.cache_max_items = 5
    for i in range(8):
        t.translate(f"фраза {i}")
    ok = len(t._cache) == 5
    print(f"{'OK  ' if ok else 'FAIL'} вытеснение: в кэше {len(t._cache)} записей (ждём 5)")
    bad += not ok

    # 7. Глоссарий применяется ДО кэша, не ломая ключ
    t = make(glossary={"вард": "ワード"})
    t.translate("вард тут")
    ok = t.requests[-1] == "ワード тут"
    print(f"{'OK  ' if ok else 'FAIL'} глоссарий в запросе: '{t.requests[-1]}'")
    bad += not ok

    # 8. Метка [Чат] не прилипает. Стрим 09.10: с метками в контексте модель продолжала узор —
    # 39 из 40 реплик стримерши за четыре минуты ушли в «чат». Ответ метку сохраняет,
    # контекст следующих запросов — нет, и в кэш такая реплика не попадает
    t = make()
    seen = []

    def chat_request(messages, max_tokens):
        seen.append([m["content"] for m in messages if m["role"] == "assistant"])
        return "[Чат] милашка" if messages[-1]["content"] == "かわいい" else "ja:" + messages[-1]["content"]

    t._request = chat_request
    first = t.translate("かわいい")
    t.translate("つぎ")
    again = t.translate("かわいい")
    ok = (first == "[Чат] милашка" and seen[1] == ["милашка"] and len(seen) == 3
          and again == "[Чат] милашка" and "[Чат]" not in " ".join(seen[2]))
    print(f"{'OK  ' if ok else 'FAIL'} [Чат]: в ответе есть, в контексте нет {seen[1]}, "
          f"повтор спрошен заново ({len(seen)} запроса, ждём 3)")
    bad += not ok

    # 9. Черновик (commit=False) в контекст не пишется — ни из сети, ни из кэша; remember() дописывает.
    # Спекулятивный старт переводит фразу до того, как ясно, договорил ли человек: кусок «иду на»
    # перед полной «иду на точку» сбивал бы контекст следующих переводов
    t = make()
    t.translate("иду на", commit=False)
    ok_net = len(t._history) == 0 and len(t.requests) == 1
    t.translate("иду на", commit=False)           # повтор короткой — из кэша, тоже без записи
    ok_cache = len(t._history) == 0 and t.cache_hits == 1
    t.remember("иду на точку ", "ja:иду на точку")
    t.translate("прикрой")
    ok_ctx = t._history[0] == ("иду на точку", "ja:иду на точку") and len(t._history) == 2
    ok = ok_net and ok_cache and ok_ctx
    print(f"{'OK  ' if ok else 'FAIL'} черновик: вне контекста (сеть {ok_net}, кэш {ok_cache}), "
          f"после remember() в контексте {len(t._history)} пары (ждём 2)")
    bad += not ok

    bad += check_provider()

    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


def check_provider() -> int:
    """Провайдер на OpenRouter: уходит в запрос с запасными, не трогает локальный сервер,
    снимается только когда маршрут пуст («No endpoints found»), а не на любой 400.

    Ловушка: ответ 400 про обязательные рассуждения Gemini — «Reasoning is mandatory for this
    endpoint», а в metadata лежит provider_name. Проверка по словам снимала бы провайдера зря."""
    import io
    import json
    import urllib.error
    import urllib.request

    bad = 0
    sent = []
    script = []

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=0):
        body = json.loads(req.data.decode())
        sent.append(body)
        code, payload = script.pop(0) if script else (200, None)
        if code != 200:
            raise urllib.error.HTTPError(req.full_url, code, "err", {}, io.BytesIO(json.dumps(payload).encode()))
        return Resp(json.dumps({"choices": [{"message": {"content": "ja:ok"}, "finish_reason": "stop"}]}).encode())

    real = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        t = LT.LLMTranslator(base_url="https://openrouter.ai/api/v1", model="m", api_key="k",
                             provider="google-ai-studio")
        out = t.translate("привет")
        p = sent[-1].get("provider")
        ok = out == "ja:ok" and p == {"order": ["google-ai-studio"], "allow_fallbacks": True}
        print(f"{'OK  ' if ok else 'FAIL'} OpenRouter: провайдер в запросе {p}")
        bad += not ok

        sent.clear()
        t = LT.LLMTranslator(base_url="http://localhost:1234/v1", model="m", provider="google-ai-studio")
        t._native_url = None
        t.translate("привет")
        ok = sent and "provider" not in sent[-1]
        print(f"{'OK  ' if ok else 'FAIL'} локальный сервер: поля провайдера нет")
        bad += not ok

        # 400 про рассуждения: провайдер остаётся, отваливаются поля reasoning (как и раньше)
        sent.clear()
        script[:] = [(400, {"error": {"message": "Reasoning is mandatory for this endpoint and cannot be disabled.",
                                      "code": 400, "metadata": {"provider_name": None}}})]
        t = LT.LLMTranslator(base_url="https://openrouter.ai/api/v1", model="m", api_key="k",
                             provider="google-ai-studio")
        out = t.translate("привет")
        ok = (out == "ja:ok" and len(sent) == 2 and sent[1].get("provider") is not None
              and sent[1].get("reasoning") == {"effort": "minimal"} and not t._provider_off)
        print(f"{'OK  ' if ok else 'FAIL'} 400 «Reasoning is mandatory for this endpoint»: провайдер сохранён, "
              f"повтор с effort minimal")
        bad += not ok

        # Маршрут пуст: снимаем предпочтение и переводим без него
        sent.clear()
        script[:] = [(404, {"error": {"message": "No endpoints found for m.", "code": 404}})]
        t = LT.LLMTranslator(base_url="https://openrouter.ai/api/v1", model="m", api_key="k", provider="nope")
        out = t.translate("привет")
        ok = out == "ja:ok" and len(sent) == 2 and "provider" not in sent[1] and "nope" in t.last_error
        print(f"{'OK  ' if ok else 'FAIL'} 404 «No endpoints found»: перевод без провайдера, причина в last_error")
        bad += not ok
    finally:
        urllib.request.urlopen = real
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
