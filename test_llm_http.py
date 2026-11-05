"""Тест ответов сервера перевода: посторонняя ошибка 400 не меняет режим рассуждений до конца сессии.

Зачем. Ревью 28.10: любой HTTP 400 переводчик принимал за «модель не умеет выключать рассуждения» и
до перезапуска слал запросы без полей «не думай». У Gemini так и есть (400 «Reasoning is mandatory»),
а вот qwen3.5-9b на OpenRouter (у Димы на стриме) выключать их умеет. Один посторонний 400 («Provider
returned error») — и остаток сессии модель думает перед каждым ответом, перевод медленнее.

Запуск: python test_llm_http.py   (сеть не нужна: urlopen подменён)
"""

from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import live_transcriber.llm_translator as lt  # noqa: E402

OR = "https://openrouter.ai/api/v1"


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


class Server:
    """Сервер по сценарию: ответы по очереди — ("ok", перевод) или (код, текст ошибки)."""

    def __init__(self, *answers):
        self.answers, self.bodies = list(answers), []

    def urlopen(self, req, timeout=None):
        self.bodies.append(json.loads(req.data))
        kind, text = self.answers.pop(0)
        if kind != "ok":
            raise urllib.error.HTTPError(req.full_url, kind, "error", {},
                                         io.BytesIO(json.dumps({"error": {"message": text, "code": kind}}).encode()))
        reply = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
        return _Resp(json.dumps(reply).encode())


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def run(server: Server, phrases: list[str], model: str = "qwen/qwen3.5-9b") -> list[str]:
    real = lt.urllib.request.urlopen
    lt.urllib.request.urlopen = server.urlopen
    try:
        tr = lt.LLMTranslator(base_url=OR, model=model, api_key="test", src_lang="ja", tgt_lang="ru")
        tr.cache_max_chars = 0
        return [tr.translate(p) for p in phrases]
    finally:
        lt.urllib.request.urlopen = real


def thinking_off(body: dict) -> bool:
    return body.get("reasoning") == {"enabled": False}


def check_unrelated_400() -> int:
    """«Provider returned error» на одной фразе — следующие запросы по-прежнему просят не думать."""
    s = Server((400, "Provider returned error"), ("ok", "Отходим."), ("ok", "лишний ответ"))
    out = run(s, ["ミッド行こう", "下がって"])
    return ok(out == ["", "Отходим."] and len(s.bodies) == 2 and all(thinking_off(b) for b in s.bodies),
              f"посторонний 400: фраза без перевода, дальше модель не думает "
              f"(поля в запросах: {[b.get('reasoning') for b in s.bodies]})")


def check_reasoning_mandatory() -> int:
    """Gemini: 400 «Reasoning is mandatory» — повтор с минимальными рассуждениями, и так дальше."""
    s = Server((400, "Reasoning is mandatory for this endpoint and cannot be disabled."),
               ("ok", "Идём на мид."), ("ok", "Отходим."))
    out = run(s, ["ミッド行こう", "下がって"], model="google/gemini-3.5-flash-lite")
    later = [b.get("reasoning") for b in s.bodies[1:]]
    return ok(out == ["Идём на мид.", "Отходим."] and later == [{"effort": "minimal"}] * 2,
              f"400 про обязательные рассуждения: повтор с минимумом, перевод есть ({later})")


def check_minimal_rejected() -> int:
    """Модель не принимает и минимум — третий заход вовсе без полей рассуждений."""
    s = Server((400, "Reasoning is mandatory for this endpoint and cannot be disabled."),
               (400, "reasoning.effort 'minimal' is not supported by this model"), ("ok", "Идём на мид."))
    out = run(s, ["ミッド行こう"], model="google/gemini-3.5-flash-lite")
    return ok(out == ["Идём на мид."] and "reasoning" not in s.bodies[-1],
              "минимум тоже отвергнут: третий запрос без полей рассуждений, перевод есть")


def check_extra_system() -> int:
    """extra_system — добавка к подсказке только этого запроса (названия предметов из реплики, discord_bot):
    в конец, чтобы начало подсказки совпадало у всех запросов, и следующий запрос её не видит."""
    s = Server(("ok", "テスラバレット持ってる"), ("ok", "準備できた？"))
    real = lt.urllib.request.urlopen
    lt.urllib.request.urlopen = s.urlopen
    try:
        tr = lt.LLMTranslator(base_url=OR, model="m", api_key="test", src_lang="ru", tgt_lang="ja",
                              system_prompt="БАЗА")
        tr.cache_max_chars = 0
        tr.translate("У меня тесла-пули", extra_system="\nПРЕДМЕТЫ")
        tr.translate("Ты готов?")
    finally:
        lt.urllib.request.urlopen = real
    sys0 = [b["messages"][0]["content"] for b in s.bodies]
    return ok(sys0 == ["БАЗА\nПРЕДМЕТЫ", "БАЗА"], f"добавка — в конец подсказки и только в свой запрос ({sys0})")


def main() -> int:
    bad = check_unrelated_400() + check_reasoning_mandatory() + check_minimal_rejected() + check_extra_system()
    print(f"\n{'ВСЁ OK' if not bad else f'ПРОВАЛОВ: {bad}'}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
