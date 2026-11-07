"""Итоги сессии: через сколько после конца фразы звучит клон и появляется субтитр, и куда уходит время.

Зачем. Раньше цифры были только в отладочном логе, и после каждого теста их приходилось
собирать со скриншотов. Теперь итог печатается в конце сессии и пишется в JSON сессии
(поле "stats"): после разговора достаточно прислать один файл.

Отсчёт — от конца речи: момент, когда VAD закрыл фразу, минус тишина, которую он прождал
(SpeechSegment.tail_s). Это ровно то, что слышит человек: «замолчал → заговорил клон».
Плюс замер соединения с сервером перевода: если у человека дорогая установка соединения
(сеть, VPN), она платится на каждой фразе — тогда выгодно держать соединение открытым.
"""

from __future__ import annotations

import socket
import ssl
import statistics
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter
from typing import Optional


def _med(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _f(x: Optional[float]) -> str:
    return "—" if x is None else f"{x:.1f}"


def ago(seconds: float) -> str:
    """«45 с» или «2 мин» — сколько уже нет звука."""
    return f"{seconds:.0f} с" if seconds < 90 else f"{seconds / 60:.0f} мин"


def _n(n: int, one: str, few: str, many: str) -> str:
    """1 фраза, 2 фразы, 5 фраз."""
    k = n % 100
    word = many if 11 <= k <= 14 else one if n % 10 == 1 else few if 2 <= n % 10 <= 4 else many
    return f"{n} {word}"


class SessionStats:
    def __init__(self) -> None:
        self.t0 = time.time()
        self._lock = threading.Lock()
        self.mine: list[dict] = []        # своя речь → голос клона
        self.peer: list[dict] = []        # речь собеседников → субтитр
        self.empty = Counter()            # whisper ничего не услышал: {"mine": n, "peer": n}
        self.net: dict = {}               # замер соединения (probe_connection)
        # Что выкинуто по дороге к субтитру: причина → [сколько раз, секунд речи]. Стрим 09.10 показал
        # ~45% сказанного, а куда делось остальное, не видно: фильтры выкидывали речь молча
        self.drops: dict = {}
        self.paused_s: float = 0.0        # сколько секунд захват стоял на паузе (это не потеря)
        # Что работало: модели, провайдер, словарь, фильтры — подпись → значение. Без этого по файлу
        # сессии не понять, чем переводили: модель стримового переводчика 09.10 нигде не записана
        self.setup: dict = {}

    def add_drop(self, reason: str, seconds: float, count: int = 1) -> None:
        with self._lock:
            n, s = self.drops.get(reason, (0, 0.0))
            self.drops[reason] = (n + count, s + max(0.0, float(seconds)))

    def add(self, kind: str, rec: dict) -> dict:
        with self._lock:
            (self.mine if kind == "mine" else self.peer).append(rec)
        return rec

    def add_empty(self, kind: str) -> None:
        with self._lock:
            self.empty[kind] += 1

    # ------------------------------------------------------------------ итог
    def as_dict(self, drafts: int = 0, drafts_used: int = 0, interims: int = 0) -> dict:
        """Для JSON сессии: медианы и все фразы (без служебных отметок времени)."""
        def clean(r):
            return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("_")}
        with self._lock:
            mine, peer = [clean(r) for r in self.mine], [clean(r) for r in self.peer]
            drops = {k: {"n": n, "s": round(s, 1)} for k, (n, s) in
                     sorted(self.drops.items(), key=lambda kv: -kv[1][1])}
        voice = [r.get("voice_s") for r in mine]
        shown = [r.get("shown_s") for r in peer]
        extra = {}
        if drops:
            kept = round(sum(r.get("dur", 0.0) for r in peer), 1)
            lost = round(sum(d["s"] for d in drops.values()), 1)
            extra["dropped"] = drops
            extra["speech"] = {"shown_s": kept, "dropped_s": lost,
                               "shown_share": round(kept / (kept + lost), 3) if kept + lost else None}
        if self.paused_s:
            extra["paused_s"] = round(self.paused_s, 1)
        if self.setup:
            extra["setup"] = dict(self.setup)
        return {
            "minutes": round((time.time() - self.t0) / 60, 1),
            "mine": {"phrases": len(mine), "voice_s_median": _med(voice),
                     "voice_s_min": min((v for v in voice if v is not None), default=None),
                     "voice_s_max": max((v for v in voice if v is not None), default=None),
                     "drafts": drafts, "drafts_used": drafts_used,
                     "cached": sum(1 for r in mine if r.get("cached")), "empty": self.empty["mine"],
                     "ctx": sum(1 for r in mine if r.get("ctx"))},
            "peer": {"phrases": len(peer), "shown_s_median": _med(shown), "empty": self.empty["peer"],
                     "interims": interims, "ctx": sum(1 for r in peer if r.get("ctx")),
                     "voices": dict(Counter(r["label"] for r in peer if r.get("label")))},
            "net": dict(self.net),
            **extra,
            "mine_phrases": mine,
            "peer_phrases": peer,
        }

    def summary(self, drafts: int = 0, drafts_used: int = 0, interims: int = 0,
                peer_title: str = "Собеседники") -> list[str]:
        """Несколько строк для лога в конце сессии. peer_title — как назвать чужую речь (на стриме — стример)."""
        d = self.as_dict(drafts, drafts_used, interims)
        out = [f"ИТОГИ СЕССИИ ({d['minutes']:g} мин)"]
        m, mine = d["mine"], d["mine_phrases"]
        if m["phrases"]:
            out.append(f"  Твоя речь: {_n(m['phrases'], 'фраза', 'фразы', 'фраз')}. От конца фразы до голоса клона: медиана "
                       f"{_f(m['voice_s_median'])} с (лучшая {_f(m['voice_s_min'])}, худшая {_f(m['voice_s_max'])})")
            modes = Counter(r.get("tts") for r in mine if r.get("tts"))
            out.append("    медианы: пауза {} · очередь {} · whisper {} · перевод {} · синтез до звука {}{}".format(
                _f(_med(r.get("wait_s") for r in mine)), _f(_med(r.get("queue_s") for r in mine)),
                _f(_med(r.get("asr_s") for r in mine)), _f(_med(r.get("tr_s") for r in mine)),
                _f(_med(r.get("synth_s") for r in mine)),
                f" ({', '.join(f'{k}: {v}' for k, v in modes.items())})" if modes else ""))
            extra = []
            if drafts:
                extra.append(f"черновики пригодились {drafts_used} из {drafts}")
            if m["cached"]:
                extra.append(f"перевод из кэша {m['cached']}")
            if m["ctx"]:
                extra.append(f"со словами собеседников в контексте {m['ctx']}")
            if m["empty"]:
                extra.append(f"whisper ничего не услышал {m['empty']}")
            if extra:
                out.append("    " + " · ".join(extra))
        p, peer = d["peer"], d["peer_phrases"]
        if p["phrases"]:
            out.append(f"  {peer_title}: {_n(p['phrases'], 'реплика', 'реплики', 'реплик')}. "
                       f"Субтитр после конца фразы: медиана {_f(p['shown_s_median'])} с")
            line = "    медианы: пауза {} · очередь {} · whisper {} · перевод {}".format(
                _f(_med(r.get("wait_s") for r in peer)), _f(_med(r.get("queue_s") for r in peer)),
                _f(_med(r.get("asr_s") for r in peer)), _f(_med(r.get("tr_s") for r in peer)))
            if p["voices"]:
                line += " · голоса: " + ", ".join(f"{k} — {v}" for k, v in sorted(p["voices"].items()))
            out.append(line)
            if p["interims"]:
                out.append(f"    промежуточных субтитров длинных фраз: {p['interims']}")
            if p["ctx"]:
                out.append(f"    переведено с твоими словами в контексте: {p['ctx']}")
        if d.get("speech"):
            sp = d["speech"]
            out.append(f"  Речь: до субтитров дошло {sp['shown_s']:.0f} с из {sp['shown_s'] + sp['dropped_s']:.0f}"
                       + (f" ({sp['shown_share']:.0%})" if sp["shown_share"] is not None else "")
                       + ". Выкинуто по дороге:")
            out.append("    " + " · ".join((f"{k} {v['s']:.0f} с" if v["s"] >= 10 else f"{k} {v['s']:.1f} с")
                                          + (f" ({v['n']})" if v["n"] else "") for k, v in d["dropped"].items()))
        if d.get("paused_s"):
            out.append(f"  На паузе: {d['paused_s']:.0f} с (не потеря — захват стоял)")
        if d.get("setup"):
            out.append("  Работало: " + " · ".join(f"{k} {v}" for k, v in d["setup"].items() if v))
        if d["net"]:
            out.append("  " + net_line(d["net"]))
        if len(out) == 1:
            out.append("  фраз не было")
        return out

    def live_line(self, last: int = 30) -> str:
        """Короткая строка для окна во время работы: через сколько появляется субтитр (медиана
        последних фраз), сколько речи дошло до экрана и что съело больше всего. Обрывки VAD и
        потерянные кадры досчитываются только в конце — здесь их нет."""
        with self._lock:
            peer = list(self.peer)
            drops = dict(self.drops)
        if not peer and not drops:
            return "ждём речь…"
        parts = []
        shown = [r.get("shown_s") for r in peer[-last:] if r.get("shown_s") is not None]
        if shown:
            parts.append(f"субтитр через {statistics.median(shown):.1f} с")
        kept = sum(r.get("dur", 0.0) for r in peer)
        lost = sum(s for _, s in drops.values())
        if kept + lost > 0:
            parts.append(f"до экрана дошло {kept / (kept + lost):.0%} речи")
        if drops:
            reason, (_, sec) = max(drops.items(), key=lambda kv: kv[1][1])
            parts.append(f"больше всего выкинуто: {reason} {sec:.0f} с")
        else:
            parts.append("потерь нет")
        return " · ".join(parts)


# ---------------------------------------------------------------------- сеть
def net_line(n: dict) -> str:
    if n.get("error"):
        return f"Сеть до {n.get('host', '?')}: замер не удался ({n['error']})"
    parts = []
    if n.get("connect_s") is not None:
        parts.append(f"соединение {n['connect_s']:.2f} с (DNS {n['dns_s']:.2f} + TCP {n['tcp_s']:.2f} + TLS {n['tls_s']:.2f})")
    elif n.get("proxy"):
        parts.append("через прокси, рукопожатие отдельно не мерил")
    if n.get("request_s") is not None:
        parts.append(f"пустой запрос {n['request_s']:.2f} с")
    return f"Сеть до {n.get('host', '?')}: " + ", ".join(parts)


def probe_connection(base_url: str, api_key: str = "", tries: int = 3, timeout: float = 5.0) -> dict:
    """Сколько стоит новое соединение с сервером перевода. Переводчик открывает его на КАЖДУЮ фразу.

    Рукопожатие (DNS + TCP + TLS) меряем напрямую, если в системе нет прокси. «Пустой запрос» —
    маленький запрос через тот же urllib, что и перевод (с теми же прокси): новое соединение
    плюс ответ сервера без модели. Его минус рукопожатие — это время сервера и маршрута.
    """
    u = urllib.parse.urlparse(base_url)
    host, port = u.hostname or "", u.port or (443 if u.scheme == "https" else 80)
    res: dict = {"host": host}
    if u.scheme != "https" or not host:
        res["error"] = "не https"
        return res
    proxy = urllib.request.getproxies().get("https")
    try:
        if proxy:
            res["proxy"] = True
        else:
            dns, tcp, tls = [], [], []
            ctx = ssl.create_default_context()
            for _ in range(tries):
                t0 = time.perf_counter()
                addr = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0][4]
                t1 = time.perf_counter()
                s = socket.create_connection(addr[:2], timeout=timeout)
                t2 = time.perf_counter()
                with ctx.wrap_socket(s, server_hostname=host):
                    t3 = time.perf_counter()
                dns.append(t1 - t0); tcp.append(t2 - t1); tls.append(t3 - t2)
            res.update(dns_s=statistics.median(dns), tcp_s=statistics.median(tcp), tls_s=statistics.median(tls))
            res["connect_s"] = res["dns_s"] + res["tcp_s"] + res["tls_s"]
        if "openrouter.ai" in host and api_key:
            times = []
            for _ in range(tries):
                req = urllib.request.Request(base_url.rstrip("/") + "/key",
                                             headers={"Authorization": f"Bearer {api_key}"})
                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    r.read()                 # содержимое (данные о ключе) не нужно — только время
                times.append(time.perf_counter() - t0)
            res["request_s"] = statistics.median(times)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:120]
    return res
