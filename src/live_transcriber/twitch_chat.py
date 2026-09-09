"""Чат Twitch по IRC без токена (анонимный justinfan). Только stdlib: socket + ssl + threading.

Зачем: на стриме бот озвучивает сообщения чата. Зная, КОГДА сообщение пришло, знаем,
когда бот его читает (через задержку стрима) — второй признак к отпечатку голоса.
"""

from __future__ import annotations

import random
import re
import socket
import ssl
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

HOST, PORT = "irc.chat.twitch.tv", 6697
PRIVMSG_RE = re.compile(r"^(?:@(?P<tags>[^ ]*) )?:(?P<nick>[^!]+)![^ ]+ PRIVMSG #(?P<chan>[^ ]+) :(?P<text>.*)$")


@dataclass
class ChatMessage:
    t_wall: float        # time.time() в момент получения
    nick: str            # display-name или логин
    text: str
    tmi_ts: float = 0.0  # серверное время (мс → с), если есть


class TwitchChat:
    """Фоновый читатель чата. Хранит последние keep_s секунд сообщений."""

    def __init__(self, channel: str, keep_s: float = 180.0, on_message: Optional[Callable[[ChatMessage], None]] = None):
        self.channel = channel.strip().lstrip("#").lower()
        self.keep_s = keep_s
        self.on_message = on_message
        self._msgs: deque[ChatMessage] = deque()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.connected = False
        self.last_error = ""
        self.received = 0

    # ---------------------------------------------------------------- api
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="twitch-chat")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def recent(self, since_wall: float, until_wall: Optional[float] = None) -> list[ChatMessage]:
        """Сообщения, полученные в интервале [since, until] по wall-clock."""
        until_wall = until_wall if until_wall is not None else time.time()
        with self._lock:
            return [m for m in self._msgs if since_wall <= m.t_wall <= until_wall]

    # ------------------------------------------------------------- worker
    def _run(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            try:
                self._session()
                backoff = 2.0
            except Exception as e:  # noqa: BLE001
                self.last_error = str(e)
                self.connected = False
            if self._stop.is_set():
                break
            time.sleep(backoff)
            backoff = min(backoff * 2, 30.0)

    def _session(self) -> None:
        ctx = ssl.create_default_context()
        raw = socket.create_connection((HOST, PORT), timeout=15)
        sock = ctx.wrap_socket(raw, server_hostname=HOST)
        sock.settimeout(1.0)
        nick = f"justinfan{random.randint(10000, 99999)}"
        sock.sendall(b"CAP REQ :twitch.tv/tags\r\n")
        sock.sendall(f"NICK {nick}\r\n".encode())
        sock.sendall(f"JOIN #{self.channel}\r\n".encode())
        buf = b""
        last_rx = time.time()
        while not self._stop.is_set():
            try:
                chunk = sock.recv(4096)
                if not chunk:
                    raise ConnectionError("socket closed")
                last_rx = time.time()
            except socket.timeout:
                if time.time() - last_rx > 360:  # Twitch шлёт PING каждые ~5 минут
                    raise ConnectionError("no data 6 min")
                continue
            buf += chunk
            while b"\r\n" in buf:
                line, buf = buf.split(b"\r\n", 1)
                self._handle(sock, line.decode("utf-8", "ignore"))
        try:
            sock.close()
        except Exception:  # noqa: BLE001
            pass

    def _handle(self, sock, line: str) -> None:
        if line.startswith("PING"):
            sock.sendall(b"PONG :tmi.twitch.tv\r\n")
            return
        if " 366 " in line or " JOIN #" in line:  # end of NAMES / наш JOIN
            self.connected = True
        m = PRIVMSG_RE.match(line)
        if not m:
            return
        tags = {}
        if m.group("tags"):
            for kv in m.group("tags").split(";"):
                k, _, v = kv.partition("=")
                tags[k] = v
        nick = tags.get("display-name") or m.group("nick")
        ts = tags.get("tmi-sent-ts")
        msg = ChatMessage(t_wall=time.time(), nick=nick, text=m.group("text").strip(),
                          tmi_ts=int(ts) / 1000.0 if ts and ts.isdigit() else 0.0)
        with self._lock:
            self._msgs.append(msg)
            cutoff = time.time() - self.keep_s
            while self._msgs and self._msgs[0].t_wall < cutoff:
                self._msgs.popleft()
        self.received += 1
        if self.on_message:
            try:
                self.on_message(msg)
            except Exception:  # noqa: BLE001
                pass


def tts_duration_s(text: str) -> float:
    """Грубая оценка длительности озвучки сообщения ботом (ник + текст)."""
    return 1.2 + 0.13 * len(text)
