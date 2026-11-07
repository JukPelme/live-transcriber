"""Лог окна — ещё и в файл logs/<окно>_<дата>.log, со временем каждой строки.

Зачем. 06.11 неудачный запуск окна стрима не оставил следов: лог окна жил только на экране, а файл сессии
появляется лишь с первой репликой. Теперь всё, что показывает лог окна (FollowLog, параметр sink), идёт и
в файл. Время у строк — по часам компьютера, общее для окна стрима и окна Discord: видно, что шло
одновременно. Файл на каждый день, дописывается построчно — строки на диске, даже если процесс убили.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path


class WindowLog:
    def __init__(self, folder, name: str, clock=time.localtime) -> None:
        self.folder = Path(folder)
        self.name = name
        self._clock = clock
        self._lock = threading.Lock()
        self._fh = None
        self._day = ""

    def write(self, text: str) -> None:
        """Строки текста — в файл дня, каждая со временем. Не падает: писать некуда — окно работает без файла."""
        lines = [line.rstrip() for line in str(text).splitlines() if line.strip()]
        if not lines:
            return
        t = self._clock()
        stamp, day = time.strftime("%H:%M:%S", t), time.strftime("%Y-%m-%d", t)
        with self._lock:
            try:
                if self._fh is None or day != self._day:
                    if self._fh is not None:
                        self._fh.close()
                    self.folder.mkdir(parents=True, exist_ok=True)
                    self._fh = open(self.folder / f"{self.name}_{day}.log", "a", encoding="utf-8", buffering=1)
                    self._day = day
                self._fh.write("".join(f"{stamp} {line}\n" for line in lines))
            except Exception:  # noqa: BLE001
                self._fh = None
