"""Оверлей субтитров поверх всех окон (tkinter, без внешних зависимостей).

Отдельный поток с собственным mainloop; пайплайн шлёт строки через push().
На Windows фон делается прозрачным через -transparentcolor, окно always-on-top.
На Linux/macOS прозрачность зависит от композитора — окно просто чёрное.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections import deque
from typing import Optional

# Цвет, который Windows вырежет как прозрачный. Не должен встречаться в тексте.
_TRANSPARENT = "#010101"


class SubtitleOverlay:
    """Always-on-top окно с последними N репликами перевода."""

    def __init__(self, lines: int = 3, font_size: int = 28, font: str = "Segoe UI",
                 show_original: bool = True, fade_s: float = 8.0,
                 position: str = "bottom", margin_px: int = 80,
                 width_ratio: float = 0.8):
        self.max_lines = max(1, lines)
        self.font_size = font_size
        self.font = font
        self.show_original = show_original
        self.fade_s = fade_s
        self.position = position
        self.margin_px = margin_px
        self.width_ratio = width_ratio

        self._queue: queue.Queue = queue.Queue()
        self._items: deque[tuple[str, str, float]] = deque(maxlen=self.max_lines)
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._stopping = False
        self._root = None
        self._labels: list = []

    # --------------------------------------------------------------- public
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="overlay")
        self._thread.start()
        # tkinter может не подняться (нет дисплея) — не блокируем пайплайн
        self._ready.wait(timeout=5.0)

    def push(self, translation: str, original: str = "") -> None:
        """Добавляет реплику. Вызывается из worker-потока."""
        self._queue.put((translation, original, time.time()))

    def stop(self) -> None:
        self._stopping = True
        self._queue.put(None)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    @property
    def alive(self) -> bool:
        return self._root is not None and not self._stopping

    # ------------------------------------------------------------- internal
    def _run(self) -> None:
        try:
            import tkinter as tk
            import tkinter.font as tkfont
        except Exception as e:  # noqa: BLE001
            print(f"[overlay] tkinter недоступен: {e}", file=sys.stderr)
            self._ready.set()
            return

        try:
            root = tk.Tk()
        except Exception as e:  # noqa: BLE001
            print(f"[overlay] не удалось создать окно: {e}", file=sys.stderr)
            self._ready.set()
            return

        self._root = root
        root.overrideredirect(True)          # без рамки
        root.attributes("-topmost", True)    # поверх всех окон
        root.configure(bg=_TRANSPARENT)
        if sys.platform == "win32":
            root.attributes("-transparentcolor", _TRANSPARENT)
        else:
            try:
                root.attributes("-alpha", 0.85)
            except Exception:  # noqa: BLE001
                pass

        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        width = int(sw * self.width_ratio)
        x = (sw - width) // 2
        # Высота: на строку перевода + строку оригинала, с запасом на перенос
        line_h = int(self.font_size * 1.6)
        orig_h = int(self.font_size * 0.9) if self.show_original else 0
        height = self.max_lines * (line_h * 2 + orig_h) + 20
        y = sh - height - self.margin_px if self.position == "bottom" else self.margin_px
        root.geometry(f"{width}x{height}+{x}+{y}")

        big = tkfont.Font(family=self.font, size=self.font_size, weight="bold")
        small = tkfont.Font(family=self.font, size=max(10, int(self.font_size * 0.55)))

        frame = tk.Frame(root, bg=_TRANSPARENT)
        frame.pack(side="bottom" if self.position == "bottom" else "top", fill="x")

        # Подложка чёрным ТОЛЬКО под текстом (без fill="x"), иначе плашка во весь экран закрывает стрим
        for _ in range(self.max_lines):
            if self.show_original:
                lo = tk.Label(frame, text="", font=small, fg="#bbbbbb", bg="#000000",
                              wraplength=width - 40, justify="center", padx=8, pady=1)
                lo.pack(anchor="center")
            else:
                lo = None
            lt = tk.Label(frame, text="", font=big, fg="#ffffff", bg="#000000",
                          wraplength=width - 40, justify="center", padx=12, pady=2)
            lt.pack(anchor="center", pady=(0, 6))
            self._labels.append((lo, lt))
        self._hide_all()

        self._ready.set()
        root.after(100, self._tick)
        try:
            root.mainloop()
        finally:
            self._root = None

    def _tick(self) -> None:
        if self._stopping:
            try:
                self._root.destroy()
            except Exception:  # noqa: BLE001
                pass
            return

        changed = False
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                self._stopping = True
                break
            self._items.append(item)
            changed = True

        # Гашение старых строк
        if self.fade_s > 0 and self._items:
            now = time.time()
            while self._items and now - self._items[0][2] > self.fade_s:
                self._items.popleft()
                changed = True

        if changed:
            self._render()
        self._root.after(150, self._tick)

    def _render(self) -> None:
        items = list(self._items)
        # Заполняем снизу вверх: последняя реплика — в нижнем слоте
        pad = self.max_lines - len(items)
        for i, (lo, lt) in enumerate(self._labels):
            idx = i - pad
            if idx < 0:
                self._set(lo, ""); self._set(lt, "")
                continue
            tr, orig, _ = items[idx]
            self._set(lt, tr)
            if lo is not None:
                self._set(lo, orig)

    def _set(self, label, text: str) -> None:
        if label is None:
            return
        label.configure(text=text)
        # Пустые лейблы делаем «прозрачными», чтобы не висел чёрный прямоугольник
        label.configure(bg=_TRANSPARENT if not text else "#000000")

    def _hide_all(self) -> None:
        for lo, lt in self._labels:
            self._set(lo, ""); self._set(lt, "")
