"""Оверлей субтитров поверх всех окон (tkinter, без внешних зависимостей).

Отдельный поток с собственным mainloop; пайплайн шлёт строки через push().
На Windows фон делается прозрачным через -transparentcolor, окно always-on-top.
На Linux/macOS прозрачность зависит от композитора — окно просто чёрное.

Управление мышью (курсор должен быть над текстом — прозрачные места клики пропускают):
- ЛКМ + тянуть          — переместить
- колесо                — размер шрифта
- Ctrl + колесо         — ширина окна
- ПКМ                   — меню: шрифт, строки, ширина, оригинал, сброс, скрыть
- двойной клик          — показать/скрыть оригинал
Всё запоминается в overlay_state.json рядом с config и переживает перезапуск.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

# Цвет, который Windows вырежет как прозрачный. Не должен встречаться в тексте.
_TRANSPARENT = "#010101"
_BG = "#000000"
STATE_FILE = "overlay_state.json"


class SubtitleOverlay:
    """Always-on-top окно с последними N репликами перевода. Перемещаемое и настраиваемое."""

    def __init__(self, lines: int = 3, font_size: int = 28, font: str = "Segoe UI",
                 show_original: bool = True, fade_s: float = 8.0,
                 position: str = "bottom", margin_px: int = 80,
                 width_ratio: float = 0.8, state_file: str | None = STATE_FILE,
                 badge_text: str = "субтитры", badge_color: str = "#c8ff4d",
                 master=None, stack: int = 0):
        """
        master — окно tkinter приложения. Если задано, оверлей создаётся как Toplevel
        в GUI-потоке приложения (один Tk на процесс). Если None — свой Tk в своём потоке
        (консольный режим).
        """
        self._master = master
        self.max_lines = max(1, lines)
        self.font_size = font_size
        self.font = font
        self.show_original = show_original
        self.fade_s = fade_s
        self.position = position
        self.margin_px = margin_px
        # Метка в углу: когда запущено несколько переводчиков сразу, одинаковые зелёные плашки
        # не различить — какая из них чья. Цвет и подпись задаются на каждый экземпляр
        self.badge_text = badge_text
        self.badge_color = badge_color
        self.width_ratio = width_ratio
        self.state_path = Path(state_file) if state_file else None
        # Пока место не запомнено — поднять на столько высот окна: два переводчика сразу не встают друг на друга
        self.stack = max(0, int(stack or 0))

        # Геометрия (заполняется в _run, может быть перекрыта сохранённым состоянием)
        self._x: Optional[int] = None
        self._y: Optional[int] = None
        self._width: Optional[int] = None
        self._hidden = False

        self._queue: queue.Queue = queue.Queue()
        # (перевод, оригинал, время, ключ, промежуточная ли). Ключ — у реплики, которая ещё звучит:
        # промежуточный субтитр и финальный с тем же ключом занимают одну строку, а не две
        self._items: deque[tuple] = deque(maxlen=self.max_lines)
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._stopping = False
        self._root = None
        self._frame = None
        self._labels: list = []
        self._big = None
        self._small = None
        self._drag_origin: Optional[tuple[int, int, int, int]] = None
        # Колбэк (visible: bool) при показе/скрытии — приложение обновляет кнопку и лог
        self.on_visibility = None
        self.last_error = ""
        self._dpi_scale = 1.0

    @classmethod
    def from_config(cls, ov, master=None) -> "SubtitleOverlay":
        """Оверлей по секции overlay конфига — одинаково в окне стрима, окне Discord и в консоли."""
        return cls(lines=ov.lines, font_size=ov.font_size, font=ov.font, show_original=ov.show_original,
                   fade_s=ov.fade_s, position=ov.position, margin_px=ov.margin_px, width_ratio=ov.width_ratio,
                   state_file=ov.state_file or None, badge_text=ov.badge_text, badge_color=ov.badge_color,
                   master=master, stack=ov.stack)

    # --------------------------------------------------------------- public
    def start(self) -> None:
        if self._master is not None:
            # Строим окно в GUI-потоке приложения; start() могут звать из worker-потока
            def _setup_in_gui():
                try:
                    self._setup(self._master)
                except Exception as e:  # noqa: BLE001
                    # Иначе ошибка глотается молча и оверлея просто нет
                    import traceback
                    self.last_error = f"{e}\n{traceback.format_exc(limit=3)}"
                    print(f"[overlay] не поднялся: {self.last_error}", file=sys.stderr)
                    self._root = None
                finally:
                    self._ready.set()
            try:
                self._master.after(0, _setup_in_gui)
            except Exception as e:  # noqa: BLE001
                print(f"[overlay] master недоступен: {e}", file=sys.stderr)
                self._ready.set()
            self._ready.wait(timeout=5.0)
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="overlay")
        self._thread.start()
        # tkinter может не подняться (нет дисплея) — не блокируем пайплайн
        self._ready.wait(timeout=5.0)

    def push(self, translation: str, original: str = "", key=None, interim: bool = False) -> None:
        """Добавляет реплику. Вызывается из worker-потока.

        key: реплика с тем же ключом заменяет строку, а не добавляет новую. Так промежуточный
        субтитр длинной фразы (interim=True, рисуется тусклее) превращается в финальный на месте.
        """
        self._queue.put((translation, original, time.time(), key, interim))

    def stop(self) -> None:
        self._stopping = True
        self._queue.put(None)
        if self._master is not None:
            # Окно уничтожит _tick в GUI-потоке при следующем тике
            return
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    @property
    def alive(self) -> bool:
        return self._root is not None and not self._stopping

    # ------------------------------------------------------------ state io
    def _load_state(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return
        # Старые файлы писались до включения DPI-awareness — в «виртуальных» пикселях основного экрана.
        # Пересчитываем в настоящие, иначе сохранённое положение окажется не там, где было (см. dpi.py)
        k = float(self._dpi_scale) / float(st.get("scale", 1.0) or 1.0)
        def _px(v):
            return int(round(v * k)) if isinstance(v, (int, float)) else v
        self._x = _px(st.get("x", self._x))
        self._y = _px(st.get("y", self._y))
        self._width = _px(st.get("width", self._width))
        self.font_size = int(st.get("font_size", self.font_size))
        self.max_lines = max(1, int(st.get("lines", self.max_lines)))
        self.show_original = bool(st.get("show_original", self.show_original))

    def _save_state(self) -> None:
        if not self.state_path:
            return
        st = {
            "x": self._x, "y": self._y, "width": self._width,
            "font_size": self.font_size, "lines": self.max_lines,
            "show_original": self.show_original,
            "scale": self._dpi_scale,   # чтобы при смене масштаба Windows положение не «уезжало»
        }
        try:
            self.state_path.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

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

        self._setup(root)
        self._ready.set()
        try:
            root.mainloop()
        finally:
            self._root = None

    def _setup(self, root_or_master) -> None:
        """Строит окно оверлея. root_or_master — свой Tk() или окно приложения (тогда Toplevel)."""
        import tkinter as tk
        import tkinter.font as tkfont

        if self._master is not None:
            root = tk.Toplevel(root_or_master)
        else:
            root = root_or_master

        from .dpi import apply_tk_scaling, primary_scale

        self._tk = tk
        self._root = root
        # Своё окно (консольный режим) — масштабируем шрифты здесь; как Toplevel это уже сделало приложение
        self._dpi_scale = apply_tk_scaling(root) if self._master is None else primary_scale()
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
        self._screen = (sw, sh)
        self._vbounds = self._virtual_bounds()
        self._width = int(sw * self.width_ratio)
        self._x = (sw - self._width) // 2
        # Низ окна прижат к margin от края; верх пересчитывается от высоты
        self._y = None
        self._load_state()
        if self._width is None or self._width < 200:
            self._width = int(sw * self.width_ratio)

        self._big = tkfont.Font(family=self.font, size=self.font_size, weight="bold")
        self._small = tkfont.Font(family=self.font, size=self._small_size())

        self._frame = tk.Frame(root, bg=_TRANSPARENT)
        self._frame.pack(side="bottom" if self.position == "bottom" else "top", fill="x")
        # Метка-индикатор: оверлей без реплик полностью прозрачен, и не понять, включён ли он и где стоит.
        # Маленькая плашка всегда видна, пока окно показано; за неё же можно таскать окно.
        self._badge_font = tkfont.Font(family=self.font, size=11)
        self._badge = tk.Label(root, text=f"● {self.badge_text}", font=self._badge_font,
                               fg=self.badge_color, bg=_BG, padx=6, pady=1)
        self._badge.place(relx=1.0, rely=1.0 if self.position == "bottom" else 0.0,
                          anchor="se" if self.position == "bottom" else "ne", x=-4, y=-2 if self.position == "bottom" else 2)
        self._bind_mouse(self._badge)
        self._build_labels()
        self._apply_geometry(initial=True)
        self._build_menu()
        root.after(100, self._tick)

    def _virtual_bounds(self) -> tuple[int, int, int, int]:
        """(x0, y0, w, h) всего рабочего стола. На Windows — все мониторы сразу: у левого монитора
        координаты отрицательные, и обрезка по одному экрану выкидывала окно в никуда."""
        if sys.platform == "win32":
            try:
                import ctypes
                u = ctypes.windll.user32
                x0, y0 = u.GetSystemMetrics(76), u.GetSystemMetrics(77)   # SM_XVIRTUALSCREEN / SM_Y
                w, h = u.GetSystemMetrics(78), u.GetSystemMetrics(79)     # SM_CXVIRTUALSCREEN / SM_CY
                if w > 0 and h > 0:
                    return int(x0), int(y0), int(w), int(h)
            except Exception:  # noqa: BLE001
                pass
        sw, sh = self._screen
        return 0, 0, sw, sh

    def _small_size(self) -> int:
        return max(10, int(self.font_size * 0.55))

    def _height(self) -> int:
        line_h = int(self.font_size * 1.6)
        orig_h = int(self._small_size() * 1.5) if self.show_original else 0
        return self.max_lines * (line_h * 2 + orig_h) + 20

    def _apply_geometry(self, initial: bool = False) -> None:
        sw, sh = self._screen
        h = self._height()
        if self._y is None:
            lift = self.stack * (h + 10)
            self._y = (sh - h - self.margin_px - lift) if self.position == "bottom" else self.margin_px + lift
        elif not initial and self.position == "bottom":
            # При смене высоты держим нижний край на месте
            self._y = self._bottom - h
        # Держим окно целиком внутри рабочего стола (все мониторы), иначе оно уезжает за край и «теряется»
        vx, vy, vw, vh = getattr(self, "_vbounds", (0, 0, sw, sh))
        self._width = min(self._width, vw)
        self._x = max(vx, min(self._x, vx + vw - self._width))
        self._y = max(vy, min(self._y, vy + vh - h))
        self._bottom = self._y + h
        self._root.geometry(f"{self._width}x{h}+{self._x}+{self._y}")
        for lo, lt in self._labels:
            lt.configure(wraplength=self._width - 40)
            if lo is not None:
                lo.configure(wraplength=self._width - 40)

    def _build_labels(self) -> None:
        tk = self._tk
        for lo, lt in self._labels:
            if lo is not None:
                lo.destroy()
            lt.destroy()
        self._labels = []
        self._items = deque(self._items, maxlen=self.max_lines)
        # Подложка чёрным ТОЛЬКО под текстом (без fill="x"), иначе плашка во весь экран закрывает стрим
        for _ in range(self.max_lines):
            if self.show_original:
                lo = tk.Label(self._frame, text="", font=self._small, fg="#bbbbbb", bg=_BG,
                              wraplength=(self._width or 800) - 40, justify="center", padx=8, pady=1)
                lo.pack(anchor="center")
                self._bind_mouse(lo)
            else:
                lo = None
            lt = tk.Label(self._frame, text="", font=self._big, fg="#ffffff", bg=_BG,
                          wraplength=(self._width or 800) - 40, justify="center", padx=12, pady=2)
            lt.pack(anchor="center", pady=(0, 6))
            self._bind_mouse(lt)
            self._labels.append((lo, lt))
        self._render()

    # ---------------------------------------------------------------- mouse
    def _bind_mouse(self, w) -> None:
        w.bind("<ButtonPress-1>", self._on_press)
        w.bind("<B1-Motion>", self._on_drag)
        w.bind("<ButtonRelease-1>", self._on_release)
        w.bind("<Double-Button-1>", lambda e: self._toggle_original())
        w.bind("<Button-3>", self._on_right_click)
        # Windows/macOS: <MouseWheel>; Linux: Button-4/5
        w.bind("<MouseWheel>", self._on_wheel)
        w.bind("<Control-MouseWheel>", self._on_ctrl_wheel)
        w.bind("<Button-4>", lambda e: self._change_font(+2))
        w.bind("<Button-5>", lambda e: self._change_font(-2))
        w.bind("<Control-Button-4>", lambda e: self._change_width(+80))
        w.bind("<Control-Button-5>", lambda e: self._change_width(-80))
        w.configure(cursor="fleur")

    def _on_press(self, e) -> None:
        self._drag_origin = (e.x_root, e.y_root, self._x, self._y)

    def _on_drag(self, e) -> None:
        if not self._drag_origin:
            return
        ox, oy, wx, wy = self._drag_origin
        self._x = wx + (e.x_root - ox)
        self._y = wy + (e.y_root - oy)
        self._root.geometry(f"+{self._x}+{self._y}")

    def _on_release(self, e) -> None:
        if self._drag_origin:
            self._drag_origin = None
            self._bottom = self._y + self._height()
            self._save_state()

    def _on_wheel(self, e) -> None:
        self._change_font(+2 if e.delta > 0 else -2)

    def _on_ctrl_wheel(self, e) -> None:
        self._change_width(+80 if e.delta > 0 else -80)

    def _on_right_click(self, e) -> None:
        try:
            self._menu.tk_popup(e.x_root, e.y_root)
        finally:
            self._menu.grab_release()

    # --------------------------------------------------------------- edits
    def _change_font(self, delta: int) -> None:
        self.font_size = max(10, min(72, self.font_size + delta))
        self._big.configure(size=self.font_size)
        self._small.configure(size=self._small_size())
        self._apply_geometry()
        self._save_state()

    def _change_width(self, delta: int) -> None:
        sw, _ = self._screen
        self._width = max(300, min(sw, self._width + delta))
        self._apply_geometry()
        self._save_state()

    def _set_lines(self, n: int) -> None:
        self.max_lines = max(1, min(6, n))
        self._build_labels()
        self._apply_geometry()
        self._save_state()

    def _toggle_original(self) -> None:
        self.show_original = not self.show_original
        self._build_labels()
        self._apply_geometry()
        self._save_state()

    def recenter(self) -> None:
        """Вернуть окно на главный экран и показать. Потокобезопасно: зовётся из GUI приложения."""
        if self._root is None:
            return
        def _do():
            self._vbounds = self._virtual_bounds()   # мониторы могли переключиться
            if self._hidden:
                self._toggle_hidden()
            self._reset()
            self._root.attributes("-topmost", True)
        try:
            self._root.after(0, _do)
        except Exception:  # noqa: BLE001
            pass

    def _reset(self) -> None:
        sw, sh = self._screen
        self._width = int(sw * self.width_ratio)
        self._x = (sw - self._width) // 2
        self._y = None
        self._apply_geometry(initial=True)
        self._save_state()

    def _toggle_hidden(self) -> None:
        self._hidden = not self._hidden
        if self._hidden:
            self._root.withdraw()
        else:
            self._root.deiconify()
            self._root.attributes("-topmost", True)
        if self.on_visibility is not None:
            try:
                self.on_visibility(not self._hidden)
            except Exception:  # noqa: BLE001
                pass

    def describe(self) -> str:
        """Где окно: для лога, когда «оверлей запущен, а не видно»."""
        if self._root is None:
            return "окна нет"
        sw, sh = getattr(self, "_screen", (0, 0))
        return f"окно {self._width}x{self._height()} в ({self._x},{self._y}), экран {sw}x{sh}, спрятан={self._hidden}"

    @property
    def visible(self) -> bool:
        """Окно создано и не спрятано."""
        return self.alive and not self._hidden

    def _build_menu(self) -> None:
        tk = self._tk
        m = tk.Menu(self._root, tearoff=0)
        m.add_command(label="Шрифт крупнее  (колесо ↑)", command=lambda: self._change_font(+2))
        m.add_command(label="Шрифт мельче   (колесо ↓)", command=lambda: self._change_font(-2))
        m.add_separator()
        m.add_command(label="Шире   (Ctrl+колесо ↑)", command=lambda: self._change_width(+80))
        m.add_command(label="Уже    (Ctrl+колесо ↓)", command=lambda: self._change_width(-80))
        m.add_separator()
        lines_menu = tk.Menu(m, tearoff=0)
        for n in range(1, 7):
            lines_menu.add_command(label=str(n), command=lambda n=n: self._set_lines(n))
        m.add_cascade(label="Строк", menu=lines_menu)
        m.add_command(label="Оригинал вкл/выкл  (двойной клик)", command=self._toggle_original)
        m.add_separator()
        m.add_command(label="Сбросить положение", command=self._reset)
        m.add_command(label="Спрятать  (вернуть: кнопка «Оверлей» в приложении или O в консоли)",
                      command=self._toggle_hidden)
        self._menu = m

    def toggle_visible(self) -> None:
        """Показать/скрыть окно. Потокобезопасно: вызывается из keyboard-потока пайплайна."""
        if self._root is not None:
            try:
                self._root.after(0, self._toggle_hidden)
            except Exception:  # noqa: BLE001
                pass

    # ---------------------------------------------------------------- loop
    def _tick(self) -> None:
        if self._stopping:
            try:
                self._root.destroy()
            except Exception:  # noqa: BLE001
                pass
            self._root = None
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
            self._merge(item)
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

    def _merge(self, item: tuple) -> None:
        """Новая строка или замена строки с тем же ключом (промежуточная → финальная)."""
        item = tuple(item) + (None, False)[len(item) - 3:] if len(item) < 5 else tuple(item)
        key = item[3]
        if key is not None:
            for i, old in enumerate(self._items):
                if len(old) > 3 and old[3] == key:
                    self._items[i] = item
                    return
        self._items.append(item)

    def _render(self) -> None:
        items = list(self._items)
        # Заполняем снизу вверх: последняя реплика — в нижнем слоте
        pad = self.max_lines - len(items)
        for i, (lo, lt) in enumerate(self._labels):
            idx = i - pad
            if idx < 0:
                self._set(lo, ""); self._set(lt, "")
                continue
            tr, orig = items[idx][0], items[idx][1]
            interim = len(items[idx]) > 4 and items[idx][4]
            # Промежуточный субтитр — тусклее и с многоточием: фраза ещё звучит, перевод дорастёт
            self._set(lt, tr + " …" if interim else tr, fg="#b4b4b4" if interim else "#ffffff")
            if lo is not None:
                self._set(lo, orig)

    def _set(self, label, text: str, fg: Optional[str] = None) -> None:
        if label is None:
            return
        label.configure(text=text)
        if fg is not None:
            label.configure(fg=fg)
        # Пустые лейблы делаем «прозрачными», чтобы не висел чёрный прямоугольник
        label.configure(bg=_TRANSPARENT if not text else _BG)
