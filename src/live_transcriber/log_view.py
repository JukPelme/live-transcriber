"""Лог окна, который не уезжает из-под глаз.

Раньше каждая новая строка проматывала лог в конец: пропустил субтитр, прокрутил вверх почитать, а через
секунду вид уносило обратно вниз. Теперь вид идёт за новыми строками, только пока стоит в конце. Прокрутил
вверх: строки дописываются, вид на месте, поверх лога кнопка «↓ К последним строкам». Докрутил до конца сам
или нажал кнопку: лог снова идёт за новыми строками.

tkinter здесь не импортируется: виджеты приходят готовыми из окна.
"""

from __future__ import annotations

from typing import Iterable


class FollowLog:
    """tk.Text (state=disabled) с полосой прокрутки и плавающей кнопкой «к последним строкам»."""

    def __init__(self, text, scrollbar=None, jump=None, max_lines: int = 0, trim: int = 200, sink=None) -> None:
        self.text = text
        self.scrollbar = scrollbar
        self.jump = jump
        self.max_lines = max_lines      # 0 — без предела; сверх него срезаются trim самых старых строк
        self.trim = trim
        self.sink = sink                # куда ещё писать строки (window_log.WindowLog.write — в файл)
        self.follow = True
        self._jump_shown = False
        text.configure(yscrollcommand=self._on_view)
        text.bind("<Configure>", self._on_resize, add="+")
        if jump is not None:
            jump.configure(command=self.to_end)

    def at_end(self) -> bool:
        """Виден ли конец лога. Пока лог не на экране (другая вкладка, окно свёрнуто) — прежнее решение:
        у скрытого виджета мерить нечего."""
        if self.text.winfo_viewable():
            self.follow = self.text.bbox("end-1c") is not None
        return self.follow

    def write(self, parts: Iterable[tuple[str, str]]) -> None:
        """Дописать в конец куски (текст, тег), как Text.insert."""
        follow = self.at_end()
        t = self.text
        t.configure(state="normal")
        for s, tag in parts:
            t.insert("end", s, tag)
        if self.max_lines and int(t.index("end-1c").split(".")[0]) > self.max_lines:
            t.delete("1.0", f"{self.trim + 1}.0")   # читаемое место Text держит сам: вид привязан к строке
        if follow:
            t.see("end")
        t.configure(state="disabled")
        if self.sink is not None:
            self.sink("".join(s for s, _ in parts))

    def to_end(self) -> None:
        self.follow = True
        self.text.see("end")
        self._show_jump(False)

    def clear(self) -> None:
        t = self.text
        t.configure(state="normal")
        t.delete("1.0", "end")
        t.configure(state="disabled")
        self.to_end()

    def _on_view(self, first, last) -> None:
        """yscrollcommand: вид сдвинулся (прокрутка, новые строки, размер окна)."""
        if self.scrollbar is not None:
            self.scrollbar.set(first, last)
        self._show_jump(not self.at_end())

    def _on_resize(self, _event) -> None:
        """Окно сжали, пока лог шёл за строками: Text держит верхнюю строку, и конец ушёл бы из вида."""
        if self.follow:
            self.text.see("end")

    def _show_jump(self, show: bool) -> None:
        if self.jump is None or show == self._jump_shown:
            return
        self._jump_shown = show
        if show:
            self.jump.place(in_=self.text, relx=1.0, rely=1.0, x=-12, y=-8, anchor="se")
            self.jump.lift()
        else:
            self.jump.place_forget()
