"""Тест лога окна: пока лог прокручен вверх, новые строки не уносят вид в конец.

Зачем. Каждая новая строка проматывала лог в конец: пропустил субтитр, прокрутил вверх почитать, а через
секунду вид уезжал обратно (Дима, 27.10). Теперь вид идёт за строками, только пока стоит в конце.

Запуск: python test_log_follow.py   (нужен экран: на Windows как есть, на Linux под xvfb-run; без экрана — SKIP)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from live_transcriber.log_view import FollowLog  # noqa: E402


def ok(cond, text) -> int:
    print(f"{'OK  ' if cond else 'FAIL'} {text}")
    return 0 if cond else 1


def main() -> int:
    try:
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
    except Exception as e:  # noqa: BLE001  (нет экрана)
        print(f"SKIP: tkinter без экрана ({e})")
        return 0
    root.geometry("500x300+0+0")
    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True)
    pane, other = ttk.Frame(nb), ttk.Frame(nb)
    nb.add(other, text="настройки")     # как в окне стрима: открывается на настройках, лог ещё ни разу не показан
    nb.add(pane, text="лог")
    text = tk.Text(pane, height=10, wrap="word", state="disabled")
    sb = ttk.Scrollbar(pane, command=text.yview)
    text.pack(side="left", fill="both", expand=True)
    sb.pack(side="right", fill="y")
    jump = ttk.Button(pane, text="↓ К последним строкам")
    log = FollowLog(text, sb, jump, max_lines=60, trim=20)
    n = 0

    def add(k: int) -> None:
        nonlocal n
        for _ in range(k):
            log.write([(f"строка {n}\n", "")])
            n += 1
        for _ in range(3):
            root.update()

    def top() -> str:
        return text.get("@0,0 linestart", "@0,0 lineend")

    def end_visible() -> bool:
        return text.bbox("end-1c") is not None

    bad = 0
    add(40)
    nb.select(pane)
    for _ in range(3):
        root.update()
    bad += ok(end_visible() and log.follow, "строки пришли, пока лог ни разу не показывали, — открыл, а он в конце")
    add(5)
    bad += ok(end_visible() and not jump.winfo_ismapped(), "лог в конце: новые строки видны, кнопки нет")

    text.yview_scroll(-5, "units")
    root.update()
    reading = top()
    add(5)
    bad += ok(top() == reading and not end_visible(), f"прокрутил вверх: вид стоит на «{reading}», хотя пришло 5 строк")
    bad += ok(jump.winfo_ismapped(), "прокрутил вверх: кнопка «к последним строкам» видна")

    add(20)                             # перевалили предел 60: 20 старых строк срезаны
    first = text.get("1.0", "1.end")
    bad += ok(first == "строка 20" and top() == reading,
              f"старые строки срезаны (первая теперь «{first}»), а вид всё на «{top()}»")

    jump.invoke()
    root.update()
    add(1)
    bad += ok(end_visible() and not jump.winfo_ismapped() and log.follow,
              "кнопка вернула в конец и спряталась, лог снова идёт за строками")

    text.yview_scroll(-3, "units")
    root.update()
    text.yview_moveto(1.0)
    root.update()
    add(1)
    bad += ok(end_visible() and not jump.winfo_ismapped(), "докрутил до конца сам — тоже снова идёт за строками")

    nb.select(other)
    root.update()
    add(15)
    nb.select(pane)
    for _ in range(3):
        root.update()
    bad += ok(end_visible() and log.follow, "строки пришли на другой вкладке — вернулся, а лог в конце")

    text.yview_scroll(-4, "units")
    root.update()
    reading = top()
    nb.select(other)
    root.update()
    add(3)
    nb.select(pane)
    for _ in range(3):
        root.update()
    bad += ok(top() == reading and not log.follow, f"прокрутил вверх и ушёл на другую вкладку — вид на «{reading}»")

    log.to_end()
    root.update()
    root.geometry("500x160")
    for _ in range(3):
        root.update()
    add(1)
    bad += ok(end_visible() and not jump.winfo_ismapped(), "окно сжали, пока лог шёл за строками — конец виден")

    text.yview_scroll(-3, "units")
    root.update()
    log.clear()
    root.update()
    add(2)
    bad += ok(end_visible() and log.follow and not jump.winfo_ismapped() and text.get("1.0", "1.end") == f"строка {n - 2}",
              "«Очистить лог» — пусто, снова идёт за строками")
    root.destroy()
    print(f"\n{'ВСЁ OK' if not bad else f'ПРОВАЛОВ: {bad}'}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
