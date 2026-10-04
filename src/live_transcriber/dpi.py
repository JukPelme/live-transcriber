"""Windows DPI: один вызов перед созданием Tk, иначе окна промахиваются мимо второго монитора.

Без этого процесс «DPI-unaware»: Windows подсовывает ему виртуальные координаты основного экрана
(2560x1600 при масштабе 150% видны как 1707x1067) и растягивает окно при выводе. На мониторе с другим
масштабом множитель не совпадает, и окно уезжает далеко за край — ровно то, что ловилось с оверлеем.

Включаем Per-Monitor-Aware v2: координаты становятся настоящими пикселями на всех мониторах.
Шрифты после этого стали бы мельче, поэтому tk scaling поднимаем на DPI основного экрана —
физический размер текста остаётся прежним.
"""

from __future__ import annotations

import sys

LOGPIXELSX = 88
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4


def enable_dpi_awareness() -> float:
    """Включает PMv2 и возвращает масштаб основного монитора (1.5 при 150%). Зовётся ДО tkinter.Tk()."""
    if sys.platform != "win32":
        return 1.0
    try:
        import ctypes

        user32 = ctypes.windll.user32
        ok = False
        try:
            user32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
            ok = bool(user32.SetProcessDpiAwarenessContext(
                ctypes.c_void_p(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)))
        except Exception:  # noqa: BLE001  (Windows 8.1 и старше)
            ok = False
        if not ok:
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)   # PROCESS_PER_MONITOR_DPI_AWARE
            except Exception:  # noqa: BLE001
                try:
                    user32.SetProcessDPIAware()
                except Exception:  # noqa: BLE001
                    return 1.0
        return primary_scale()
    except Exception:  # noqa: BLE001
        return 1.0


def primary_scale() -> float:
    """Масштаб основного монитора: 1.0 = 100%, 1.5 = 150%."""
    if sys.platform != "win32":
        return 1.0
    try:
        import ctypes

        user32 = ctypes.windll.user32
        hdc = user32.GetDC(0)
        try:
            dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, LOGPIXELSX)
        finally:
            user32.ReleaseDC(0, hdc)
        return (dpi or 96) / 96.0
    except Exception:  # noqa: BLE001
        return 1.0


def apply_tk_scaling(root) -> float:
    """Возвращает шрифтам прежний физический размер после включения PMv2. Возвращает применённый масштаб."""
    scale = primary_scale()
    try:
        root.tk.call("tk", "scaling", scale * 96.0 / 72.0)
    except Exception:  # noqa: BLE001
        pass
    return scale
