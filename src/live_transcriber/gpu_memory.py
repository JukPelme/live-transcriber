"""Видеопамять после Стопа: модели, которые переводчик отпустил, отдать игре и второму переводчику."""

from __future__ import annotations

import gc
import sys


def release_gpu_memory() -> str:
    """Уборка после того, как переводчик отпустил модели. Возвращает строку для лога или "".

    Внутри моделей бывают связки по кругу: их освобождает только полный проход сборщика мусора, а
    при загруженном torch он идёт редко. Освобождённое torch держит у себя в кэше, и другому процессу
    (игре, второму переводчику) эта память недоступна, пока её не отдать. torch не импортируем: если
    CUDA в процессе не поднималась, вопрос о памяти создал бы контекст видеокарты ради одной строки.
    """
    gc.collect()
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    try:
        if cuda is None or not cuda.is_available() or not cuda.is_initialized():
            return ""
        cuda.empty_cache()
        free, total = cuda.mem_get_info()
    except Exception as e:  # noqa: BLE001  (строка лога не повод ронять Стоп)
        return f"Видеокарта: память не узнать ({type(e).__name__}: {e})"
    return f"Видеокарта: свободно {free / 2**30:.1f} из {total / 2**30:.0f} ГБ"
