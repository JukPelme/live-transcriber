"""Тест различения голосов (Nemotron-3) без скачивания модели и без librosa.

Проверяем ровно те места, где легко промахнуться:
1. мел-признаки — наш numpy-препроцессор должен давать то же, что эталонный у NVIDIA
   (сверен с librosa.filters.mel и torch.stft при написании; здесь сторожим контрольные числа);
2. длина attention_mask — она считается в кадрах ЭНКОДЕРА (80 мс), а не в мел-кадрах по 10 мс.
   На этом уже спотыкались: модель падала с «broadcast 40 by 302»;
3. кэш голосов не растёт без предела, иначе каждый следующий вызов дороже предыдущего;
4. подпись реплики: номер голоса только у собеседника в локальном режиме, и падение модели
   не должно ронять перевод.

Запуск: python test_diarizer_nemotron.py
"""

from __future__ import annotations

import importlib.machinery
import math
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from live_transcriber.diarizer_nemotron import (  # noqa: E402
    MAX_SPEAKERS, SUBSAMPLING, NemotronDiarizer, _add_cuda_dll_dirs, _slaney_mel_filters, log_mel,
)


def check_mel() -> int:
    bad = 0
    f = _slaney_mel_filters()
    ok_shape = f.shape == (128, 257)
    # Числа сняты со сверки с librosa.filters.mel(norm="slaney"): расхождение было 3.7e-09
    ok_sum = abs(float(f.sum()) - 4.0904874802) < 1e-6
    ok_max = abs(float(f.max()) - 0.0423660763) < 1e-9
    print(f"{'OK  ' if ok_shape else 'FAIL'} мел-банк: форма {f.shape} (ждём (128, 257))")
    print(f"{'OK  ' if ok_sum and ok_max else 'FAIL'} мел-банк: сумма {f.sum():.6f}, максимум {f.max():.8f}")
    bad += (not ok_shape) + (not (ok_sum and ok_max))

    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(16000) * 0.05).astype(np.float32)
    mel = log_mel(audio)
    # 1 с при hop 160 и центрировании = 101 кадр (floor(16000/160) + 1)
    ok_frames = mel.shape == (101, 128)
    ok_stats = abs(float(mel.mean()) + 6.030896) < 1e-3 and abs(float(mel.std()) - 2.368732) < 1e-3
    # Нормализации у этой модели нет: средние по полосам не обязаны быть нулевыми
    ok_nonorm = abs(float(mel.mean(axis=0).std())) > 0.1
    print(f"{'OK  ' if ok_frames else 'FAIL'} лог-мел: {mel.shape} на 1 с (ждём (101, 128))")
    print(f"{'OK  ' if ok_stats else 'FAIL'} лог-мел: среднее {mel.mean():.4f}, разброс {mel.std():.4f}")
    print(f"{'OK  ' if ok_nonorm else 'FAIL'} лог-мел: без нормализации по полосам")
    bad += (not ok_frames) + (not ok_stats) + (not ok_nonorm)

    ok_empty = log_mel(np.zeros(0, dtype=np.float32)).shape == (0, 128)
    print(f"{'OK  ' if ok_empty else 'FAIL'} пустой вход не роняет препроцессор")
    bad += not ok_empty

    # Поиск библиотек CUDA зовётся при каждой загрузке модели и обязан молчать на любой системе.
    # Отдельная проверка потому, что опечатка здесь (забытый import) видна только на Windows
    # у клиента: тесты модель не грузят, а компилятор необъявленное имя не ловит
    try:
        _add_cuda_dll_dirs()
        ok_dll = True
        note = "отработал без ошибок"
    except Exception as e:  # noqa: BLE001
        ok_dll, note = False, f"{type(e).__name__}: {e}"
    print(f"{'OK  ' if ok_dll else 'FAIL'} поиск библиотек CUDA: {note}")
    return bad + (not ok_dll)


class FakeSession:
    """Подменяет ONNX: запоминает формы входов и отдаёт заданную активность голосов."""

    def __init__(self, speaker_shares):
        self.shares = speaker_shares
        self.seen = []

    def run(self, _outputs, feed):
        feats = feed["input_features"]
        cached = feed["cached_embeds"]
        mask = feed["attention_mask"]
        self.seen.append({"mel": feats.shape[1], "cache": cached.shape[1], "mask": mask.shape[1]})
        n_mel = feats.shape[1]
        enc = math.ceil(n_mel / SUBSAMPLING)
        logits = np.full((1, n_mel, MAX_SPEAKERS), -10.0, dtype=np.float32)
        for spk, share in self.shares.items():
            logits[0, : int(n_mel * share), spk] = 10.0      # sigmoid(10) ≈ 1
        return logits, np.zeros((1, enc, 512), dtype=np.float32), np.zeros(512, dtype=np.float32)

    def get_providers(self):
        return ["CPUExecutionProvider"]


def check_inference() -> int:
    bad = 0
    d = NemotronDiarizer(cache_frames=20)
    d._sess = FakeSession({2: 0.8, 5: 0.3})          # голос 2 говорит больше голоса 5
    audio = np.zeros(16000, dtype=np.float32)

    order, act = d.speakers(audio)
    ok_order = order[:2] == [2, 5]
    print(f"{'OK  ' if ok_order else 'FAIL'} голоса по доле речи: {order[:2]} (ждём [2, 5])")
    bad += not ok_order

    seen = d._sess.seen[-1]
    want_mask = math.ceil(seen["mel"] / SUBSAMPLING) + seen["cache"]
    ok_mask = seen["mask"] == want_mask
    print(f"{'OK  ' if ok_mask else 'FAIL'} маска в кадрах энкодера: {seen['mask']} (ждём {want_mask}, "
          f"мел-кадров было {seen['mel']})")
    bad += not ok_mask

    for _ in range(6):
        d.speakers(audio)
    ok_cache = d._cache.shape[1] == 20
    print(f"{'OK  ' if ok_cache else 'FAIL'} кэш голосов обрезан до {d._cache.shape[1]} кадров (ждём 20)")
    bad += not ok_cache

    d.reset()
    ok_reset = d._cache.shape[1] == 0
    print(f"{'OK  ' if ok_reset else 'FAIL'} reset() забывает голоса")
    bad += not ok_reset

    silent = NemotronDiarizer()
    silent._sess = FakeSession({})
    order2, _ = silent.speakers(audio)
    ok_silence = order2 == []
    print(f"{'OK  ' if ok_silence else 'FAIL'} тишина: голосов не найдено ({order2})")
    return bad + (not ok_silence)


def check_label() -> int:
    """Подпись реплики в discord_bot: номер голоса только собеседнику, падение не ронит перевод."""
    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m

    stub("torch", hub=types.SimpleNamespace(load=lambda *a, **k: (None, None)),
         cuda=types.SimpleNamespace(is_available=lambda: False))
    stub("faster_whisper", WhisperModel=object)
    tk = stub("tkinter", Tk=object, Toplevel=object, Label=object, StringVar=object)
    stub("tkinter.font")
    sys.modules["tkinter"].font = sys.modules["tkinter.font"]
    import live_transcriber.discord_bot as bot

    seg = types.SimpleNamespace(audio=np.zeros(1600, dtype=np.float32), start_time=0.0, end_time=1.0)
    vt = bot.VoiceTranslator.__new__(bot.VoiceTranslator)
    vt.debug = False
    vt._on_status = lambda *a: None
    vt._on_debug = lambda *a: None

    class Diar:
        last_ms = 12.0

        def speakers(self, audio):
            return [1, 0], None

    vt._diar = Diar()
    peer = types.SimpleNamespace(user_id=bot.LOCAL_PEER_ID, name="собеседник", segment=seg, lang="ja")
    mine = types.SimpleNamespace(user_id=bot.LOCAL_ME_ID, name="я", segment=seg, lang="ru")
    got_peer, got_mine = vt._label_speaker(peer), vt._label_speaker(mine)
    ok_peer = got_peer == "собеседник:2"          # канал 1 показываем человеку как «:2»
    ok_mine = got_mine == "я"
    print(f"{'OK  ' if ok_peer else 'FAIL'} собеседник подписан: {got_peer} (ждём «собеседник:2»)")
    print(f"{'OK  ' if ok_mine else 'FAIL'} своя речь без номера: {got_mine}")

    class Broken:
        last_ms = 0.0

        def speakers(self, audio):
            raise RuntimeError("CUDA out of memory")

    vt._diar = Broken()
    got_broken = vt._label_speaker(peer)
    ok_broken = got_broken == "собеседник" and vt._diar is None
    print(f"{'OK  ' if ok_broken else 'FAIL'} модель упала → подпись «{got_broken}», различение выключено")

    vt._diar = None
    ok_off = vt._label_speaker(peer) == "собеседник"
    print(f"{'OK  ' if ok_off else 'FAIL'} выключенное различение не трогает подпись")
    return (not ok_peer) + (not ok_mine) + (not ok_broken) + (not ok_off)


def main() -> int:
    bad = check_mel() + check_inference() + check_label()
    print(f"\n{'ВСЁ ЗЕЛЁНОЕ' if bad == 0 else f'ПРОВАЛОВ: {bad}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
