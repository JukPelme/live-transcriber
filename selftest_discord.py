#!/usr/bin/env python3
"""Самопроверка Discord-переводчика без собеседников: весь путь на записях, на твоём железе.

Зачем. Потоковый синтез, черновики, различение голосов, словарь игры — всё это написано и покрыто
тестами, но тесты идут без моделей. Здесь работают настоящие whisper, перевод, клон и диаризация,
только вместо живых людей — записи. Ошибка в новом коде видна за пару минут, а не посреди игры.

Что происходит:
  1. Переводчик поднимается с твоим конфигом (личный поверх пресета), как в DiscordLocal.bat.
  2. Твоя речь: клон ТВОИМ голосом произносит по-русски несколько фраз, и они идут как микрофон —
     в реальном времени, с паузами. Одна фраза с паузой посередине: проверка черновиков.
  3. Собеседники: японский диалог двух голосов (selftest/ja_dialog.ogg, 25 с, синтез Deepgram)
     идёт как звук Discord. В нём герои и объекты Deadlock — проверка словаря.
  4. Голос клона пишется в файл, а не в микрофон: sessions/selftest_*.wav. Слева — то, что
     «сказано», справа — клон: слышно, через сколько он заговорил.
  5. В конце — итоги сессии (как после настоящего разговора) и короткий вердикт по каждой части.

Ничего не уходит ни в Discord, ни в виртуальный микрофон: Voicemeeter и собеседники не нужны.
Запуск: SelftestDiscord.bat   или   python selftest_discord.py [-c config-my-discord.yaml]
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

SR = 16000
PLAY_SR = 48000

# Твоя речь: (текст, пауза после, с). «Подожди,» + 0.45 с — пауза внутри фразы: черновик на ней
# должен начаться и отмениться (или Smart Turn сочтёт фразу законченной — тоже честный исход)
MINE = [
    ("Рэт Кинг идёт на мид, прикройте.", 1.8),
    ("Подожди,", 0.45),
    ("я заберу рифт и вернусь.", 1.8),
    ("У меня нет патронов, иду на базу.", 1.8),
    ("Спасибо, выручил!", 2.0),
]

# Собеседники: selftest/ja_dialog.ogg. Голос A — женский (Deepgram aura-2-ama-ja), B — мужской
# (aura-2-ebisu-ja); паузы 1 с. Время — секунды от начала файла
DIALOG = ROOT / "selftest" / "ja_dialog.ogg"
DIALOG_LINES = [
    ("A", 0.50, 2.15, "ラットキングがミッドに来てるよ！"),
    ("B", 3.15, 6.67, "了解、俺がリフト取りに行くわ。"),
    ("A", 7.67, 9.26, "ヘイズのウルト気をつけてね。"),
    ("B", 10.26, 13.40, "ミッドボスもうすぐだから、みんな集まろう。"),
    ("A", 14.40, 15.95, "ナイス！ガーディアン折れたよ！"),
    ("B", 16.95, 20.83, "ちょっと待って、ソウルが足りないんだ。"),
    ("A", 21.83, 24.11, "じゃあ黄色レーン一緒に押そうか。"),
]
# Что из словаря должно оказаться в русских субтитрах (любой из вариантов, без регистра)
DICT_EXPECT = [
    ("Рэт Кинг", ("рэт кинг", "крысин")),
    ("рифт", ("рифт",)),
    ("Хейз", ("хейз",)),
    ("мидбосс", ("мидбосс", "мид-босс", "мид босс")),
    ("гардиан", ("гардиан", "страж")),
    ("души", ("душ", "соул")),
    ("жёлтая линия", ("жёлт", "желт")),
]


# ---------------------------------------------------------------- проверки (чистые функции)
def _norm(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", (s or "").lower())


def similarity(expected: list[str], got: list[str]) -> float:
    """Насколько распознанное похоже на сказанное: 0..1 по символам, без пробелов и знаков."""
    a, b = _norm("".join(expected)), _norm("".join(got))
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def dict_hits(translations: list[str]) -> list[tuple[str, bool]]:
    text = " ".join(translations).lower()
    return [(name, any(v in text for v in variants)) for name, variants in DICT_EXPECT]


def line_of(t: float, lines=DIALOG_LINES) -> int:
    """Какой реплике диалога принадлежит фраза, начавшаяся в момент t (с от начала файла)."""
    for i, (_, a, b, _) in enumerate(lines):
        if a - 0.4 <= t <= b:
            return i
    return -1


def diar_accuracy(labeled: list[tuple[float, str]], lines=DIALOG_LINES) -> tuple[int, int, dict]:
    """Сколько фраз собеседников подписано верно. Номер голоса модель выбирает сама, поэтому
    сопоставляем номера с голосами A/B так, чтобы совпадений было больше всего."""
    pairs = [(lines[i][0], lab) for t, lab in labeled if (i := line_of(t, lines)) >= 0 and lab]
    labels = sorted({lab for _, lab in pairs})
    best, best_map = 0, {}
    for a_label in labels + [None]:
        mapping = {lab: ("A" if lab == a_label else "B") for lab in labels}
        hit = sum(1 for who, lab in pairs if mapping.get(lab) == who)
        if hit > best:
            best, best_map = hit, mapping
    return best, len(pairs), best_map


def timeline_wav(path: Path, inputs: list, outputs: list) -> float:
    """Стерео 48 кГц: слева — поданный звук (16 кГц моно), справа — клон (48 кГц стерео).
    inputs/outputs: [(секунды от старта, данные)]. Возвращает длительность."""
    end = 0.0
    for t, x in inputs:
        end = max(end, t + len(x) / SR)
    for t, pcm in outputs:
        end = max(end, t + len(pcm) / (PLAY_SR * 4))
    n = int((end + 0.5) * PLAY_SR)
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    for t, x in inputs:
        y = np.repeat(np.asarray(x, dtype=np.float32), 3)
        i = int(t * PLAY_SR)
        left[i:i + len(y)] += y[: max(0, n - i)]
    for t, pcm in outputs:
        y = np.frombuffer(pcm, dtype=np.int16).reshape(-1, 2).mean(axis=1).astype(np.float32) / 32768.0
        i = int(t * PLAY_SR)
        right[i:i + len(y)] += y[: max(0, n - i)]
    st = np.clip(np.stack([left, right], axis=1), -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(PLAY_SR)
        w.writeframes((st * 32767).astype(np.int16).tobytes())
    return n / PLAY_SR


def to_16k_mono(pcm48_stereo: bytes) -> np.ndarray:
    """Синтез клона (48 кГц стерео int16) → то, что отдаёт микрофон переводчику (16 кГц моно float)."""
    x = np.frombuffer(pcm48_stereo, dtype=np.int16).reshape(-1, 2).mean(axis=1) / 32768.0
    n = (len(x) // 3) * 3
    return x[:n].reshape(-1, 3).mean(axis=1).astype(np.float32)


# ---------------------------------------------------------------- «устройство» в файл
def make_file_player(t0: float, volume: float, target_db):
    """Как OutputPlayer (та же нормализация и потоковый режим), но пишет в память с отметкой
    времени — и в реальном темпе, как устройство: запись блокирует на длину звука."""
    from live_transcriber.local_audio import OutputPlayer

    class FilePlayer(OutputPlayer):
        def __init__(self):
            super().__init__(device="", volume=volume, target_db=target_db)
            self._stream = True          # play() проверяет, что «устройство» открыто
            self.device_name = "файл"
            self.chunks: list = []

        def start(self):
            pass

        def _write(self, pcm: bytes) -> None:
            self.chunks.append((time.perf_counter() - t0, pcm))
            time.sleep(len(pcm) / (PLAY_SR * 4))

        def stop(self):
            pass

    return FilePlayer()


def feed_realtime(vt, uid: int, name: str, lang: str, audio: np.ndarray, t0: float, log: list) -> None:
    """Подать звук как микрофон: блоками по 30 мс, в реальном времени."""
    block = 480
    t_next = time.perf_counter()
    for i in range(0, len(audio), block):
        x = audio[i:i + block]
        log.append((time.perf_counter() - t0, x))
        vt.feed(uid, name, b"", f32=x, lang=lang)
        t_next += len(x) / SR
        delay = t_next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)


def wait_quiet(vt, player, quiet_s: float = 4.0, limit_s: float = 90.0) -> None:
    """Ждать, пока переводчик доделает всё: очереди пусты и ничего нового нет quiet_s секунд."""
    t_end = time.time() + limit_s
    last, since = None, time.time()
    while time.time() < t_end:
        state = (len(vt.stats.mine), len(vt.stats.peer), len(player.chunks) if player else 0,
                 vt._q.qsize(), vt._speak_q.qsize())
        if state != last:
            last, since = state, time.time()
        elif state[3] == 0 and state[4] == 0 and time.time() - since >= quiet_s:
            return
        time.sleep(0.2)


def load_window_settings(root: Path) -> dict:
    """Настройки окна Discord (discord_app_settings.json рядом с конфигами); {} — окна не было."""
    from live_transcriber.app_discord import SETTINGS_FILE
    p = root / SETTINGS_FILE
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:  # noqa: BLE001
        return {}


def pick_config(root: Path, explicit: str, win: dict) -> Path:
    """Какой конфиг проверять: явный -c; иначе выбранный в окне Discord; иначе личный; иначе пресет."""
    if explicit:
        return Path(explicit)
    for name in (win.get("config"), "config-my-discord.yaml"):
        if name and (root / name).exists():
            return root / name
    return root / "config-discord.yaml"


# ---------------------------------------------------------------- запуск
def main() -> int:
    from live_transcriber.app_discord import apply_window_settings
    from live_transcriber.config import load_config

    ap = argparse.ArgumentParser(description="Самопроверка Discord-переводчика без собеседников")
    ap.add_argument("-c", "--config", default="",
                    help="конфиг (по умолчанию выбранный в окне Discord, иначе config-my-discord.yaml, иначе пресет)")
    ap.add_argument("--no-window-settings", action="store_true",
                    help="без настроек окна Discord (discord_app_settings.json) — только конфиг")
    ap.add_argument("--no-mine", action="store_true", help="без своей речи (только собеседники)")
    ap.add_argument("--no-peer", action="store_true", help="без собеседников (только своя речь)")
    a = ap.parse_args()

    # Настройки окна — поверх конфига, как при Старте в окне: проверяется то, что там включено.
    # Раньше бралась только YAML, а окно перекрывало модель, голос и паузу своими
    win = {} if a.no_window_settings else load_window_settings(ROOT)
    cfg_path = pick_config(ROOT, a.config, win)
    cfg = load_config(cfg_path)
    notes = apply_window_settings(cfg, win) if win else []
    cfg.discord.mode = "local"
    cfg.discord.speak = True
    cfg.overlay.enabled = False
    head = f"Самопроверка: конфиг {cfg_path.name}"
    if win:
        head += " + настройки окна Discord (" + (", ".join(notes) if notes else "как в конфиге") + ")"
    print(head + ". Ничего не уходит ни в Discord, ни в микрофон.\n", flush=True)

    from live_transcriber.discord_bot import LOCAL_ME_ID, LOCAL_PEER_ID, VoiceTranslator

    entries = []          # все реплики (свои и собеседников) — из файла сессии, по одному разу
    vt = VoiceTranslator(cfg, debug=True)
    vt.start()

    t0 = time.perf_counter()
    player = make_file_player(t0, cfg.discord.tts_volume, cfg.discord.tts_target_db)
    vt.play_local = player.play
    vt.player = player
    out = vt._output
    if out is not None:                         # свои реплики тоже собираем для вердикта
        orig_add = out.add_segment
        out.add_segment = lambda seg: (entries.append(seg), orig_add(seg))[1]

    fed: list = []
    verdict: list[str] = []
    tts = vt._tts

    # --- 1. своя речь: клон твоим голосом по-русски
    mine_ok = not a.no_mine and tts is not None and hasattr(tts, "lang") and getattr(tts, "engine", "") != ""
    mine_texts = [t for t, _ in MINE]
    if not a.no_mine and not mine_ok:
        verdict.append("[x] своя речь пропущена: озвучка не клон Qwen (русскую речь синтезировать нечем)")
    if mine_ok:
        print("\n— Готовлю твою речь: клон произносит фразы по-русски...", flush=True)
        saved_lang = tts.lang
        audio_parts = [np.zeros(int(0.5 * SR), dtype=np.float32)]
        try:
            from live_transcriber.tts_qwen import LANG
            tts.lang = LANG.get("ru", "Russian")
            for text, pause in MINE:
                pcm = tts.synth(text)
                if not pcm:
                    raise RuntimeError(tts.last_error or "синтез пуст")
                audio_parts += [to_16k_mono(pcm), np.zeros(int(pause * SR), dtype=np.float32)]
        except Exception as e:  # noqa: BLE001
            mine_ok = False
            verdict.append(f"[-] своя речь: синтез по-русски не удался ({e})")
        finally:
            tts.lang = saved_lang
        if mine_ok:
            print("— Твоя речь идёт в переводчик (как микрофон, в реальном времени)...", flush=True)
            feed_realtime(vt, LOCAL_ME_ID, "я", cfg.discord.my_lang, np.concatenate(audio_parts), t0, fed)
            wait_quiet(vt, player)

    # --- 2. собеседники: японский диалог двух голосов
    peer_ok = not a.no_peer
    if peer_ok:
        try:
            from faster_whisper import decode_audio
            dialog = decode_audio(str(DIALOG), sampling_rate=SR).astype(np.float32)
        except Exception as e:  # noqa: BLE001
            peer_ok = False
            verdict.append(f"[-] собеседники: не открылся {DIALOG.name} ({e})")
    if peer_ok:
        print("\n— Японский диалог двух голосов идёт как звук Discord...", flush=True)
        feed_realtime(vt, LOCAL_PEER_ID, "собеседник", cfg.discord.default_lang,
                      np.concatenate([dialog, np.zeros(int(1.5 * SR), dtype=np.float32)]), t0, fed)
        wait_quiet(vt, player)

    print("", flush=True)
    diar_on = vt._diar is not None              # Стоп отпускает модели: смотрим до него
    vt.stop()                                   # печатает ИТОГИ СЕССИИ и пишет их в JSON
    stats = vt.stats.as_dict(vt.spec_drafts, vt.spec_used)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # WAV — рядом с JSON сессии (папка output.dir относительно места запуска, как у переводчика)
    sess_dir = Path(out.filepath).parent if out is not None else ROOT / "sessions"
    sess_dir.mkdir(parents=True, exist_ok=True)
    wav_path = sess_dir / f"selftest_{stamp}.wav"
    dur = timeline_wav(wav_path, fed, player.chunks)
    json_path = None
    if out is not None and Path(out.filepath).exists():
        json_path = Path(out.filepath).with_name(f"selftest_{stamp}.json")
        Path(out.filepath).rename(json_path)

    # --- вердикт
    mine_e = [e for e in entries if getattr(e, "speaker", "") == "я"]
    peer_e = [e for e in entries if getattr(e, "speaker", "") != "я"]
    if mine_ok:
        sim = similarity(mine_texts, [e.text for e in mine_e])
        spoke = sum(1 for r in stats["mine_phrases"] if r.get("voice_s") is not None)
        verdict.append(f"[{'+' if sim >= 0.8 else '-'}] whisper (ru): совпадение с текстом {sim:.0%}, "
                       f"фраз {len(mine_e)}")
        verdict.append(f"[{'+' if mine_e and all(e.translation for e in mine_e) else '-'}] перевод ru→ja: "
                       f"{sum(1 for e in mine_e if e.translation)} из {len(mine_e)}")
        m = stats["mine"]
        verdict.append(f"[{'+' if spoke and spoke == len(stats['mine_phrases']) else '-'}] клон заговорил на "
                       f"{spoke} из {len(stats['mine_phrases'])}; от конца фразы до голоса — медиана "
                       f"{(m['voice_s_median'] or 0):.1f} с")
        verdict.append(f"[x] черновики: пригодились {m['drafts_used']} из {m['drafts']}")
    if peer_ok:
        sim = similarity([x[3] for x in DIALOG_LINES], [e.text for e in peer_e])
        verdict.append(f"[{'+' if sim >= 0.6 else '-'}] whisper (ja): распознано фраз {len(peer_e)} (реплик 7), "
                       f"совпадение с текстом {sim:.0%}")
        hits = dict_hits([e.translation or "" for e in peer_e])
        n_hit = sum(1 for _, h in hits if h)
        missed = [n for n, h in hits if not h]
        verdict.append(f"[{'+' if n_hit >= 5 else '-'}] словарь игры в субтитрах: {n_hit} из {len(hits)}"
                       + (f" (нет: {', '.join(missed)})" if missed else ""))
        if not diar_on:
            verdict.append("[x] различение голосов выключено (peer_diarization: false) — включи и запусти снова")
        else:
            labeled = [(r["t"], r.get("label", "")) for r in stats["peer_phrases"]]
            ok, total, mapping = diar_accuracy(labeled)
            verdict.append(f"[{'+' if total and ok >= total - 1 else '-'}] голоса собеседников: верно {ok} из {total}, "
                           f"номера: {mapping or 'нет'}")

    print("САМОПРОВЕРКА — ВЕРДИКТ", flush=True)
    for line in verdict:
        print("  " + line, flush=True)
    print(f"\nПослушай: {wav_path} ({dur:.0f} с) — слева то, что «сказано», справа клон.", flush=True)
    if json_path:
        print(f"Итоги в файле: {json_path} — его и пришли.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
