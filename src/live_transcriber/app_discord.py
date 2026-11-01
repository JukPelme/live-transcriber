"""Окно для разговора в Discord: старт/стоп, настройки, живые реплики. tkinter, без зависимостей.

Запуск: DiscordApp.bat (без консоли) или `python -m live_transcriber.app_discord`.

Отличие от окна стрима (app.py): здесь два направления сразу — речь собеседника переводится
в субтитры, твоя уходит в японскую озвучку. И технический поток (уровни микрофона, тайминги,
длины сегментов) в это окно НЕ попадает: он остаётся в консоли, куда и смотрят, когда что-то
сломалось. В окне только то, ради чего всё затевалось: реплики, перевод и важные предупреждения.

Настройки окна хранятся в discord_app_settings.json рядом с конфигами и перекрывают выбранный yaml.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import traceback
from pathlib import Path

from .config import load_config

SETTINGS_FILE = "discord_app_settings.json"
NO_GAME = "(нет)"

WHISPER_MODELS = ["large-v3-turbo", "large-v3", "medium", "small"]
TTS_BACKENDS = ["qwen", "voicevox"]
# Первой — быстрая: gemini-3.8-flash думает перед ответом, 08.10 у Димы ответ шёл больше 10 с
LLM_MODELS = ["google/gemini-3.5-flash-lite", "google/gemini-3.8-flash", "qwen/qwen3.5-9b"]
SLOW_MODELS = {"google/gemini-3.8-flash": "думает перед ответом: 08.10 ответ шёл больше 10 с"}


def apply_window_settings(cfg, s: dict) -> list[str]:
    """Настройки окна (discord_app_settings.json) поверх конфига; возвращает, что именно поменялось.

    Одна функция для окна и для самопроверки: раньше SelftestDiscord брал только YAML, а окно
    перекрывало его своей моделью, голосом и паузой — проверялось одно, а в разговоре работало другое.
    Пустое поле и отсутствующий ключ не трогают конфиг (как в пресете).
    """
    notes = []
    d, t = cfg.discord, cfg.translation

    def put(obj, attr, value, label):
        if getattr(obj, attr) != value:
            notes.append(label)
        setattr(obj, attr, value)

    if (s.get("whisper") or "").strip():
        put(cfg.transcription, "model", s["whisper"].strip(), f"whisper {s['whisper'].strip()}")
    model = (s.get("llm_model") or "").strip()
    if model:
        put(d, "to_ja_model", model, f"перевод твоей речи {model}")
        put(t, "llm_model", model, f"перевод собеседников {model}")
    if (s.get("tts") or "").strip():
        put(d, "tts_backend", s["tts"].strip(), f"голос {s['tts'].strip()}")
    if s.get("my_silence") not in (None, ""):
        put(d, "my_silence_s", float(s["my_silence"]), f"пауза конца фразы {float(s['my_silence']):g} с")
    if s.get("tts_volume") not in (None, ""):
        put(d, "tts_volume", float(s["tts_volume"]) or 1.0, f"громкость клона {float(s['tts_volume']):g}")
    if "turn" in s:
        put(cfg.vad, "turn_detection", bool(s["turn"]), "Smart Turn " + ("вкл" if s["turn"] else "выкл"))
    if "tts_streaming" in s:
        put(d, "tts_streaming", bool(s["tts_streaming"]), "клон " + ("потоком" if s["tts_streaming"] else "целиком"))
    if "peer_diarization" in s:
        put(d, "peer_diarization", bool(s["peer_diarization"]),
            "различение голосов " + ("вкл" if s["peer_diarization"] else "выкл"))
    domain = (s.get("domain") or "").strip()
    if domain:
        put(d, "to_ja_domain", domain, "своё «о чём разговор»")
        t.domain = domain
    # Имена — только в перевод (обе стороны), НЕ в initial_prompt whisper: подсказку whisper
    # вставлял в текст вместо неразборчивого звука, 09.10 так пролезли 24 реплики
    names = (s.get("names") or "").strip()
    if names:
        put(t, "terms", names, "свои имена и термины")
    if "game" in s:
        game = (s.get("game") or "").strip()
        put(t, "game", "" if game in ("", NO_GAME) else game, f"словарь {game or NO_GAME}")
    return notes

BG = "#1e1e1e"; BG2 = "#2a2a2a"; FG = "#e6e6e6"; DIM = "#9a9a9a"; ACCENT = "#c8ff4d"; RED = "#ff6b6b"
JA = "#7fd8ff"      # реплики собеседника
ME = "#c8ff4d"      # моя речь


def _project_dir() -> Path:
    """Папка с config*.yaml: cwd, а если там нет конфигов — корень проекта."""
    cwd = Path.cwd()
    if any(cwd.glob("config*.yaml")):
        return cwd
    here = Path(__file__).resolve().parent.parent.parent
    return here if any(here.glob("config*.yaml")) else cwd


class DiscordApp:
    def __init__(self) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.dir = _project_dir()
        self.running = False
        self.starting = False
        self._stop_evt = threading.Event()
        self._q: queue.Queue = queue.Queue()
        self._vt = None
        self._overlay = None

        self.root = tk.Tk()
        self.root.title("Переводчик Discord")
        self.root.geometry("1100x720")
        self.root.configure(bg=BG)
        self._build_ui()
        self._apply_settings_to_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._drain)

    # ----------------------------------------------------------------- настройки
    def _settings_path(self) -> Path:
        return self.dir / SETTINGS_FILE

    def _load_settings(self) -> dict:
        p = self._settings_path()
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return {}
        return {}

    def _settings_dict(self) -> dict:
        """Поля окна — то, что сохраняется в discord_app_settings.json и ложится поверх конфига."""
        def num(var, default):
            try:
                return var.get()
            except (ValueError, self.tk.TclError):
                return default
        return {
            "config": self.v_config.get(),
            "whisper": self.v_whisper.get(),
            "llm_model": self.v_llm.get(),
            "tts": self.v_tts.get(),
            "my_silence": num(self.v_silence, 0.8),
            "tts_volume": num(self.v_volume, 1.0),
            "turn": bool(self.v_turn.get()),
            "tts_streaming": bool(self.v_stream.get()),
            "peer_diarization": bool(self.v_diar.get()),
            "domain": self.v_domain.get(),
            "names": self.v_names.get(),
            "game": self.v_game.get(),
            "overlay": bool(self.v_overlay.get()),
            "debug": bool(self.v_debug.get()),
        }

    def _save_settings(self) -> None:
        try:
            self._settings_path().write_text(json.dumps(self._settings_dict(), ensure_ascii=False, indent=2),
                                             encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    def _apply_settings_to_ui(self) -> None:
        s = self._load_settings()
        configs = sorted(p.name for p in self.dir.glob("config*.yaml"))
        self.cb_config["values"] = configs
        # Личный config-my-discord.yaml (вне git) ложится поверх пресета: его правки переживают pull,
        # а новые настройки пресета до него доходят (config.overlay_config)
        preset = next((c for c in configs if c.startswith("config-my-discord")),
                      "config-discord.yaml" if "config-discord.yaml" in configs else "")
        want = s.get("config") or preset
        self.v_config.set(want or (configs[0] if configs else ""))
        # Чего нет в сохранённых настройках окна — из выбранного конфига (раньше модель по умолчанию
        # была gemini-3.8-flash, а пресет на flash-lite). Без проверки GPU: окно не ждёт импорта torch
        try:
            cfg = load_config(self.dir / self.v_config.get(), resolve_device=False)
        except Exception:  # noqa: BLE001
            cfg = None
        d = cfg.discord if cfg is not None else None
        self.v_whisper.set(s.get("whisper") or (cfg.transcription.model if cfg else "large-v3-turbo"))
        self.v_llm.set(s.get("llm_model") or (d.to_ja_model if d else LLM_MODELS[0]))
        self.v_tts.set(s.get("tts") or (d.tts_backend if d else "qwen"))
        self.v_silence.set(s.get("my_silence", d.my_silence_s if d else 0.8))
        self.v_volume.set(s.get("tts_volume", d.tts_volume if d else 1.0))
        self.v_turn.set(s.get("turn", cfg.vad.turn_detection if cfg else True))
        self.v_stream.set(s.get("tts_streaming", d.tts_streaming if d else False))
        self.v_diar.set(s.get("peer_diarization", d.peer_diarization if d else False))
        self.v_domain.set(s.get("domain", ""))
        self.v_names.set(s.get("names", ""))
        # Словарь игры: что выбрано в окне, а при первом запуске — что стоит в конфиге
        from .game_terms import list_games
        self.cb_game["values"] = [NO_GAME] + list_games(self.dir)
        game = s.get("game")
        if game is None:
            game = (cfg.translation.game if cfg else "") or NO_GAME
        self.v_game.set(game or NO_GAME)
        self.v_overlay.set(s.get("overlay", True))
        self.v_debug.set(s.get("debug", False))

    # ----------------------------------------------------------------- интерфейс
    def _build_ui(self) -> None:
        tk, ttk = self.tk, self.ttk
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except Exception:  # noqa: BLE001
            pass
        st.configure(".", background=BG, foreground=FG, fieldbackground=BG2, bordercolor=BG2)
        st.configure("TButton", background=BG2, foreground=FG, padding=6)
        st.configure("TCheckbutton", background=BG, foreground=FG)
        st.configure("TLabel", background=BG, foreground=FG)
        # Списки только для выбора (конфиг, whisper, голос, игра) в теме clam рисовались белым текстом
        # на светло-сером фоне — почти не читались. Как в окне стрима: тёмное поле, светлый текст
        st.configure("TCombobox", fieldbackground=BG2, background=BG2, foreground=FG, arrowcolor=FG)
        st.map("TCombobox", fieldbackground=[("readonly", BG2)], foreground=[("readonly", FG)])
        self.root.option_add("*TCombobox*Listbox.background", BG2)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)

        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=10, pady=(10, 6))
        self.btn_start = tk.Button(top, text="▶ Старт", command=self._on_start, bg=ACCENT, fg="#111",
                                   relief="flat", font=("Segoe UI", 11, "bold"), padx=18, pady=6)
        self.btn_start.pack(side="left")
        self.btn_stop = tk.Button(top, text="■ Стоп", command=self._on_stop, bg=RED, fg="#111",
                                  relief="flat", font=("Segoe UI", 11, "bold"), padx=18, pady=6, state="disabled")
        self.btn_stop.pack(side="left", padx=(8, 0))
        ttk.Button(top, text="Оверлей вкл/выкл", command=self._toggle_overlay).pack(side="left", padx=(16, 0))
        ttk.Button(top, text="Папка сессий", command=self._open_sessions).pack(side="right")
        ttk.Button(top, text="Очистить", command=self._clear_log).pack(side="right", padx=(0, 8))

        box = ttk.Frame(self.root)
        box.pack(fill="x", padx=10)
        box.columnconfigure(1, weight=1)

        def row(r, label, widget):
            ttk.Label(box, text=label).grid(row=r, column=0, sticky="w", pady=2)
            widget.grid(row=r, column=1, sticky="ew", padx=(10, 0), pady=2)
            return widget

        self.v_config = tk.StringVar()
        self.cb_config = row(0, "Конфиг", ttk.Combobox(box, textvariable=self.v_config, state="readonly"))

        self.v_whisper = tk.StringVar()
        self.v_llm = tk.StringVar()
        line = ttk.Frame(box)
        ttk.Combobox(line, textvariable=self.v_whisper, values=WHISPER_MODELS, width=16,
                     state="readonly").pack(side="left")
        ttk.Label(line, text="  перевод:").pack(side="left")
        ttk.Combobox(line, textvariable=self.v_llm, values=LLM_MODELS, width=28).pack(side="left", padx=(6, 0))
        row(1, "Распознавание", line)

        self.v_tts = tk.StringVar()
        self.v_silence = tk.DoubleVar()
        self.v_turn = tk.BooleanVar()
        self.v_volume = tk.DoubleVar()
        voice = ttk.Frame(box)
        ttk.Combobox(voice, textvariable=self.v_tts, values=TTS_BACKENDS, width=10,
                     state="readonly").pack(side="left")
        ttk.Label(voice, text="  пауза конца фразы, с:").pack(side="left")
        ttk.Spinbox(voice, textvariable=self.v_silence, from_=0.3, to=2.0, increment=0.1,
                    width=5).pack(side="left", padx=(6, 0))
        ttk.Label(voice, text="  громкость:").pack(side="left")
        # Крутится на лету, без перезапуска: собеседник слышит клон ровно с этим уровнем
        ttk.Spinbox(voice, textvariable=self.v_volume, from_=0.1, to=3.0, increment=0.1, width=5,
                    command=self._apply_volume).pack(side="left", padx=(6, 0))
        ttk.Checkbutton(voice, text="конец фразы по смыслу (Smart Turn)",
                        variable=self.v_turn).pack(side="left", padx=(14, 0))
        row(2, "Мой голос", voice)

        self.v_domain = tk.StringVar()
        row(3, "О чём разговор", ttk.Entry(box, textvariable=self.v_domain))
        self.v_names = tk.StringVar()
        row(4, "Имена и термины", ttk.Entry(box, textvariable=self.v_names))
        self.v_game = tk.StringVar()
        self.cb_game = row(5, "Игра (словарь)", ttk.Combobox(box, textvariable=self.v_game, state="readonly",
                                                             width=20))
        self.cb_game.grid(sticky="w")

        # Раньше только в YAML, и для самопроверки их приходилось включать руками в личном конфиге
        self.v_stream = tk.BooleanVar()
        self.v_diar = tk.BooleanVar()
        extra = ttk.Frame(box)
        ttk.Checkbutton(extra, text="клон потоком (заговорит раньше)", variable=self.v_stream).pack(side="left")
        ttk.Checkbutton(extra, text="различать голоса собеседников [1]/[2]",
                        variable=self.v_diar).pack(side="left", padx=(14, 0))
        row(6, "Включить", extra)

        self.v_overlay = tk.BooleanVar()
        self.v_debug = tk.BooleanVar()
        flags = ttk.Frame(box)
        ttk.Checkbutton(flags, text="субтитры поверх экрана", variable=self.v_overlay).pack(side="left")
        ttk.Checkbutton(flags, text="тех. подробности в консоль (тайминги, уровни)",
                        variable=self.v_debug).pack(side="left", padx=(14, 0))
        row(7, "Показ", flags)

        hint = ("Собеседник → русские субтитры, твоя речь → японская озвучка в микрофон.\n"
                "«О чём разговор» — одной фразой: кто говорит (пол!), во что играете.\n"
                "«Имена и термины» — по-японски через запятую, можно «имя=перевод». Идут только в перевод,\n"
                "в обе стороны (скажешь «Вараби» — клон скажет わらび); в распознавание не подставляются.\n"
                "«Игра» — словарь героев и объектов карты из папки glossaries (тоже только в перевод).\n"
                "«Различать голоса» — номер собеседника в субтитрах, нужен onnxruntime-gpu.\n"
                "Самопроверка (SelftestDiscord.bat) берёт настройки этого окна: проверяется то, что включено здесь.\n"
                "Уровни звука и тайминги идут в консоль, не сюда. Нужны — поставь галку и смотри окно консоли.")
        ttk.Label(box, text=hint, foreground=DIM, justify="left").grid(row=8, column=0, columnspan=2,
                                                                      sticky="w", pady=(6, 2))

        self.status = ttk.Label(self.root, text="готов", foreground=DIM)
        self.status.pack(fill="x", padx=12, pady=(6, 2))

        # Лог идёт за новыми строками, только пока стоит в конце: прокрутил вверх — вид на месте (log_view)
        from .log_view import FollowLog
        logf = ttk.Frame(self.root)
        logf.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.log = tk.Text(logf, bg="#141414", fg=FG, insertbackground=FG, relief="flat",
                           font=("Consolas", 11), wrap="word", height=18)
        sb = ttk.Scrollbar(logf, command=self.log.yview)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.log.tag_configure("status", foreground=DIM)
        self.log.tag_configure("warn", foreground=RED)
        self.log.tag_configure("peer", foreground=JA)
        self.log.tag_configure("peer_src", foreground=DIM, font=("Consolas", 9))
        self.log.tag_configure("me", foreground=ME)
        self.log.configure(state="disabled")
        self.logv = FollowLog(self.log, sb, tk.Button(logf, text="↓ К последним строкам", bg=ACCENT, fg="#111",
                                                      relief="flat", font=("Segoe UI", 10), padx=10, pady=2))

    # ----------------------------------------------------------------- лог
    def _append(self, text: str, tag: str = "status") -> None:
        self.logv.write([(text + "\n", tag)])

    def _clear_log(self) -> None:
        self.logv.clear()

    def _drain(self) -> None:
        """Сообщения из рабочих потоков рисуем здесь: tkinter не терпит обращений из чужих потоков."""
        try:
            while True:
                kind, payload = self._q.get_nowait()
                if kind == "status":
                    warn = any(w in payload for w in ("ВНИМАНИЕ", "ОШИБКА", "не удал", "ПЕРЕВОДА НЕТ", "выключен"))
                    self._append(payload, "warn" if warn else "status")
                    self.status.configure(text=payload.split("\n")[0][:120],
                                          foreground=RED if warn else DIM)
                elif kind == "line":
                    entry = payload
                    if entry.speaker == "я":
                        self._append(f"я → {entry.translation or entry.text}", "me")
                        if entry.translation:
                            self._append(f"    {entry.text}", "peer_src")
                    else:
                        # Номер голоса (разные собеседники в общем потоке Discord) показываем,
                        # иначе метка от диаризации никуда не доходит: в панели было видно
                        # только текст, и две реплики разных людей выглядели как речь одного
                        num = entry.speaker.split(":")[-1] if ":" in (entry.speaker or "") else ""
                        head = f"[{num}] " if num else ""
                        self._append(head + (entry.translation or entry.text), "peer")
                        if entry.translation:
                            self._append(f"    {entry.text}", "peer_src")
                elif kind == "running":
                    self.btn_stop.configure(state="normal")
                elif kind == "stopped":
                    self._set_stopped()
        except queue.Empty:
            pass
        self.root.after(80, self._drain)

    def _apply_volume(self) -> None:
        """Громкость клона — единственная настройка, которую меняем прямо во время разговора.

        Остальные уезжают в конфиг при старте, а эту подкручивают по ходу: собеседник сказал
        «тебя еле слышно» — крутнул и говоришь дальше, не перезапуская перевод.
        """
        try:
            v = float(self.v_volume.get())
        except (ValueError, self.tk.TclError):      # было tk.TclError — имени tk тут нет, падало NameError
            return
        player = getattr(self._vt, "player", None) if self._vt is not None else None
        if player is not None and v > 0:
            player.volume = v
            self.status.configure(text=f"громкость клона x{v:g}")

    def _post(self, kind: str, payload) -> None:
        self._q.put((kind, payload))

    # ----------------------------------------------------------------- запуск
    def _build_config(self, s: dict):
        """Конфиг + настройки окна (s — _settings_dict, снятый в потоке окна при Старте)."""
        cfg = load_config(self.dir / (s.get("config") or self.v_config.get()))
        preset = cfg.discord.to_ja_model
        apply_window_settings(cfg, s)
        cfg.discord.mode = "local"
        cfg.output.console = False
        cfg.output.rich_console = False
        model = cfg.discord.to_ja_model
        if model != preset:
            self._post("status", f"Модель перевода из окна: {model} (в пресете {preset})")
        if model in SLOW_MODELS:
            self._post("status", f"ВНИМАНИЕ: {model} {SLOW_MODELS[model]}. Быстрее — "
                                 f"{preset if preset != model else LLM_MODELS[0]} (поле «перевод»)")
        return cfg

    def _on_start(self) -> None:
        if self.running or self.starting:
            return
        s = self._settings_dict()
        self._save_settings()
        self.starting = True
        self.btn_start.configure(state="disabled")
        self._stop_evt.clear()
        self._append("Запуск…", "status")

        def run():
            vt = None
            try:
                from .discord_bot import VoiceTranslator, run_local
                cfg = self._build_config(s)
                overlay = None
                if s.get("overlay"):
                    from .overlay import SubtitleOverlay
                    ov = cfg.overlay
                    overlay = SubtitleOverlay(
                        badge_text=ov.badge_text, badge_color=ov.badge_color,
                        lines=ov.lines, font_size=ov.font_size, font=ov.font,
                        show_original=ov.show_original, fade_s=ov.fade_s, position=ov.position,
                        margin_px=ov.margin_px, width_ratio=ov.width_ratio, master=self.root,
                    )
                    overlay.start()
                self._overlay = overlay
                debug = bool(s.get("debug"))
                vt = VoiceTranslator(
                    cfg,
                    on_status=lambda m: self._post("status", m),
                    on_line=lambda e: self._post("line", e),
                    overlay=overlay,
                    debug=debug,
                    # Технические строки в окно не пускаем: им место в консоли
                    on_debug=lambda m: print(m, flush=True),
                )
                self._vt = vt
                vt.start()
                self.running, self.starting = True, False
                self._post("running", None)         # кнопки — в потоке окна, а не отсюда
                run_local(cfg, vt, stop=self._stop_evt)
            except Exception as e:  # noqa: BLE001
                self._post("status", f"ОШИБКА: {e}")
                print(traceback.format_exc(), flush=True)
            finally:
                # Запущенный переводчик останавливаем при любом исходе. Раньше, если не открылось
                # устройство, он оставался жить: модели в видеопамяти, потоки, незакрытый файл сессии,
                # а следующий Старт грузил второй комплект рядом с игрой
                try:
                    if vt is not None:
                        vt.stop()
                finally:
                    self._post("stopped", None)

        threading.Thread(target=run, daemon=True, name="discord-app").start()

    def _on_stop(self) -> None:
        if not self.running:
            return
        self._append("Остановка…", "status")
        # Остановит поток переводчика: run_local закрывает входы, ждёт озвучку и только потом выход.
        # Раньше vt.stop шёл отдельным потоком наперегонки с закрытием устройства, в которое пишет озвучка
        self._stop_evt.set()

    def _set_stopped(self) -> None:
        self.running = self.starting = False
        self._vt = None                 # старый переводчик не держим до следующего Старта (память, 01.11)
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.status.configure(text="остановлено", foreground=DIM)
        if self._overlay is not None:
            try:
                self._overlay.stop()
            except Exception:  # noqa: BLE001
                pass
            self._overlay = None

    def _toggle_overlay(self) -> None:
        ov = self._overlay
        if ov is None:
            self._append("Оверлей включается при старте: поставь галку «субтитры поверх экрана»", "status")
            return
        try:
            ov.toggle_visible()
        except Exception as e:  # noqa: BLE001
            self._append(f"оверлей: {e}", "warn")

    def _open_sessions(self) -> None:
        import subprocess
        d = self.dir / "sessions"
        d.mkdir(exist_ok=True)
        if sys.platform == "win32":
            subprocess.Popen(["explorer", str(d)])
        else:
            subprocess.Popen(["xdg-open", str(d)])

    def _on_close(self) -> None:
        self._save_settings()
        if self.running:
            self._stop_evt.set()
            if self._vt is not None:
                try:
                    self._vt.stop()
                except Exception:  # noqa: BLE001
                    pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    # ДО создания Tk: иначе окна считаются в виртуальных пикселях основного экрана и промахиваются
    # мимо монитора с другим масштабом (см. dpi.py)
    from .dpi import enable_dpi_awareness
    enable_dpi_awareness()
    # pythonw (без консоли): stdout/stderr = None, и технический поток, который мы намеренно
    # шлём в консоль, упал бы с AttributeError. Пишем его в файл рядом с проектом
    if sys.stdout is None or sys.stderr is None:
        import os
        try:
            log = open("discord_console.log", "a", encoding="utf-8", buffering=1)
        except Exception:  # noqa: BLE001
            log = open(os.devnull, "w")
        if sys.stdout is None:
            sys.stdout = log
        if sys.stderr is None:
            sys.stderr = log
    DiscordApp().run()


if __name__ == "__main__":
    main()
